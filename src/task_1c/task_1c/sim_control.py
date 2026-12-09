#!/usr/bin/env python3

import argparse
import math

import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64MultiArray
from task_1b.inverse_kinematics import body_velocity_to_wheel_speeds
from shape_interface.srv import GetShape


CIRCLE_SEGMENTS = 72

WAYPOINT_TOLERANCE = 0.015

POSITION_KP = 1.2
POSITION_KI = 0.0
POSITION_KD = 0.10

YAW_HOLD_KP = 1.0

CONTROL_PERIOD = 0.05


def yaw_from_quat(w, x, y, z):
    """Convert quaternion to yaw angle in radians."""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)

    return math.atan2(siny_cosp, cosy_cosp)


def wrap_angle(angle):
    """Wrap angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def _regular_polygon(cx, cy, n_sides, side_length,
                     start_angle=math.pi / 2):
    """Build closed regular polygon waypoints."""
    r = side_length / (2 * math.sin(math.pi / n_sides))

    pts = [
        (
            cx + r * math.cos(
                start_angle + 2 * math.pi * i / n_sides
            ),
            cy + r * math.sin(
                start_angle + 2 * math.pi * i / n_sides
            )
        )
        for i in range(n_sides)
    ]

    return pts + [pts[0]]


def build_waypoints(shape_name, data):
    """Build world-frame waypoints from the shape response."""

    cx, cy = data[0], data[1]

    if shape_name == "Circle":
        radius = data[2]

        return [
            (
                cx + radius * math.cos(
                    2 * math.pi * i / CIRCLE_SEGMENTS
                ),
                cy + radius * math.sin(
                    2 * math.pi * i / CIRCLE_SEGMENTS
                )
            )
            for i in range(1, CIRCLE_SEGMENTS + 1)
        ]

    if shape_name == "Square":
        return _regular_polygon(
            cx, cy, 4, data[2],
            start_angle=math.pi / 4
        )

    if shape_name == "Triangle":
        return _regular_polygon(
            cx, cy, 3, data[2]
        )

    if shape_name == "Pentagon":
        return _regular_polygon(
            cx, cy, 5, data[2]
        )

    if shape_name == "Rectangle":
        w, h = data[2], data[3]

        corners = [
            (cx - w / 2, cy - h / 2),
            (cx + w / 2, cy - h / 2),
            (cx + w / 2, cy + h / 2),
            (cx - w / 2, cy + h / 2),
        ]

        return corners + [corners[0]]

    raise ValueError(f"unknown shape '{shape_name}'")


class ShapeController(Node):

    def __init__(self, speed):

        super().__init__("shape_controller")

        self.speed = speed

        self.pose = None
        self.start_pose = None

        self.wp_index = 0
        self.done = False
        

        self.waypoints = []

        self.prev_error_x = 0.0
        self.prev_error_y = 0.0

        self.integral_x = 0.0
        self.integral_y = 0.0

        self.dt = CONTROL_PERIOD

        self.cmd_pub = self.create_publisher(
            Float64MultiArray,
            "/wheel_commands",
            10
        )

        self.odom_sub = self.create_subscription(
            Odometry,
            "/odom",
            self._odom_cb,
            10
        )

        self._request_shape()

        self.timer = self.create_timer(
            CONTROL_PERIOD,
            self._control_step
        )

    def _request_shape(self):

        client = self.create_client(
            GetShape,
            "/get_shape"
        )

        while not client.wait_for_service(timeout_sec=2.0):
            self.get_logger().info(
                "Waiting for /get_shape service..."
            )

        future = client.call_async(
            GetShape.Request()
        )

        rclpy.spin_until_future_complete(
            self,
            future
        )

        response = future.result()

        if response is None or not response.success:
            raise RuntimeError(
                f"get_shape service call failed: "
                f"{response and response.message}"
            )

        self.shape_name = response.shape_name

        self.waypoints = build_waypoints(
            response.shape_name,
            list(response.data)
        )

        self.get_logger().info(
            f"Assigned shape: {self.shape_name}"
        )

        self.get_logger().info(
            f"Waypoints: {len(self.waypoints)}"
        )

    def _odom_cb(self, msg):

        position = msg.pose.pose.position
        orientation = msg.pose.pose.orientation

        yaw = yaw_from_quat(
            orientation.w,
            orientation.x,
            orientation.y,
            orientation.z
        )

        self.pose = (
            position.x,
            position.y,
            yaw
        )

        if self.start_pose is None:
            self.start_pose = self.pose

    def _publish(self, wheels):

        self.cmd_pub.publish(
            Float64MultiArray(
                data=list(wheels)
            )
        )

    def _control_step(self):

        if self.done or self.pose is None:
            return

        if not self.waypoints:
            return

        

        target_x, target_y = self.waypoints[
            self.wp_index
        ]

        current_x, current_y, current_yaw = self.pose

        error_x = target_x - current_x
        error_y = target_y - current_y

        distance = math.sqrt(
            error_x * error_x +
            error_y * error_y
        )

        if distance <= WAYPOINT_TOLERANCE:

            self.wp_index += 1

            self.integral_x = 0.0
            self.integral_y = 0.0
            self.prev_error_x = 0.0
            self.prev_error_y = 0.0


            if self.wp_index >= len(self.waypoints):

                self.done = True

                self._publish(
                    [0.0, 0.0, 0.0]
                )

                self.get_logger().info(
                    "Shape tracing complete."
                )

                return

            return

        self.integral_x += error_x * self.dt
        self.integral_y += error_y * self.dt

        derivative_x = (
            error_x - self.prev_error_x
        ) / self.dt

        derivative_y = (
            error_y - self.prev_error_y
        ) / self.dt

        self.prev_error_x = error_x
        self.prev_error_y = error_y

        vx_world = (
            POSITION_KP * error_x
            + POSITION_KI * self.integral_x
            + POSITION_KD * derivative_x
        )

        vy_world = (
            POSITION_KP * error_y
            + POSITION_KI * self.integral_y
            + POSITION_KD * derivative_y
        )

        magnitude = math.sqrt(
            vx_world * vx_world +
            vy_world * vy_world
        )

        if magnitude > self.speed:

            scale = self.speed / magnitude

            vx_world *= scale
            vy_world *= scale

        cos_yaw = math.cos(current_yaw)
        sin_yaw = math.sin(current_yaw)

        vx = (
            cos_yaw * vx_world
            + sin_yaw * vy_world
        )

        vy = (
            -sin_yaw * vx_world
            + cos_yaw * vy_world
        )

        wz = -YAW_HOLD_KP * current_yaw

        wheel_speeds = body_velocity_to_wheel_speeds(
            vx,
            vy,
            wz
        )

        self._publish(
            wheel_speeds.tolist()
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--speed",
        type=float,
        default=0.12,
        help="maximum approach speed in m/s"
    )

    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)

    node = ShapeController(
        args.speed
    )

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:

        node._publish(
            [0.0, 0.0, 0.0]
        )

        node.destroy_node()

        rclpy.shutdown()


if __name__ == "__main__":
    main()