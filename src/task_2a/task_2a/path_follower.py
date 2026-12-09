#!/usr/bin/env python3
# Copyright (c) 2026 e-Yantra, IIT Bombay. All rights reserved.
# These simulation files and source code are the intellectual property of e-Yantra,
# IIT Bombay, provided solely for eYRC 2026-27 (Theme: Hola The Explorer).
# Sharing or redistribution of this material, in whole or in part, is not permitted.

'''
*****************************************************************************************
*
*        =============================================
*           Hola The Explorer (HE) Theme (eYRC 2026-27)
*        =============================================
*
*  This script is to implement Task 2A of Hola The Explorer (HE) Theme (eYRC 2026-27).
*
*****************************************************************************************
'''

# Team ID:          [ Team-ID ]
# Author List:      [ Names of team members who worked on this file, separated by comma ]
# Filename:         path_follower.py
# Functions:        [ Add every extra helper function you write to this list ]
# Global variables: [ Add every extra global variable you declare to this list ]


############################ WHAT YOU HAVE TO DO ##############################
#
#  Drive r1, r2 and r3 AT THE SAME TIME, each in a straight line to its goal
#  in GOALS, holding its starting heading, and park it there.
#
#   1. Paste in your Task 1B / 1C code   (body_velocity_to_wheel_speeds, ...)
#   2. Write wrap(), to_body() and the GoToPoint PID controller
#   3. Complete RobotNode                (main() runs one per robot)
#
#  Frame (/rN/odom): origin at the arena's TOP-LEFT corner, x right, y DOWN,
#  metres. Yaw 0 along +x, growing clockwise; the robots start at -pi/2.
#
#  Run:  ros2 launch hb_description task2a.launch.py
#        ros2 run task_2a path_follower
#
###############################################################################

import math
from turtle import distance

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from nav_msgs.msg import Odometry
from std_msgs import msg
from std_msgs.msg import Float64MultiArray

################# ADD EXTRA IMPORTS / GLOBALS HERE ############

###############################################################


# ----------------------------------------------------- arena (given, do not edit)
ARENA_SIZE = 2.4384           # m, the floor is square
ROBOT_RADIUS = 0.084          # m

START = {"r1": (0.8969, 2.2616),
         "r2": (1.2192, 2.2616),
         "r3": (1.5415, 2.2616)}
GOALS = {"r1": (0.6692, 0.8692),
         "r2": (1.2192, 0.6692),
         "r3": (1.7692, 0.8692)}
ORDER = ("r1", "r2", "r3")    # one node per robot

# ----------------------------------------------------- yours to set
CONTROL_HZ = 20.0           # how often tick() runs
GOAL_TOLERANCE = 0.015        # m, how close counts as "at the goal"
SETTLE_TICKS = 5              # ticks in a row inside GOAL_TOLERANCE = arrived

# ----------------------------------------------------- robot (same as Task 1B)
WHEEL_RADIUS_M = 0.0255       # m
CHASSIS_RADIUS_M = 0.06412    # m, chassis centre to each wheel's axle
WHEEL_ANGLES_RAD = np.radians([30.0,150.0,270.0])   # TODO: from Task 1B, [left, right, back]
IK_MATRIX = np.column_stack((
    np.cos(WHEEL_ANGLES_RAD),
    np.sin(WHEEL_ANGLES_RAD),
    np.full(3, CHASSIS_RADIUS_M)
)) / WHEEL_RADIUS_M                    # TODO: from Task 1B
_CTRL_LIMIT = 30.0            # rad/s, the wheels' ctrlrange in the robot's MJCF:
                              # faster commands are clamped by the simulation


##################### FROM TASK 1B / 1C #######################

def body_velocity_to_wheel_speeds(vx, vy, w):
    """Body twist (vx, vy, w) -> wheel speeds [left, right, back], rad/s."""
    ##############  ADD YOUR CODE HERE  ##############
    # TODO: Task 1B

    body_velocity = np.array([vx, vy, w], dtype=float)

    wheel_speeds = IK_MATRIX @ body_velocity

    return wheel_speeds.tolist()
    ##################################################


def body_to_wheels(vx, vy, wz):
    """Like body_velocity_to_wheel_speeds(), but kept inside +/-_CTRL_LIMIT.
    Returns a list."""
    ##############  ADD YOUR CODE HERE  ##############
    # TODO: Task 1C. Scale all three wheels down together, do not clip each
    # one: clipping changes the direction the robot drives in.
    wheels = np.asarray(
        body_velocity_to_wheel_speeds(vx, vy, wz),
        dtype=float
    )

    peak = float(np.max(np.abs(wheels))) if wheels.size else 0.0

    if peak > _CTRL_LIMIT:
        wheels *= _CTRL_LIMIT / peak

    return wheels.tolist()
    ##################################################


def yaw_from_quat(w, x, y, z):
    """Quaternion -> yaw, radians."""
    ##############  ADD YOUR CODE HERE  ##############
    # TODO: Task 1C
    
    sin_yaw = 2.0 * (w * z + x * y)
    cos_yaw = 1.0 - 2.0 * (y * y + z * z)

    return math.atan2(sin_yaw, cos_yaw)
    ##################################################


######################### NEW IN 2A ###########################

def wrap(a):
    """Angle -> the same angle in (-pi, pi]. 350 degrees becomes -10."""
    ##############  ADD YOUR CODE HERE  ##############
    # TODO
    
    wrapped = (a + math.pi) % (2.0 * math.pi) - math.pi

    if math.isclose(wrapped, -math.pi, abs_tol=1e-12):
        return math.pi

    return wrapped    ##################################################


def to_body(vx_a, vy_a, yaw):
    """Arena-frame velocity -> body-frame velocity (vx, vy).
    Check: at yaw = -pi/2 (facing up), arena (0, -v) must give body (v, 0)."""
    ##############  ADD YOUR CODE HERE  ##############
    # TODO
    
    c = math.cos(yaw)
    s = math.sin(yaw)

    vx_body = c * vx_a + s * vy_a
    vy_body = -s * vx_a + c * vy_a

    return vx_body, vy_body
    ##################################################


def frame_check(x, y, size=ARENA_SIZE):
    """Given. A complaint if (x, y) is not in the /odom frame, else None."""
    if not (0.0 <= x <= size and 0.0 <= y <= size):
        return ("odom pose (%.3f, %.3f) is outside 0..%.4f: this code works "
                "in the top-left-origin arena frame, not MuJoCo's "
                "centre-origin one" % (x, y, size))
    return None


class GoToPoint:
    """PID controller: drive one robot straight at a point, holding a fixed yaw.
    One instance per robot -- the PID terms keep state between steps."""

    def __init__(self, v_max=0.0, w_max=0.0, kp=0.0, ki=0.0, kd=0.0,
                 kyaw=0.0, kiyaw=0.0, kdyaw=0.0, tol=0.0, dt=0.0):
        self.v_max, self.w_max = v_max, w_max            # m/s, rad/s caps
        self.kp, self.ki, self.kd = kp, ki, kd           # position PID
        self.kyaw, self.kiyaw, self.kdyaw = kyaw, kiyaw, kdyaw   # yaw PID
        self.tol = tol                                   # m, stop inside this
        self.dt = dt                                     # s, 1 / CONTROL_HZ
        ##############  ADD YOUR CODE HERE  ##############
        self.int_x = 0.0
        self.int_y = 0.0
        self.int_yaw = 0.0

        self.prev_x = None
        self.prev_y = None
        self.prev_yaw = None

        self.integral_limit = 0.5

        # TODO: PID state -- integrals and previous errors for (x, y) and yaw
        ##################################################

    def step(self, pose, target, hold_yaw):
        """pose (x, y, yaw), target (x, y), hold_yaw -> (wheels, distance)."""
        ##############  ADD YOUR CODE HERE  ##############
        # TODO:
        #   1. error and distance from pose to target, in the arena frame
        #   2. arena velocity from a PID on that error: 0 inside tol, size
        #      capped at v_max, integral limited so it cannot wind up
        #   3. wz from a PID on wrap(hold_yaw - yaw), capped at w_max
        #   4. to_body(), then body_to_wheels()
        x, y, yaw = pose
        tx, ty = target

    # Position error in the arena frame
        ex = tx - x
        ey = ty - y

        distance = math.hypot(ex, ey)
        if distance <= self.tol:
            vx_a = 0.0
            vy_a = 0.0

            self.int_x = 0.0
            self.int_y = 0.0

        else:
            dt = max(self.dt, 1e-6)

            dx = (0.0 if self.prev_x is None else (ex - self.prev_x) / dt)
            dy = (0.0 if self.prev_y is None else (ey - self.prev_y) / dt)
            self.int_x = max(-self.integral_limit, min(self.integral_limit,  self.int_x + ex * dt))
            self.int_y = max(-self.integral_limit, min(self.integral_limit,  self.int_y + ey * dt))
            vx_a = self.kp * ex + self.ki * self.int_x + self.kd * dx
            vy_a = self.kp * ey + self.ki * self.int_y + self.kd * dy

            speed = math.hypot(vx_a, vy_a)
            if speed > self.v_max and speed > 0.0:
                scale = self.v_max / speed
                vx_a *= scale
                vy_a *= scale

        yaw_error = wrap(hold_yaw - yaw)
        dt = max(self.dt, 1e-6)
        dyaw = (0.0 if self.prev_yaw is None else wrap(yaw_error - self.prev_yaw) / dt)
        self.int_yaw = max(-self.integral_limit, min(self.integral_limit, self.int_yaw + yaw_error * dt))
        wz = self.kyaw * yaw_error + self.kiyaw * self.int_yaw + self.kdyaw * dyaw  
        wz = max(-self.w_max, min(self.w_max, wz))

        self.prev_x = ex
        self.prev_y = ey
        self.prev_yaw = yaw_error

        vx_b, vy_b = to_body(vx_a, vy_a, yaw)
        wheels = body_to_wheels(vx_b, vy_b, wz)     


        return wheels, distance
        ##################################################


######################### ONE NODE PER ROBOT ##################

class RobotNode(Node):
    """Drives one robot to GOALS[robot]. Nodes: task_2a_r1, _r2, _r3.
    No robot moves until all three are in `ready`, so they start together."""

    def __init__(self, robot, ready, on_arrival):
        super().__init__(f"task_2a_{robot}")
        self.robot = robot
        self.ready = ready            # shared by the three nodes
        self.on_arrival = on_arrival  # call once: on_arrival(robot, seconds)

        self.pose = None              # (x, y, yaw) from /<robot>/odom
        self.hold_yaw = None          # yaw on the first odom message
        self.settled = 0
        self.arrived = False
        self.t_start = None
        ##############  ADD YOUR CODE HERE  ##############
        # TODO:

        self.sub = self.create_subscription(
            Odometry,
            f'/{robot}/odom',
            self.odom_cb,
            10
        )

        self.pub = self.create_publisher(
            Float64MultiArray,
            f'/{robot}/wheel_commands',
            10
        )

        self.ctl = GoToPoint(
            v_max=0.22,
            w_max=1.0,
            kp=1.4,
            ki=0.0,
            kd=0.08,
            kyaw=2.0,
            kiyaw=0.0,
            kdyaw=0.08,
            tol=GOAL_TOLERANCE,
            dt=1.0 / CONTROL_HZ
)

        self.timer = self.create_timer(
            1.0 / CONTROL_HZ,
            self.tick
)
        #   - subscribe to /<robot>/odom (self.odom_cb); publisher for
        #     /<robot>/wheel_commands in self.pub
        #   - self.ctl = a GoToPoint for this robot
        #   - a timer calling self.tick at CONTROL_HZ
        ##################################################

    def odom_cb(self, msg):
        ##############  ADD YOUR CODE HERE  ##############
        # TODO: self.pose = (x, y, yaw). First message only: set
        # self.hold_yaw, log frame_check(x, y) if it complains, and add
        # self.robot to self.ready.
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation

        x = float(p.x)
        y = float(p.y)

        yaw = yaw_from_quat(
            float(q.w),
            float(q.x),
            float(q.y),
            float(q.z)
)

        self.pose = (x, y, yaw)

# Save the initial heading only once
        if self.hold_yaw is None:
            self.hold_yaw = yaw

            complaint = frame_check(x, y)

            if complaint:
                self.get_logger().error(
                    f'{self.robot}: {complaint}'
         )

            self.ready.add(self.robot)

            self.get_logger().info(
                f'{self.robot} received first odom at '
                f'({x:.3f}, {y:.3f}), yaw={yaw:.3f}'
    )
        ##################################################

    def send(self, wheels):
        self.pub.publish(Float64MultiArray(data=[float(w) for w in wheels]))

    def tick(self):
        if len(self.ready) < len(ORDER):
            return                                   # wait for every robot's odom
        if self.t_start is None:
            self.t_start = self.get_clock().now()
        ##############  ADD YOUR CODE HERE  ##############
        # TODO:
        #   - arrived: send zeros and return
        #   - else: wheels from self.ctl.step(self.pose, GOALS[self.robot],
        #     self.hold_yaw), and send them
        #   - after SETTLE_TICKS in a row within GOAL_TOLERANCE: set
        #     self.arrived, log "<robot> reached its goal (... mm out)", and
        #     call self.on_arrival(self.robot, seconds since self.t_start)
        # Keep an arrived robot stopped
        if self.arrived:
            self.send((0.0, 0.0, 0.0))
            return

# Wait for the robot's first odometry message
        if self.pose is None or self.hold_yaw is None:
            return

# Calculate wheel commands and distance to the goal
        wheels, distance = self.ctl.step(
            self.pose,
            GOALS[self.robot],
            self.hold_yaw
)

# Require several consecutive readings within tolerance
        if distance <= GOAL_TOLERANCE:
            self.settled += 1
        else:
            self.settled = 0

        if self.settled >= SETTLE_TICKS:
            self.arrived = True

            self.send((0.0, 0.0, 0.0))

            elapsed = (
                self.get_clock().now() - self.t_start
            ).nanoseconds / 1e9

            self.get_logger().info(
                f'{self.robot} reached its goal '
                f'({distance * 1000.0:.1f} mm out)'
    )

            self.on_arrival(self.robot, elapsed)

        else:
            self.send(wheels)
        ##################################################


def main():
    """Given. One RobotNode per robot; logs "task 2A complete" at the end."""
    rclpy.init()
    ready = set()
    arrived = {}

    def on_arrival(robot, t):
        arrived[robot] = t
        if len(arrived) == len(ORDER):
            nodes[0].get_logger().info("task 2A complete in %.1fs" % max(arrived.values()))

    nodes = [RobotNode(r, ready, on_arrival) for r in ORDER]
    executor = MultiThreadedExecutor(num_threads=len(ORDER))
    for n in nodes:
        executor.add_node(n)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        for n in nodes:
            try:
                n.send((0.0, 0.0, 0.0))          # leave nothing driving
            except Exception:                    # no publisher yet, or Ctrl+C took the context down
                pass
            n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
