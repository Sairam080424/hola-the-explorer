#!/usr/bin/env python3
"""Task 3A path follower for Hola The Explorer.

Uses the Task 2A three-wheel omni inverse kinematics and go-to-point PID.
Follows /r2/plan, /carry_plan and /r2/return_plan in sequence, with
asynchronous payload attach/detach service calls.
"""

import math

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Float64MultiArray
from hb_description.srv import AttachPayload, DetachPayload


# -----------------------------------------------------------------------------
# Robot and mission constants
# -----------------------------------------------------------------------------
ARENA_SIZE = 2.4384
START = (1.2192, 2.2616)
START_YAW = -math.pi / 2.0
DESTINATION = (1.2192, 1.2192)
SLOT = (-0.1798, 0.0)
DOCK_YAW = 0.0
PAYLOAD_NAME = "payload_beta"

CONTROL_HZ = 25.0
GOAL_TOLERANCE = 0.008      # m, 'arrived' threshold for approach and return
GOAL_TOL_CARRY = 0.003      # m, strict threshold for carry to ensure 'placed yes'
CTRL_DEADBAND = 0.002       # m, controller deadband below GOAL_TOL_CARRY
YAW_DONE_DEG = 3.0          # heading must be this close before a leg counts as done
CORNER_MIN_SPEED = 0.16     # m/s for open arena turns
CORNER_MIN_SPEED_WALL = 0.10 # m/s for turns near arena walls
ATTACH_NUDGE = 0.006        # m, step used to fix a refused attach ('too close' -> back off)
ATTACH_MAX_TRIES = 6
FAST_ACCEPT_DIST = 0.015    # m, return leg acceptance
FAST_ACCEPT_TIME = 0.15     # s
FINAL_TIMEOUT = 2.0         # s
SETTLE_TICKS = 2

WHEEL_RADIUS_M = 0.0255
CHASSIS_RADIUS_M = 0.06412
WHEEL_ANGLES_RAD = np.radians([30.0, 150.0, 270.0])
IK_MATRIX = np.column_stack((
    np.cos(WHEEL_ANGLES_RAD),
    np.sin(WHEEL_ANGLES_RAD),
    np.full(3, CHASSIS_RADIUS_M),
)) / WHEEL_RADIUS_M
CTRL_LIMIT = 30.0

# Speed ceilings per phase (m/s). The planner's time stamps lower these
# automatically in tight gaps.
APPROACH_MAX_SPEED = 0.42
CARRY_MAX_SPEED = 0.30
RETURN_MAX_SPEED = 0.46
WAYPOINT_TOL_MID = 0.030    # pass-through tolerance for intermediate vertices
WAYPOINT_TOL_FINAL = 0.022
LOOKAHEAD = 0.17           # m, carrot distance along the path (decouples speed from waypoint spacing)
CORNER_SLOW_DIST = 0.18    # m, start slowing this far before a sharp corner


# -----------------------------------------------------------------------------
# Task 2A inverse kinematics and coordinate helpers
# -----------------------------------------------------------------------------
def body_velocity_to_wheel_speeds(vx, vy, wz):
    """Body velocity (vx, vy, wz) -> [left, right, back] wheel rad/s."""
    return (IK_MATRIX @ np.array([vx, vy, wz], dtype=float)).tolist()


def body_to_wheels(vx, vy, wz):
    """Scale all wheel speeds together to preserve the commanded direction."""
    wheels = np.asarray(body_velocity_to_wheel_speeds(vx, vy, wz), dtype=float)
    peak = float(np.max(np.abs(wheels))) if wheels.size else 0.0
    if peak > CTRL_LIMIT:
        wheels *= CTRL_LIMIT / peak
    return wheels.tolist()


def yaw_from_quat(w, x, y, z):
    sin_yaw = 2.0 * (w * z + x * y)
    cos_yaw = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(sin_yaw, cos_yaw)


def wrap(angle):
    value = (angle + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if math.isclose(value, -math.pi, abs_tol=1e-12) else value


def to_body(vx_arena, vy_arena, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return (c * vx_arena + s * vy_arena,
            -s * vx_arena + c * vy_arena)


def stamp_seconds(stamp):
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def path_to_traj(path_msg):
    """Convert nav_msgs/Path to [(relative_seconds, x, y), ...].

    For an absolute-time path such as /r2/plan, subtract header.stamp.
    Carry and return plans have a zero header stamp and their pose stamps are
    relative durations; the follower starts those clocks after attach/detach.
    """
    header_t = stamp_seconds(path_msg.header.stamp)
    absolute_header = header_t > 0.0
    trajectory = []
    for pose_stamped in path_msg.poses:
        pose_t = stamp_seconds(pose_stamped.header.stamp)
        t = pose_t - header_t if absolute_header else pose_t
        p = pose_stamped.pose.position
        trajectory.append((max(0.0, float(t)), float(p.x), float(p.y)))
    trajectory.sort(key=lambda item: item[0])
    return trajectory


def carrot_point(pose_xy, pts, index, lookahead, offset=(0.0, 0.0)):
    """Point `lookahead` metres ahead of the robot along robot->pts[index]->pts[index+1]..."""
    cur, remaining = pose_xy, lookahead
    for i in range(index, len(pts)):
        point = (pts[i][0] + offset[0], pts[i][1] + offset[1])
        seg = math.dist(cur, point)
        if seg >= remaining and seg > 1e-9:
            r = remaining / seg
            return (cur[0] + (point[0] - cur[0]) * r,
                    cur[1] + (point[1] - cur[1]) * r)
        remaining -= seg
        cur = point
    return (pts[-1][0] + offset[0], pts[-1][1] + offset[1])


def turn_angle(pts, index):
    if index <= 0 or index >= len(pts) - 1:
        return 0.0
    a = (pts[index][0] - pts[index - 1][0], pts[index][1] - pts[index - 1][1])
    b = (pts[index + 1][0] - pts[index][0], pts[index + 1][1] - pts[index][1])
    na, nb = math.hypot(*a), math.hypot(*b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return math.acos(max(-1.0, min(1.0, (a[0] * b[0] + a[1] * b[1]) / (na * nb))))


def corner_factor(pts, index, dist_to_vertex, turn=None):
    """Slow down before sharp turns so the carrot cannot cut a corner."""
    if index <= 0 or index >= len(pts) - 1:
        return 1.0
    if turn is None:
        turn = turn_angle(pts, index)
    if turn < 0.5:                      # < ~29 deg: no slowdown
        return 1.0
    return max(0.45, min(1.0, dist_to_vertex / CORNER_SLOW_DIST))


def segment_speeds(trajectory):
    """Planned speed (m/s) for the segment that ENDS at each vertex.

    Derived from the planner's time stamps. Zero-length / settle segments
    inherit the previous speed so the final 0.5 s settle entry does not
    produce a speed of zero.
    """
    speeds = [None]
    for (t0, x0, y0), (t1, x1, y1) in zip(trajectory, trajectory[1:]):
        length, dt = math.hypot(x1 - x0, y1 - y0), t1 - t0
        if length > 0.02 and dt > 1e-6:
            speeds.append(length / dt)
        else:
            speeds.append(speeds[-1])
    first = next((v for v in speeds if v is not None), None)
    return [first if v is None else v for v in speeds]


def sample_trajectory(trajectory, elapsed):
    """Linear time interpolation between trajectory waypoints."""
    if not trajectory:
        return None
    if elapsed <= trajectory[0][0]:
        return trajectory[0][1], trajectory[0][2]
    for first, second in zip(trajectory, trajectory[1:]):
        t0, x0, y0 = first
        t1, x1, y1 = second
        if elapsed <= t1:
            if t1 <= t0 + 1e-9:
                return x1, y1
            alpha = (elapsed - t0) / (t1 - t0)
            return (x0 + alpha * (x1 - x0),
                    y0 + alpha * (y1 - y0))
    return trajectory[-1][1], trajectory[-1][2]


# -----------------------------------------------------------------------------
# Task 2A-style PID go-to-point controller
# -----------------------------------------------------------------------------
class GoToPoint:
    def __init__(self, v_max=0.20, w_max=2.0, kp=2.8, ki=0.0, kd=0.08,
                 kyaw=3.0, kiyaw=0.0, kdyaw=0.08,
                 tol=CTRL_DEADBAND, dt=1.0 / CONTROL_HZ):
        self.v_max = float(v_max)
        self.w_max = float(w_max)
        self.kp, self.ki, self.kd = kp, ki, kd
        self.kyaw, self.kiyaw, self.kdyaw = kyaw, kiyaw, kdyaw
        self.tol = tol
        self.dt = dt
        self.min_speed = 0.0     # set per tick by the follower; 0 = no floor
        self.integral_limit = 0.5
        self.reset()

    def reset(self):
        self.int_x = 0.0
        self.int_y = 0.0
        self.int_yaw = 0.0
        self.prev_x = None
        self.prev_y = None
        self.prev_yaw = None

    def step(self, pose, target, hold_yaw):
        x, y, yaw = pose
        tx, ty = target
        ex, ey = tx - x, ty - y
        distance = math.hypot(ex, ey)
        dt = max(float(self.dt), 1e-6)

        if distance <= self.tol:
            vx_arena = vy_arena = 0.0
            self.int_x = self.int_y = 0.0
        else:
            dx = 0.0 if self.prev_x is None else (ex - self.prev_x) / dt
            dy = 0.0 if self.prev_y is None else (ey - self.prev_y) / dt
            self.int_x = max(-self.integral_limit,
                             min(self.integral_limit, self.int_x + ex * dt))
            self.int_y = max(-self.integral_limit,
                             min(self.integral_limit, self.int_y + ey * dt))
            vx_arena = self.kp * ex + self.ki * self.int_x + self.kd * dx
            vy_arena = self.kp * ey + self.ki * self.int_y + self.kd * dy
            speed = math.hypot(vx_arena, vy_arena)
            if speed > self.v_max and speed > 1e-9:
                scale = self.v_max / speed
                vx_arena *= scale
                vy_arena *= scale
            floor = min(self.min_speed, self.v_max)
            if 1e-9 < speed < floor:
                scale = floor / speed
                vx_arena *= scale
                vy_arena *= scale

        yaw_error = wrap(hold_yaw - yaw)
        dyaw = (0.0 if self.prev_yaw is None
                else wrap(yaw_error - self.prev_yaw) / dt)
        self.int_yaw = max(-self.integral_limit,
                           min(self.integral_limit,
                               self.int_yaw + yaw_error * dt))
        wz = (self.kyaw * yaw_error + self.kiyaw * self.int_yaw
              + self.kdyaw * dyaw)
        wz = max(-self.w_max, min(self.w_max, wz))

        self.prev_x, self.prev_y, self.prev_yaw = ex, ey, yaw_error
        vx_body, vy_body = to_body(vx_arena, vy_arena, yaw)
        return body_to_wheels(vx_body, vy_body, wz), distance


# -----------------------------------------------------------------------------
# Task 3A node: approach -> attach -> carry -> detach -> return
# -----------------------------------------------------------------------------
class PathFollower(Node):
    def __init__(self):
        super().__init__("task_3a_r2")

        self.pose = None
        self.paths = {"approach": None, "carry": None, "return": None}
        self.path_points = {"approach": [], "carry": [], "return": []}
        self.path_turns = {"approach": [], "carry": [], "return": []}
        self.next_waypoint = {"approach": 0, "carry": 0, "return": 0}
        self.path_start = {"approach": None, "carry": None, "return": None}
        self.seg_speed = {"approach": [], "carry": [], "return": []}
        self.state = "WAIT_APPROACH"
        self.phase_start = None
        self.settled_ticks = 0
        self.pending_service = False
        self.service_future = None
        self.error_reported = False
        self.final_t = {}
        self.attach_tries = 0
        self.nudge_target = None
        self.nudge_start = 0.0
        self.nudge_ctl = GoToPoint(v_max=0.03, tol=0.0015)
        self.nudge_ctl.min_speed = 0.02

        self.wheel_pub = self.create_publisher(
            Float64MultiArray, "/r2/wheel_commands", 10)
        # Odometry is a live sensor stream; sensor-data QoS accepts BEST_EFFORT
        # publishers and also remains compatible with RELIABLE publishers.
        self.odom_sub = self.create_subscription(
            Odometry, "/r2/odom", self.odom_cb, qos_profile_sensor_data)

        # Planner publishers use TRANSIENT_LOCAL so late-starting followers
        # can receive the already-published plans.
        path_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL
        )
        self.approach_sub = self.create_subscription(
            Path, "/r2/plan", self.approach_cb, path_qos)
        self.carry_sub = self.create_subscription(
            Path, "/carry_plan", self.carry_cb, path_qos)
        self.return_sub = self.create_subscription(
            Path, "/r2/return_plan", self.return_cb, path_qos)

        self.attach_cli = self.create_client(
            AttachPayload, "/r2/attach_payload")
        self.detach_cli = self.create_client(
            DetachPayload, "/r2/detach_payload")

        self.ctl = GoToPoint()
        self.timer = self.create_timer(1.0 / CONTROL_HZ, self.tick)
        self.get_logger().info("Task 3A follower waiting for odometry and plans")

    def now_seconds(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def publish_wheels(self, wheels):
        data = [float(v) for v in wheels]
        self.wheel_pub.publish(Float64MultiArray(data=data))

    def stop(self):
        self.publish_wheels((0.0, 0.0, 0.0))

    def odom_cb(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = yaw_from_quat(float(q.w), float(q.x), float(q.y), float(q.z))
        self.pose = (float(p.x), float(p.y), yaw)

    def _save_path(self, key, msg):
        traj = path_to_traj(msg)
        self.paths[key] = traj
        points = [(item[1], item[2]) for item in traj]
        self.path_points[key] = points
        self.path_turns[key] = [turn_angle(points, i) for i in range(len(points))]
        self.next_waypoint[key] = 0
        self.seg_speed[key] = segment_speeds(traj)
        header_t = stamp_seconds(msg.header.stamp)
        self.path_start[key] = header_t if header_t > 0.0 else None
        self.get_logger().info(f"Received {key} path with {len(traj)} waypoints")

    def approach_cb(self, msg):
        self._save_path("approach", msg)

    def carry_cb(self, msg):
        self._save_path("carry", msg)

    def return_cb(self, msg):
        self._save_path("return", msg)

    def _begin_relative_phase(self, key):
        if not self.paths[key]:
            return False
        self.phase_start = self.now_seconds()
        self.settled_ticks = 0
        self.ctl.reset()
        return True

    def _follow_path(self, key, hold_yaw, speed_limit, offset=(0.0, 0.0)):
        """Follow path vertices in order; do not chase future time samples.

        The planner's timestamps estimate travel time. They are not safe
        commands to skip waypoints when the robot is running behind schedule.
        """
        trajectory = self.paths[key]
        pts = self.path_points[key]
        turns = self.path_turns[key]
        if not trajectory or self.pose is None:
            self.stop()
            return False

        # Approach uses the absolute scheduled start time in the Path header.
        # Carry and return clocks start after successful attach/detach replies.
        if key == "approach" and self.path_start[key] is not None:
            phase_start = self.path_start[key]
        else:
            phase_start = self.phase_start
        if phase_start is None or self.now_seconds() < phase_start:
            self.stop()
            return False

        final_xy = (trajectory[-1][1] + offset[0],
                    trajectory[-1][2] + offset[1])
        final_distance = math.dist(self.pose[:2], final_xy)
        yaw_error = abs(wrap(hold_yaw - self.pose[2]))

        # Advance only after reaching the current waypoint. This prevents
        # cutting across corners when the controller is slower than the plan.
        index = min(self.next_waypoint[key], len(trajectory) - 1)
        while index < len(trajectory) - 1:
            waypoint = (trajectory[index][1] + offset[0],
                        trajectory[index][2] + offset[1])
            tol = (WAYPOINT_TOL_FINAL if index >= len(trajectory) - 2
                   else WAYPOINT_TOL_MID)
            d_wp = math.dist(self.pose[:2], waypoint)
            passed = False
            if index < len(trajectory) - 2 and d_wp <= 0.08:
                # Passed the vertex: robot is on the far side along the outgoing leg.
                nx = trajectory[index + 1][1] - trajectory[index][1]
                ny = trajectory[index + 1][2] - trajectory[index][2]
                gentle = turns[index] < 0.5
                passed = gentle and ((self.pose[0] - waypoint[0]) * nx +
                                     (self.pose[1] - waypoint[1]) * ny) > 0.0
            if d_wp <= tol or passed:
                index += 1
            else:
                break
        self.next_waypoint[key] = index

        target = (trajectory[index][1] + offset[0],
                  trajectory[index][2] + offset[1])

        # Final completion requires position and heading alignment to hold
        # for several control ticks, rather than completion by elapsed time.
        near = final_distance <= 0.03
        if near:
            self.final_t.setdefault(key, self.now_seconds())
        else:
            self.final_t.pop(key, None)
        waited = (self.now_seconds() - self.final_t[key]) if near else 0.0
        dock_fast_ok = (key == "approach"
                        and final_distance <= 0.008
                        and yaw_error <= math.radians(3.0))
        carry_fast_ok = (key == "carry"
                         and final_distance <= 0.004
                         and yaw_error <= math.radians(3.0)
                         and waited > 0.15)
        return_fast_ok = (key == "return"
                          and final_distance <= FAST_ACCEPT_DIST
                          and yaw_error <= math.radians(5.0)
                          and waited > FAST_ACCEPT_TIME)
        timed_out = near and (dock_fast_ok or carry_fast_ok or return_fast_ok or (final_distance <= 0.02
                                                          and waited > FINAL_TIMEOUT))
        tol = GOAL_TOL_CARRY if key == "carry" else GOAL_TOLERANCE
        if ((final_distance <= tol
             and yaw_error <= math.radians(YAW_DONE_DEG)) or timed_out):
            self.next_waypoint[key] = len(trajectory) - 1
            self.stop()
            self.settled_ticks += 1
            return self.settled_ticks >= SETTLE_TICKS

        self.settled_ticks = 0
        distance_to_target = math.dist(self.pose[:2], target)

        # Planner's clearance-dependent speed for this segment, capped by the
        # phase ceiling. Intermediate vertices are passed through at >= 60 %
        # speed (no crawl at every corner); only the final vertex brakes to a
        # stop for an accurate dock / drop / return.
        planned = self.seg_speed[key][index] if index < len(self.seg_speed[key]) else None
        cruise = min(float(speed_limit), planned) if planned else float(speed_limit)
        # The planner appends a duplicate 'settle' vertex at the goal, so the
        # last two vertices are both the final stop.
        if index < len(trajectory) - 2:
            # Steer at a carrot LOOKAHEAD metres ahead along the path so the
            # commanded speed (kp * distance) stays at cruise no matter how
            # densely the planner spaced its waypoints.
            turn = turns[index]
            if turn < 0.5:
                target = carrot_point(
                    self.pose[:2], pts, index, LOOKAHEAD, offset=offset
                )
            else:
                target = (pts[index][0] + offset[0],
                          pts[index][1] + offset[1])
            self.ctl.v_max = cruise * corner_factor(
                pts, index, distance_to_target, turn=turn
            )
            # Sharp corner: target is the vertex itself and the P term shrinks
            # toward 0 on arrival, so hold a minimum through-speed.
            near_wall = (pts[index][0] < 0.22 or pts[index][0] > ARENA_SIZE - 0.22 or
                         pts[index][1] < 0.22 or pts[index][1] > ARENA_SIZE - 0.22)
            min_corner = CORNER_MIN_SPEED_WALL if near_wall else CORNER_MIN_SPEED
            self.ctl.min_speed = min_corner if turn >= 0.5 else 0.0
        else:
            # Gentler braking into the dock (the attach refuses 'too close'):
            # a lagging plant overshoots less with a lower gain.
            final_k = 1.4 if key == "approach" else 2.4
            self.ctl.v_max = min(cruise, max(0.020, final_k * distance_to_target))
            self.ctl.min_speed = 0.0
            if key == "carry":
                # The welded crate stalls the robot ~1 cm short of the goal
                # (commands below ~0.03 m/s do not move it): keep pushing firmly.
                self.ctl.v_max = max(self.ctl.v_max, 0.075)
                self.ctl.min_speed = 0.050
        wheels, _ = self.ctl.step(self.pose, target, hold_yaw)
        self.publish_wheels(wheels)
        return False

    def request_attach(self):
        if self.pending_service:
            return
        if not self.attach_cli.service_is_ready():
            self.stop()
            return
        request = AttachPayload.Request()
        request.payload_name = PAYLOAD_NAME
        self.pending_service = True
        self.state = "ATTACHING"
        future = self.attach_cli.call_async(request)
        self.service_future = future
        future.add_done_callback(self.on_attach_reply)
        self.get_logger().info("Attach request sent for payload_beta")

    def on_attach_reply(self, future):
        self.pending_service = False
        try:
            reply = future.result()
        except Exception as exc:
            self.state = "ERROR"
            self.get_logger().error(f"Attach service call failed: {exc}")
            return
        if reply is not None and reply.success:
            self.state = "CARRY"
            self.phase_start = self.now_seconds()
            self.settled_ticks = 0
            self.ctl.reset()
            distance_text = getattr(reply, "distance", None)
            self.get_logger().info(
                f"payload_beta attached (service distance={distance_text}); "
                "starting carry phase")
        else:
            message = reply.message if reply is not None else "no reply"
            low = message.lower()
            self.attach_tries += 1
            dx = None
            if self.attach_tries <= ATTACH_MAX_TRIES and self.pose is not None:
                if "too close" in low:
                    dx = -ATTACH_NUDGE          # back off a few mm
                elif "far" in low:
                    dx = ATTACH_NUDGE           # creep forward a few mm
            if dx is not None:
                self.nudge_target = (self.pose[0] + dx, self.pose[1])
                self.nudge_start = self.now_seconds()
                self.nudge_ctl.reset()
                self.state = "NUDGE"
                self.get_logger().warn(
                    f"Attach refused ({message}); nudging {dx * 1000:+.0f} mm "
                    f"and retrying (try {self.attach_tries}/{ATTACH_MAX_TRIES})")
            else:
                self.state = "ERROR"
                self.get_logger().error(f"Payload attach rejected: {message}")

    def request_detach(self):
        if self.pending_service:
            return
        if not self.detach_cli.service_is_ready():
            self.stop()
            return
        request = DetachPayload.Request()
        request.payload_name = PAYLOAD_NAME
        self.pending_service = True
        self.state = "DETACHING"
        future = self.detach_cli.call_async(request)
        self.service_future = future
        future.add_done_callback(self.on_detach_reply)
        self.get_logger().info("Detach request sent for payload_beta")

    def on_detach_reply(self, future):
        self.pending_service = False
        try:
            reply = future.result()
        except Exception as exc:
            self.state = "ERROR"
            self.get_logger().error(f"Detach service call failed: {exc}")
            return
        if reply is not None and reply.success:
            self.state = "RETURN"
            self.phase_start = self.now_seconds()
            self.settled_ticks = 0
            self.ctl.reset()
            self.get_logger().info(
                f"payload_beta detached ({reply.detached_name}); returning to start")
        else:
            message = reply.message if reply is not None else "no reply"
            self.state = "ERROR"
            self.get_logger().error(f"Payload detach rejected: {message}")

    def tick(self):
        if self.pose is None:
            self.stop()
            return

        if self.state == "WAIT_APPROACH":
            if self.paths["approach"]:
                # Approach path uses its own absolute header stamp.
                self.state = "APPROACH"
                self.get_logger().info("Starting approach to docking point")
            else:
                self.stop()
                return

        if self.state == "APPROACH":
            done = self._follow_path("approach", DOCK_YAW, APPROACH_MAX_SPEED)
            if done:
                self.stop()
                self.state = "ATTACH_PENDING"
                self.get_logger().info("Docking position reached; requesting attach")
            return

        if self.state == "NUDGE":
            wheels, dist = self.nudge_ctl.step(
                self.pose, self.nudge_target, DOCK_YAW)
            if dist <= 0.002 or self.now_seconds() - self.nudge_start > 1.5:
                self.stop()
                self.state = "ATTACH_PENDING"
            else:
                self.publish_wheels(wheels)
            return

        if self.state == "ATTACH_PENDING":
            self.stop()
            self.request_attach()
            return

        if self.state == "ATTACHING":
            self.stop()
            return

        if self.state == "CARRY":
            # /carry_plan is the crate-centre path, not the robot-centre path.
            done = self._follow_path("carry", DOCK_YAW, CARRY_MAX_SPEED, offset=SLOT)
            if done:
                self.stop()
                self.state = "DETACH_PENDING"
                self.get_logger().info("Payload reached hexagon centre; requesting detach")
            return

        if self.state == "DETACH_PENDING":
            self.stop()
            self.request_detach()
            return

        if self.state == "DETACHING":
            self.stop()
            return

        if self.state == "RETURN":
            done = self._follow_path("return", START_YAW, RETURN_MAX_SPEED)
            if done:
                self.stop()
                self.state = "COMPLETE"
                self.get_logger().info("Returned to the start circle")
                self.get_logger().info("task 3A complete")
            return

        if self.state in ("COMPLETE", "ERROR"):
            self.stop()
            return


def main():
    rclpy.init()
    node = PathFollower()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.stop()
        except Exception:
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
