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
*  This script is to implement Task 3B of Hola The Explorer (HE) Theme (eYRC 2026-27).
*
*****************************************************************************************
'''

# Team ID:          HE_4722
# Author List:      Team 4722
# Filename:         path_follower.py
# Functions:        body_velocity_to_wheel_speeds, body_to_wheels, yaw_from_quat,
#                   wrap, to_body, stamp_seconds, path_to_traj, position_at,
#                   GoToPoint, SharedCoordinator, RobotNode, main
# Global variables: ROBOTS, CONTROL_HZ, LEAD, DOCKING_SLOTS, STANDOFF_DISTANCE,
#                   STANDOFF_SLOTS, DOCK_YAWS, PAYLOAD_NAME, DESTINATION,
#                   LATCHED, APPROACH_SPEED_MAX, CARRY_SPEED_MAX, CREEP_SPEED_MAX,
#                   BACK_AWAY_SPEED_MAX, WHEEL_RADIUS_M, CHASSIS_RADIUS_M,
#                   WHEEL_ANGLES_RAD, IK_MATRIX, _CTRL_LIMIT, COORDINATOR

import math
import threading
import numpy as np

import rclpy
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Float64MultiArray
from hb_description.srv import AttachPayload, DetachPayload


ROBOTS = ("r1", "r2", "r3")
CONTROL_HZ = 50.0
LEAD = 0.02

DOCKING_SLOTS = {
    "r1": (0.0, -0.1827),
    "r2": (-0.1796, 0.0),
    "r3": (0.0, 0.1827),
}

STANDOFF_DISTANCE = 0.06

STANDOFF_SLOTS = {
    "r1": (0.0, -0.1827 - STANDOFF_DISTANCE),
    "r2": (-0.1796 - STANDOFF_DISTANCE, 0.0),
    "r3": (0.0, 0.1827 + STANDOFF_DISTANCE),
}

DOCK_YAWS = {
    "r1": math.pi / 2.0,     # facing down (+y)
    "r2": 0.0,               # facing right (+x)
    "r3": -math.pi / 2.0,    # facing up (-y)
}

PAYLOAD_NAME = "payload_gamma"
DESTINATION = (1.2192, 1.2192)

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)

APPROACH_SPEED_MAX = 0.30
CARRY_SPEED_MAX = 0.24
CREEP_SPEED_MAX = 0.07
BACK_AWAY_SPEED_MAX = 0.16

# --- Inter-robot safety (robot contact happens at 2 * 0.06412 = 0.128 m) --------------
SEP_STOP = 0.16          # below this centre-to-centre gap, never drive toward another robot
SEP_SLOW = 0.22          # between SEP_STOP and SEP_SLOW the closing speed is ramped down
# --- Shared schedule clock: time only advances while every robot is on schedule -------
LAG_FULL = 0.10          # lag (m) behind scheduled point below which the clock runs at full rate
LAG_STOP = 0.20          # lag (m) at which the clock is frozen

# -----------------------------------------------------------------------------
# Kinematics: 3-Wheel Holonomic Omni-Drive
# -----------------------------------------------------------------------------
WHEEL_RADIUS_M = 0.0255
CHASSIS_RADIUS_M = 0.06412
WHEEL_ANGLES_RAD = np.radians([30.0, 150.0, 270.0])

IK_MATRIX = np.column_stack((
    np.cos(WHEEL_ANGLES_RAD),
    np.sin(WHEEL_ANGLES_RAD),
    np.full(3, CHASSIS_RADIUS_M)
)) / WHEEL_RADIUS_M

_CTRL_LIMIT = 30.0


def body_velocity_to_wheel_speeds(vx, vy, wz):
    body_velocity = np.array([vx, vy, wz], dtype=float)
    return (IK_MATRIX @ body_velocity).tolist()


def body_to_wheels(vx, vy, wz):
    wheels = np.asarray(body_velocity_to_wheel_speeds(vx, vy, wz), dtype=float)
    peak = float(np.max(np.abs(wheels))) if wheels.size else 0.0
    if peak > _CTRL_LIMIT:
        wheels = wheels * (_CTRL_LIMIT / peak)
    return [float(w) for w in wheels]


def yaw_from_quat(w, x, y, z):
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def wrap(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def to_body(vx_arena, vy_arena, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return (c * vx_arena + s * vy_arena,
            -s * vx_arena + c * vy_arena)


def stamp_seconds(stamp):
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def path_to_traj(msg):
    """Convert nav_msgs/Path to [(t, x, y), ...]."""
    if not msg.poses:
        return []
    base_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
    traj = []
    for p in msg.poses:
        p_ns = p.header.stamp.sec * 1_000_000_000 + p.header.stamp.nanosec
        rel_t = max(0.0, (p_ns - base_ns) * 1e-9) if base_ns > 0 else stamp_seconds(p.header.stamp)
        traj.append((rel_t, float(p.pose.position.x), float(p.pose.position.y)))
    return traj


def position_at(traj, t):
    """Interpolate (x, y) along trajectory at time t."""
    if not traj:
        return (0.0, 0.0)
    if t <= traj[0][0]:
        return traj[0][1:]
    for (t0, x0, y0), (t1, x1, y1) in zip(traj, traj[1:]):
        if t <= t1:
            u = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
            return (x0 + (x1 - x0) * u, y0 + (y1 - y0) * u)
    return traj[-1][1:]


# -----------------------------------------------------------------------------
# Closed-Loop Position and Orientation Controller
# -----------------------------------------------------------------------------
def limit_closing_velocity(x, y, vx, vy, others):
    """Remove the part of the commanded velocity that drives toward another robot once it is
    closer than SEP_SLOW. Sideways motion is kept, so robots slide past instead of deadlocking,
    and a robot can never push into another one."""
    for ox, oy in others:
        ex, ey = ox - x, oy - y
        d = math.hypot(ex, ey)
        if d < 1e-6 or d >= SEP_SLOW:
            continue
        ux, uy = ex / d, ey / d
        closing = vx * ux + vy * uy
        if closing <= 0.0:
            continue
        allowed = max(0.0, min(1.0, (d - SEP_STOP) / (SEP_SLOW - SEP_STOP)))
        cut = closing * (1.0 - allowed)
        vx -= cut * ux
        vy -= cut * uy
    return vx, vy


class GoToPoint:
    def __init__(self, v_max=APPROACH_SPEED_MAX, w_max=1.5, kp=3.0, ki=0.4, kd=0.08,
                 kyaw=3.5, kiyaw=0.2, kdyaw=0.08, dt=1.0 / CONTROL_HZ):
        self.v_max = float(v_max)
        self.w_max = float(w_max)
        self.kp, self.ki, self.kd = kp, ki, kd
        self.kyaw, self.kiyaw, self.kdyaw = kyaw, kiyaw, kdyaw
        self.dt = dt
        self.reset()

    def reset(self):
        self.int_x = 0.0
        self.int_y = 0.0
        self.int_yaw = 0.0
        self.prev_x = None
        self.prev_y = None
        self.prev_yaw = None

    def step(self, pose, target, hold_yaw, others=None):
        x, y, yaw = pose
        tx, ty = target
        ex, ey = tx - x, ty - y
        dist = math.hypot(ex, ey)
        dt = max(self.dt, 1e-6)

        # Anti-windup integral accumulator when close
        if dist < 0.06:
            self.int_x = max(-0.04, min(0.04, self.int_x + ex * dt))
            self.int_y = max(-0.04, min(0.04, self.int_y + ey * dt))
        else:
            self.int_x = 0.0
            self.int_y = 0.0

        dx = 0.0 if self.prev_x is None else (ex - self.prev_x) / dt
        dy = 0.0 if self.prev_y is None else (ey - self.prev_y) / dt

        vx_a = self.kp * ex + self.ki * self.int_x + self.kd * dx
        vy_a = self.kp * ey + self.ki * self.int_y + self.kd * dy
        speed = math.hypot(vx_a, vy_a)
        if speed > self.v_max and speed > 0.0:
            scale = self.v_max / speed
            vx_a *= scale
            vy_a *= scale

        if others:
            vx_a, vy_a = limit_closing_velocity(x, y, vx_a, vy_a, others)

        yaw_error = wrap(hold_yaw - yaw)
        if abs(yaw_error) < 0.2:
            self.int_yaw = max(-0.15, min(0.15, self.int_yaw + yaw_error * dt))
        else:
            self.int_yaw = 0.0

        dyaw = 0.0 if self.prev_yaw is None else wrap(yaw_error - self.prev_yaw) / dt
        wz = self.kyaw * yaw_error + self.kiyaw * self.int_yaw + self.kdyaw * dyaw
        wz = max(-self.w_max, min(self.w_max, wz))

        self.prev_x, self.prev_y, self.prev_yaw = ex, ey, yaw_error
        vx_b, vy_b = to_body(vx_a, vy_a, yaw)
        return body_to_wheels(vx_b, vy_b, wz), dist, abs(yaw_error)


# -----------------------------------------------------------------------------
# Global Multi-Robot Coordination State
# -----------------------------------------------------------------------------
class SharedCoordinator:
    def __init__(self):
        self.in_position = {r: False for r in ROBOTS}
        self.docked = {r: False for r in ROBOTS}
        self.attached = {r: False for r in ROBOTS}
        self.carried = {r: False for r in ROBOTS}
        self.detached = {r: False for r in ROBOTS}
        self.backed_away = {r: False for r in ROBOTS}

        self.all_in_position_logged = False
        self.all_docked_logged = False
        self.all_attached_logged = False
        self.all_detached_logged = False
        self.task_complete_logged = False

        self.carry_start_time = None
        self.back_away_start_time = None
        self.release_poses = {}

        # live positions of all robots (for the inter-robot safety layer)
        self.xy = {}
        # shared approach schedule clock (seconds since the plan start); see advance_clock()
        self._lock = threading.Lock()
        self.sched_t = None
        self._last_wall = None
        self.gates = {r: 1.0 for r in ROBOTS}

    def others_of(self, robot):
        return [p for r, p in self.xy.items() if r != robot]

    def advance_clock(self, wall_now, since_start):
        """Advance the shared schedule clock by the elapsed time x min(gate of robots still approaching).
        If any robot falls behind its scheduled point the clock slows/stops for ALL robots, so the
        relative timing the planner guaranteed collision-free is preserved."""
        with self._lock:
            if self.sched_t is None:
                if since_start < 0.0:
                    return None
                self.sched_t = 0.0
                self._last_wall = wall_now
                return self.sched_t
            dt = max(0.0, wall_now - self._last_wall)
            self._last_wall = wall_now
            active = [self.gates[r] for r in ROBOTS if not self.in_position[r]]
            gate = min(active) if active else 1.0
            self.sched_t += dt * gate
            return self.sched_t


COORDINATOR = SharedCoordinator()


# -----------------------------------------------------------------------------
# RobotNode (task_3b_r1, task_3b_r2, task_3b_r3)
# -----------------------------------------------------------------------------
class RobotNode(Node):
    def __init__(self, robot):
        super().__init__(f"task_3b_{robot}")
        self.robot = robot
        self.pose = None
        self.approach_traj = None
        self.carry_traj = None
        self.approach_start_time = None

        self.state = "APPROACH"
        self.ctl = GoToPoint()
        self.nudge_dir = 1.0
        self.nudge_ticks = 0
        self.dock_trim_fwd = 0.0
        self.attach_retry_delay = 0
        self.back_away_start_pose = None

        self.standoff_settle_ticks = 0
        self.dock_settle_ticks = 0

        # Service clients
        self.attach_cli = self.create_client(AttachPayload, f"/{robot}/attach_payload")
        self.detach_cli = self.create_client(DetachPayload, f"/{robot}/detach_payload")
        self.attach_pending = False
        self.detach_pending = False

        # ROS subscriptions and publisher
        self.create_subscription(Odometry, f"/{robot}/odom", self.on_odom, 10)
        self.create_subscription(Path, f"/{robot}/plan", self.on_approach_plan, LATCHED)
        self.create_subscription(Path, "/carry_plan", self.on_carry_plan, LATCHED)
        self.wheel_pub = self.create_publisher(Float64MultiArray, f"/{robot}/wheel_commands", 10)

        self.timer = self.create_timer(1.0 / CONTROL_HZ, self.tick)

    def on_odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = yaw_from_quat(q.w, q.x, q.y, q.z)
        self.pose = (float(p.x), float(p.y), yaw)
        COORDINATOR.xy[self.robot] = (float(p.x), float(p.y))

    def on_approach_plan(self, msg):
        if self.approach_traj is None and msg.poses:
            self.approach_traj = path_to_traj(msg)
            self.approach_start_time = Time.from_msg(msg.header.stamp)

    def on_carry_plan(self, msg):
        if self.carry_traj is None and msg.poses:
            self.carry_traj = path_to_traj(msg)

    def get_dock_goal(self):
        """Compute the final attach docking slot against the payload."""
        if self.carry_traj is not None:
            payload_xy = self.carry_traj[0][1:]
        elif self.approach_traj is not None:
            standoff_goal = self.approach_traj[-1][1:]
            so_dx, so_dy = STANDOFF_SLOTS[self.robot]
            payload_xy = (standoff_goal[0] - so_dx, standoff_goal[1] - so_dy)
        else:
            return (0.0, 0.0)
        dock_dx, dock_dy = DOCKING_SLOTS[self.robot]
        fwd = getattr(self, "dock_trim_fwd", 0.0)
        if self.robot == "r1":
            return (payload_xy[0] + dock_dx, payload_xy[1] + dock_dy + fwd)
        elif self.robot == "r2":
            return (payload_xy[0] + dock_dx + fwd, payload_xy[1] + dock_dy)
        else:
            return (payload_xy[0] + dock_dx, payload_xy[1] + dock_dy - fwd)

    def send_wheels(self, wheels):
        self.wheel_pub.publish(Float64MultiArray(data=[float(w) for w in wheels]))

    def request_attach(self):
        if self.attach_pending or COORDINATOR.attached[self.robot]:
            return
        if not self.attach_cli.service_is_ready():
            return
        self.attach_pending = True
        req = AttachPayload.Request()
        req.payload_name = PAYLOAD_NAME
        dock_x, dock_y = self.get_dock_goal()
        robot_x, robot_y = self.pose[:2]
        yaw = DOCK_YAWS[self.robot]
        dx, dy = dock_x - robot_x, dock_y - robot_y
        forward = dx * math.cos(yaw) + dy * math.sin(yaw)
        side = -dx * math.sin(yaw) + dy * math.cos(yaw)
        trim = getattr(self, "dock_trim_fwd", 0.0)
        self.get_logger().info(
            f"[ATTACH_CHECK] {self.robot} "
            f"forward={1000*forward:+.1f}mm side={1000*side:+.1f}mm "
            f"trim={1000*trim:+.1f}mm pose=({robot_x:.4f},{robot_y:.4f}) "
            f"goal=({dock_x:.4f},{dock_y:.4f})"
        )
        future = self.attach_cli.call_async(req)
        future.add_done_callback(self.on_attach_reply)

    def on_attach_reply(self, future):
        self.attach_pending = False
        try:
            reply = future.result()
        except Exception as exc:
            self.get_logger().error(f"Attach failed: {exc}")
            return
        if reply is not None and (reply.success or "Already attached" in reply.message):
            COORDINATOR.attached[self.robot] = True
            self.get_logger().info(f"[{self.robot}] attached successfully")
        else:
            msg = reply.message if reply else "no reply"
            self.get_logger().warn(f"[{self.robot}] Attach refused ({msg})")
            low = msg.lower()
            if "not close" in low or "drive up" in low or "far" in low:
                self.dock_trim_fwd = getattr(self, "dock_trim_fwd", 0.0) + 0.003
            elif "too close" in low or "back off" in low or "inside" in low:
                self.dock_trim_fwd = getattr(self, "dock_trim_fwd", 0.0) - 0.003
            self.attach_retry_delay = 15
            self.state = "ATTACH_WAIT"

    def request_detach(self):
        if self.detach_pending or COORDINATOR.detached[self.robot]:
            return
        if not self.detach_cli.service_is_ready():
            return
        self.detach_pending = True
        req = DetachPayload.Request()
        req.payload_name = PAYLOAD_NAME
        future = self.detach_cli.call_async(req)
        future.add_done_callback(self.on_detach_reply)

    def on_detach_reply(self, future):
        self.detach_pending = False
        try:
            reply = future.result()
        except Exception as exc:
            self.get_logger().error(f"Detach failed: {exc}")
            return
        if reply is not None and (reply.success or "not attached" in reply.message.lower()):
            COORDINATOR.detached[self.robot] = True
            self.get_logger().info(f"[{self.robot}] detached successfully")
        else:
            msg = reply.message if reply else "no reply"
            self.get_logger().warn(f"[{self.robot}] Detach refused ({msg})")

    def tick(self):
        if self.pose is None:
            self.send_wheels((0.0, 0.0, 0.0))
            return

        now_sec = self.get_clock().now().nanoseconds * 1e-9

        # ---------------------------------------------------------------------
        # 1. Approach Phase: Follow /rN/plan to Standoff Position (keeps distance)
        # ---------------------------------------------------------------------
        if self.state == "APPROACH":
            if self.approach_traj is None or self.approach_start_time is None:
                self.send_wheels((0.0, 0.0, 0.0))
                return
            wall_now = self.get_clock().now().nanoseconds * 1e-9
            since_start = (self.get_clock().now() - self.approach_start_time).nanoseconds * 1e-9
            if since_start < 0:
                self.send_wheels((0.0, 0.0, 0.0))
                return
            t = COORDINATOR.advance_clock(wall_now, since_start)
            if t is None:
                self.send_wheels((0.0, 0.0, 0.0))
                return

            standoff_goal = self.approach_traj[-1][1:]
            dock_yaw = DOCK_YAWS[self.robot]
            dist_to_standoff = math.hypot(self.pose[0] - standoff_goal[0], self.pose[1] - standoff_goal[1])

            # How far behind its *scheduled* point is this robot? Feed that back into the shared clock.
            sched_xy = position_at(self.approach_traj, t) if t < self.approach_traj[-1][0] else standoff_goal
            lag = math.hypot(self.pose[0] - sched_xy[0], self.pose[1] - sched_xy[1])
            COORDINATOR.gates[self.robot] = max(0.0, min(1.0, (LAG_STOP - lag) / (LAG_STOP - LAG_FULL)))

            target_xy = position_at(self.approach_traj, t + LEAD) if t < self.approach_traj[-1][0] else standoff_goal
            hold_yaw = dock_yaw

            self.ctl.v_max = APPROACH_SPEED_MAX
            wheels, dist, yaw_err = self.ctl.step(self.pose, target_xy, hold_yaw,
                                                  others=COORDINATOR.others_of(self.robot))

            # Settle closely onto standoff slot (maintains distance from payload)
            if dist_to_standoff < 0.02 and yaw_err < 0.08:
                self.standoff_settle_ticks += 1
            else:
                self.standoff_settle_ticks = 0

            if (self.standoff_settle_ticks >= 4) or (t >= self.approach_traj[-1][0] + 0.5 and dist_to_standoff < 0.035 and yaw_err < 0.10):
                COORDINATOR.in_position[self.robot] = True
                self.send_wheels((0.0, 0.0, 0.0))
                self.state = "WAIT_ALL_IN_POSITION"
                self.get_logger().info(f"[{self.robot}] in standoff position (safe distance held)")
                return

            self.send_wheels(wheels)
            return

        # ---------------------------------------------------------------------
        # 2. Barrier: Wait until ALL THREE robots are in position before docking
        # ---------------------------------------------------------------------
        if self.state == "WAIT_ALL_IN_POSITION":
            standoff_goal = self.approach_traj[-1][1:]
            dock_yaw = DOCK_YAWS[self.robot]
            wheels, _, _ = self.ctl.step(self.pose, standoff_goal, dock_yaw,
                                         others=COORDINATOR.others_of(self.robot))
            self.send_wheels(wheels)

            if all(COORDINATOR.in_position.values()):
                if not COORDINATOR.all_in_position_logged:
                    COORDINATOR.all_in_position_logged = True
                    self.get_logger().info("all three robots in position; moving forward to attach payload")
                self.ctl.reset()
                self.dock_settle_ticks = 0
                self.dock_total_ticks = 0
                self.dock_trim_fwd = {"r1": 0.0015, "r2": 0.003}.get(self.robot, 0.0)
                self.state = "CREEP_TO_DOCK"
            return

        # ---------------------------------------------------------------------
        # 3. Synchronized Creep to Dock: All three robots gently close the distance
        # ---------------------------------------------------------------------
        if self.state == "CREEP_TO_DOCK":
            dock_goal = self.get_dock_goal()
            dock_yaw = DOCK_YAWS[self.robot]

            self.ctl.v_max = CREEP_SPEED_MAX
            wheels, dist_to_dock, yaw_err = self.ctl.step(self.pose, dock_goal, dock_yaw)

            if dist_to_dock < 0.006 and yaw_err < 0.05:
                self.dock_settle_ticks += 1
            else:
                self.dock_settle_ticks = 0

            self.dock_total_ticks = getattr(self, "dock_total_ticks", 0) + 1

            settled = self.dock_settle_ticks >= 5
            relaxed = (
                self.dock_total_ticks >= 80
                and dist_to_dock < 0.006
                and yaw_err < 0.06
            )
            timed_out = self.dock_total_ticks >= 150

            if settled or relaxed or timed_out:
                COORDINATOR.docked[self.robot] = True
                self.send_wheels((0.0, 0.0, 0.0))
                self.state = "WAIT_ALL_DOCKED"
                self.get_logger().info(f"[{self.robot}] arrived at docking slot")

                if self.robot == "r1":
                    if settled:
                        reason = "settled"
                    elif relaxed:
                        reason = "80_tick_tolerance"
                    else:
                        reason = "150_tick_timeout"
                    self.get_logger().info(
                        f"[R1_READY] reason={reason} ticks={self.dock_total_ticks} "
                        f"dist={dist_to_dock * 1000:.1f}mm yaw={yaw_err:.3f}rad"
                    )
                return

            self.send_wheels(wheels)
    
            return

        # ---------------------------------------------------------------------
        # 4. Barrier: Wait until ALL THREE robots are docked, then request attach
        # ---------------------------------------------------------------------
        if self.state == "WAIT_ALL_DOCKED":
            dock_goal = self.get_dock_goal()
            dock_yaw = DOCK_YAWS[self.robot]

            self.ctl.v_max = CREEP_SPEED_MAX
            wheels, _, _ = self.ctl.step(self.pose, dock_goal, dock_yaw)
            self.send_wheels(wheels)

            if all(COORDINATOR.docked.values()):
                if not COORDINATOR.all_docked_logged:
                    COORDINATOR.all_docked_logged = True
                    self.get_logger().info("all three docked; sending attach requests")
                self.send_wheels((0.0, 0.0, 0.0))
                self.attach_retry_delay = 5 if self.robot == "r1" else 20
                self.state = "ATTACH_WAIT"
            return

        # ---------------------------------------------------------------------
        # 5. Barrier: Wait until all 3 robots confirm attachment
        # ---------------------------------------------------------------------
        if self.state == "ATTACH_WAIT" or self.state == "NUDGE":
            if not COORDINATOR.attached[self.robot]:
                dock_goal = self.get_dock_goal()
                dock_yaw = DOCK_YAWS[self.robot]
                self.ctl.v_max = CREEP_SPEED_MAX
                wheels, dist_to_dock, yaw_err = self.ctl.step(
                    self.pose, dock_goal, dock_yaw
                )
                self.send_wheels(wheels)

                if getattr(self, "attach_retry_delay", 0) > 0:
                    self.attach_retry_delay -= 1
                elif not self.attach_pending:
                    if self.robot == "r1":
                        self.get_logger().info(
                            f"[R1_ATTACH] dist={dist_to_dock * 1000:.1f}mm "
                            f"yaw={yaw_err:.3f}rad "
                            f"trim={getattr(self, 'dock_trim_fwd', 0.0) * 1000:.1f}mm"
                        )
                    self.request_attach()
            else:
                self.send_wheels((0.0, 0.0, 0.0))
                if self.carry_traj and all(COORDINATOR.attached.values()):
                    with COORDINATOR._lock:
                        if COORDINATOR.carry_start_time is None:
                            COORDINATOR.carry_start_time = now_sec + 0.1
                            COORDINATOR.all_attached_logged = True
                            self.get_logger().info("all three attached; starting carry")
                    self.ctl.reset()
                    self.state = "CARRY"
            return

        # ---------------------------------------------------------------------
        # 5. Cooperative Carry Phase: Move together as one rigid body
        # ---------------------------------------------------------------------
        if self.state == "CARRY":
            if self.carry_traj is None or COORDINATOR.carry_start_time is None:
                self.send_wheels((0.0, 0.0, 0.0))
                return

            t = now_sec - COORDINATOR.carry_start_time
            t_end = self.carry_traj[-1][0]

            payload_target = position_at(self.carry_traj, t + LEAD) if t < t_end else self.carry_traj[-1][1:]
            dx_slot, dy_slot = DOCKING_SLOTS[self.robot]

            # Maintain rigid offset relative to payload centre
            robot_target = (payload_target[0] + dx_slot, payload_target[1] + dy_slot)
            hold_yaw = DOCK_YAWS[self.robot]

            self.ctl.v_max = CARRY_SPEED_MAX
            wheels, dist, _ = self.ctl.step(self.pose, robot_target, hold_yaw)

            # Check arrival at destination hexagon
            dest_slot = (DESTINATION[0] + dx_slot, DESTINATION[1] + dy_slot)
            dist_to_dest = math.hypot(self.pose[0] - dest_slot[0], self.pose[1] - dest_slot[1])

            if t >= t_end and dist_to_dest < 0.020:
                COORDINATOR.carried[self.robot] = True
                self.send_wheels((0.0, 0.0, 0.0))
                self.state = "WAIT_ALL_CARRIED"
                return

            self.send_wheels(wheels)
            return

        # ---------------------------------------------------------------------
        # 6. Barrier: Wait until all 3 robots arrive before detaching
        # ---------------------------------------------------------------------
        if self.state == "WAIT_ALL_CARRIED":
            dx_slot, dy_slot = DOCKING_SLOTS[self.robot]
            dest_slot = (DESTINATION[0] + dx_slot, DESTINATION[1] + dy_slot)
            hold_yaw = DOCK_YAWS[self.robot]
            self.ctl.v_max = CREEP_SPEED_MAX
            wheels, _, _ = self.ctl.step(self.pose, dest_slot, hold_yaw)
            self.send_wheels(wheels)

            if all(COORDINATOR.carried.values()):
                self.send_wheels((0.0, 0.0, 0.0))
                self.request_detach()
                self.state = "DETACH_WAIT"
            return

        # ---------------------------------------------------------------------
        # 7. Barrier: Wait until all 3 robots confirm detachment
        # ---------------------------------------------------------------------
        if self.state == "DETACH_WAIT":
            self.send_wheels((0.0, 0.0, 0.0))
            if not COORDINATOR.detached[self.robot] and not self.detach_pending:
                self.request_detach()

            if all(COORDINATOR.detached.values()):
                if not COORDINATOR.all_detached_logged:
                    COORDINATOR.all_detached_logged = True
                    self.get_logger().info("all three let go")
                    COORDINATOR.back_away_start_time = now_sec
                self.back_away_start_pose = (self.pose[0], self.pose[1])
                self.ctl.reset()
                self.state = "BACK_AWAY"
            return

        # ---------------------------------------------------------------------
        # 8. Backing Away Phase: Reverse straight back from the payload
        # ---------------------------------------------------------------------
        if self.state == "BACK_AWAY":
            start_p = self.back_away_start_pose if self.back_away_start_pose is not None else self.pose
            hold_yaw = DOCK_YAWS[self.robot]
            back_dist = 0.20

            # Back straight away along heading
            if self.robot == "r1":
                # r1 is above (+y facing), backs up in -y
                target_xy = (start_p[0], start_p[1] - back_dist)
            elif self.robot == "r2":
                # r2 is left (+x facing), backs left in -x
                target_xy = (start_p[0] - back_dist, start_p[1])
            else:
                # r3 is below (-y facing), backs down in +y
                target_xy = (start_p[0], start_p[1] + back_dist)

            self.ctl.v_max = BACK_AWAY_SPEED_MAX
            wheels, dist, _ = self.ctl.step(self.pose, target_xy, hold_yaw)

            elapsed = now_sec - (COORDINATOR.back_away_start_time if COORDINATOR.back_away_start_time else now_sec)
            if dist < 0.020 or elapsed > 3.0:
                COORDINATOR.backed_away[self.robot] = True
                self.send_wheels((0.0, 0.0, 0.0))
                self.state = "COMPLETE"
                return

            self.send_wheels(wheels)
            return

        # ---------------------------------------------------------------------
        # 9. Complete
        # ---------------------------------------------------------------------
        if self.state == "COMPLETE":
            self.send_wheels((0.0, 0.0, 0.0))
            if all(COORDINATOR.backed_away.values()) and not COORDINATOR.task_complete_logged:
                COORDINATOR.task_complete_logged = True
                self.get_logger().info("task 3B complete")
            return


# -----------------------------------------------------------------------------
# Main Entry Point
# -----------------------------------------------------------------------------
def main(args=None):
    rclpy.init(args=args)
    nodes = [RobotNode(r) for r in ROBOTS]
    executor = MultiThreadedExecutor(num_threads=len(ROBOTS))
    for n in nodes:
        executor.add_node(n)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        for n in nodes:
            try:
                n.send_wheels((0.0, 0.0, 0.0))
                n.destroy_node()
            except Exception:
                pass
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
