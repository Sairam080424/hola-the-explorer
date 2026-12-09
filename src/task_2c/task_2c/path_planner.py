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
*  This script is to implement Task 2C of Hola The Explorer (HE) Theme (eYRC 2026-27).
*
*****************************************************************************************
'''

# Team ID:          [ Team-ID ]
# Author List:      [ Names of team members who worked on this file, separated by comma ]
# Filename:         path_planner.py
# Functions:        [ Add every extra helper function you write to this list ]
# Global variables: [ Add every extra global variable you declare to this list ]


############################ WHAT YOU HAVE TO DO ##############################
#
#  r1, r2 and r3 must each reach their goal without touching an obstacle or
#  each other. A wall with ONE gap crosses the arena and the goals cross
#  sides, so the robots must take the gap one at a time. This node plans all
#  three ONCE and publishes each on /rN/plan; path_follower.py drives them.
#
#    camera frame --frame_to_occupancy()--> grid       (given)
#                 --remove_drivable()-----> grid       (from Task 2B)
#                 --planning_grid()-------> blocked    (given)
#                 --plan_all()------------> plans      (YOURS)
#                 --to_path_msg()---------> /rN/plan   (from Task 2B)
#
#  A plan is [(t, x, y), ...]: be at (x, y) t seconds after setting off. All
#  three share one start time, so the TIMES are what keep the robots apart.
#
#  Frame (/rN/odom): origin at the arena's TOP-LEFT corner, x right, y DOWN.
#
#  Run:  ros2 launch hb_description task2c.launch.py
#        ros2 run task_2c path_planner
#        ros2 run task_2c path_follower
#
###############################################################################

import math

import cv2
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path

################# ADD EXTRA IMPORTS / GLOBALS HERE ############

###############################################################


# ----------------------------------------------------- arena (given, do not edit)
ROBOTS = ("r1", "r2", "r3")          # also the planning order
START_CIRCLES = [(0.8969, 2.2616), (1.2192, 2.2616), (1.5415, 2.2616)]
GOALS = {"r1": (1.9992, 0.7992),     # the goals cross sides
         "r2": (1.2192, 0.5392),
         "r3": (0.4392, 0.7992)}
ARENA_SIZE = 2.4384                  # m
ROBOT_RADIUS = 0.084                 # m
SAFETY_MARGIN = 0.030                # m, kept clear on top of the robot radius

# ----------------------------------------------------- camera (given)
CAMERA_URL = "http://127.0.0.1:8080/stream"
ARENA_LEFT, ARENA_TOP, ARENA_PIXELS = 304, 24, 671       # floor square in the image
GRID_CELLS = 244                     # occupancy grid is GRID_CELLS x GRID_CELLS
CELL_SIZE = ARENA_SIZE / GRID_CELLS  # m, about 1 cm
SAND_LOW, SAND_HIGH = (10, 40, 170), (30, 120, 255)      # sand colour, HSV

# ----------------------------------------------------- planning (tunable)
PLAN_CELL = 0.04                     # m, planning grid cell
PLAN_SPEED = 0.37                  # m/s, the speed the paths are timed at
ROBOT_CLEARANCE = 0.26               # m, keep two robots' plans this far apart
START_DELAY = 2.0                    # s, from publishing to setting off

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


######################### OCCUPANCY GRID ######################

def read_frame(url=CAMERA_URL):
    """Given. One BGR frame from the overhead camera."""
    cap = cv2.VideoCapture(url)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("no frame from %s -- is task2c.launch.py running?" % url)
    return frame


def crop_arena(frame):
    """Given. The arena floor only, ARENA_PIXELS square."""
    return frame[ARENA_TOP:ARENA_TOP + ARENA_PIXELS, ARENA_LEFT:ARENA_LEFT + ARENA_PIXELS]


def frame_to_occupancy(frame):
    """Given. Frame -> grid[row, col] = grid[y, x], True = obstacle.
    Only sand is free. To view: cv2.imshow("g", np.where(grid, 0, 255).astype(np.uint8))"""
    hsv = cv2.cvtColor(cv2.medianBlur(crop_arena(frame), 5), cv2.COLOR_BGR2HSV)
    obstacles = cv2.bitwise_not(cv2.inRange(hsv, SAND_LOW, SAND_HIGH))
    # drop specks and thin painted lines, then fill the holes inside each obstacle
    obstacles = cv2.morphologyEx(obstacles, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(obstacles, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(obstacles, contours, -1, 255, cv2.FILLED)
    # one pixel per cell; a cell is an obstacle if any part of it is
    small = cv2.resize(obstacles, (GRID_CELLS, GRID_CELLS), interpolation=cv2.INTER_AREA)
    return small > 0


def clear_circle(occupied, xy, radius):
    """Given. Free every cell within `radius` m of point xy (in place)."""
    rows, cols = np.indices(occupied.shape)
    x, y = (cols + 0.5) * CELL_SIZE, (rows + 0.5) * CELL_SIZE
    occupied[(x - xy[0]) ** 2 + (y - xy[1]) ** 2 <= radius ** 2] = False


def remove_drivable(frame, occupied, robots, goals):
    """Clear drivable floor markings, starts, robots, and goal markers."""

    crop = crop_arena(frame)
    hsv = cv2.cvtColor(
        cv2.medianBlur(crop, 5),
        cv2.COLOR_BGR2HSV
    )

    # Match the Task 2B floor-marking treatment.
    # This is a starting assumption; inspect the occupancy image to ensure
    # real obstacles and payloads are not removed by this mask.
    coloured_paint = (
        (hsv[:, :, 1] >= 55) &
        (hsv[:, :, 2] >= 65)
    )

    coloured_paint_grid = cv2.resize(
        coloured_paint.astype(np.uint8),
        (GRID_CELLS, GRID_CELLS),
        interpolation=cv2.INTER_NEAREST
    ).astype(bool)

    occupied[coloured_paint_grid] = False

    # Clear the three known starting regions.
    for point in START_CIRCLES:
        clear_circle(occupied, point, 0.13)

    # Clear the observed robot footprints.
    for point in robots:
        clear_circle(
            occupied,
            point,
            ROBOT_RADIUS + 0.025
        )

    # Clear goal-marker regions.
    for point in goals:
        clear_circle(
            occupied,
            point,
            ROBOT_RADIUS + 0.045
        )

    return occupied
    ##################################################


######################### PLANNING GRID #######################

def planning_grid(occupied, pad=None, wall_pad=None, shrink=0.0):
    """Convert the fine occupancy map to a planning grid. True = blocked.
    pad      : obstacle inflation (m). Default = robot radius + safety margin.
    wall_pad : keep-out next to the arena border (m). Default = ROBOT_RADIUS.
    This is the ONLY place the grid is built; diagnostics call it too."""
    if pad is None:
        pad = ROBOT_RADIUS + SAFETY_MARGIN
    if wall_pad is None:
        wall_pad = ROBOT_RADIUS

    occ = occupied.astype(np.uint8)
    if shrink > 0:                      # camera/shadow over-blocking compensation
        ks = int(math.ceil(shrink / CELL_SIZE))
        occ = cv2.erode(occ, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * ks + 1, 2 * ks + 1)))
    k = int(math.ceil(pad / CELL_SIZE))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    inflated = cv2.dilate(occ, disc).astype(bool)

    n = int(round(ARENA_SIZE / PLAN_CELL))
    centre = (np.arange(n) + 0.5) * PLAN_CELL
    fine = np.minimum((centre / CELL_SIZE).astype(int), GRID_CELLS - 1)
    blocked = inflated[np.ix_(fine, fine)].T          # [x, y]

    near_wall = (centre < wall_pad) | (centre > ARENA_SIZE - wall_pad)
    blocked[near_wall, :] = True
    blocked[:, near_wall] = True
    return blocked


def spatial_reachable(blocked, start, goal):
    """Same 8-connected, no-corner-cutting rule plan_all() uses.
    Returns (goal_reached, cells_reached)."""
    from collections import deque
    n_x, n_y = blocked.shape
    seen, q = {start}, deque([start])
    while q:
        x, y = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < n_x and 0 <= ny < n_y) or blocked[nx, ny] or (nx, ny) in seen:
                continue
            if dx and dy and (blocked[x + dx, y] or blocked[x, y + dy]):
                continue
            seen.add((nx, ny))
            q.append((nx, ny))
    return goal in seen, len(seen)


def choose_grid(occupied, starts):
    """Try settings from safest to loosest; return the first grid in which
    EVERY robot's start connects to its goal. Returns (blocked, settings)."""
    full = ROBOT_RADIUS + SAFETY_MARGIN
    ladder = []
    for shrink in (0.0, 0.01, 0.02, 0.03):
        for wall_pad in (ROBOT_RADIUS, 0.05):
            for pad in (full, 0.10, 0.09, ROBOT_RADIUS, 0.07, 0.06, 0.05):
                ladder.append((pad, wall_pad, shrink))
    for pad, wall_pad, shrink in ladder:
        blocked = planning_grid(occupied, pad, wall_pad, shrink)
        ok = True
        for r in ROBOTS:
            s_c, g_c = to_cell(starts[r]), to_cell(GOALS[r])
            if blocked[s_c] or blocked[g_c] or not spatial_reachable(blocked, s_c, g_c)[0]:
                ok = False
                break
        if ok:
            print("[GRID CHOICE] pad=%.3f wall_pad=%.3f shrink=%.3f  (full-safety pad would be %.3f)"
                  % (pad, wall_pad, shrink, full))
            return blocked, (pad, wall_pad, shrink)
    print("[GRID CHOICE] nothing connects -- fix the occupancy map (see /tmp/task2c_occupancy.png)")
    return planning_grid(occupied), None


def pad_sweep(occupied, start_xy, goal_xy):
    """Diagnostic: which (obstacle pad, wall pad) combinations connect start->goal,
    using the real planning_grid()."""
    s, g = to_cell(start_xy), to_cell(goal_xy)
    for wall_pad in (0.0, 0.04, ROBOT_RADIUS):
        row = []
        for pad in (0.03, 0.05, 0.07, 0.09, ROBOT_RADIUS, ROBOT_RADIUS + SAFETY_MARGIN):
            ok, n = spatial_reachable(planning_grid(occupied, pad, wall_pad), s, g)
            row.append("%.3f:%s(%d)" % (pad, "Y" if ok else "n", n))
        print("[SWEEP] wall_pad=%.3f  %s" % (wall_pad, "  ".join(row)))


def to_cell(p):
    """Given. Point (x, y) in m -> planning cell (i, j)."""
    n = int(round(ARENA_SIZE / PLAN_CELL))
    return (min(max(int(p[0] / PLAN_CELL), 0), n - 1), min(max(int(p[1] / PLAN_CELL), 0), n - 1))


def to_world(c):
    """Given. Planning cell (i, j) -> its centre (x, y) in m."""
    return ((c[0] + 0.5) * PLAN_CELL, (c[1] + 0.5) * PLAN_CELL)


def nearest_free(blocked, p, max_r=0.30):
    """Given. The free cell closest to point p, or None within max_r m."""
    c = to_cell(p)
    if not blocked[c]:
        return c
    free = [(i, j) for i in range(blocked.shape[0]) for j in range(blocked.shape[1])
            if not blocked[i, j] and abs(i - c[0]) * PLAN_CELL <= max_r
            and abs(j - c[1]) * PLAN_CELL <= max_r]
    return min(free, key=lambda q: math.dist(to_world(q), p)) if free else None


def plan_all(blocked, starts):
    """
    Plan r1, r2, r3 in priority order.

    A robot can move or wait. Previously planned trajectories are reserved
    in space and time. Return {robot: [(t, x, y), ...]} or None.
    """

    if blocked.ndim != 2:
        raise ValueError("blocked must be a 2D planning grid")

    cell_size = PLAN_CELL
    dt = cell_size / PLAN_SPEED
    clearance = ROBOT_CLEARANCE
    n_x, n_y = blocked.shape

    # Eight possible movements plus waiting.
    moves = [
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1),
        (0, 0)
    ]

    def in_bounds(c):
        return (
            0 <= c[0] < n_x and
            0 <= c[1] < n_y
        )

    def world(c):
        return (
            (c[0] + 0.5) * cell_size,
            (c[1] + 0.5) * cell_size
        )

    def distance(a, b):
        return math.dist(a, b)

    def nearest_free_cell(point, max_radius=0.30):
        c0 = to_cell(point)

        if in_bounds(c0) and not blocked[c0]:
            return c0

        candidates = []

        for i in range(n_x):
            for j in range(n_y):
                c = (i, j)

                if blocked[c]:
                    continue

                p = world(c)

                if distance(p, point) <= max_radius:
                    candidates.append(c)

        if not candidates:
            return None

        return min(
            candidates,
            key=lambda c: distance(world(c), point)
        )

    # Reservation table:
    # reservations[t] contains the planned robot positions at time step t.
    reservations = {}

    # Reserve all initial robot positions at t=0.
    initial_positions = [
        tuple(map(float, starts[r]))
        for r in ROBOTS
    ]
    reservations[0] = initial_positions

    plans = {}

    def reserved_conflict(position, step, own_start=None):
        """
        Reject a candidate if it is too close to an already reserved robot.
        The caller may exclude its own initial position at step zero.
        """

        for other in reservations.get(step, []):
            if own_start is not None and step == 0:
                if distance(other, own_start) < 1e-6:
                    continue

            if distance(position, other) < clearance:
                return True

        return False

    for robot in ROBOTS:

        start = tuple(map(float, starts[robot]))
        goal = tuple(map(float, GOALS[robot]))

        start_cell = nearest_free_cell(start)
        goal_cell = nearest_free_cell(goal)
        if start_cell is not None and goal_cell is not None:
            ok, n = spatial_reachable(blocked, start_cell, goal_cell)
            print(f"[DIAGNOSTIC] {robot}: {start_cell}->{goal_cell} spatially reachable={ok} ({n} cells)")

        if start_cell is None or goal_cell is None:
            print(
                f"[plan_all] No free start/goal cell for {robot}: "
                f"start={start}, goal={goal}"
            )
            return None

        if blocked[start_cell] or blocked[goal_cell]:
            print(f"[plan_all] Blocked start or goal for {robot}")
            return None

        # State is (cell_x, cell_y, time_step).
        # Each search edge advances by one or two ticks depending on movement.
        start_state = (
            start_cell[0],
            start_cell[1],
            0
        )

        def heuristic(c):
            return distance(world(c), world(goal_cell)) / cell_size

        import heapq

        heap = [
            (heuristic(start_cell), 0, start_state)
        ]

        parent = {}
        cost = {start_state: 0}
        closed = set()

        final_state = None

        max_steps = 500

        while heap:
            _, _, state = heapq.heappop(heap)

            if state in closed:
                continue

            closed.add(state)

            x, y, t = state
            current = (x, y)
            current_world = world(current)

            if current == goal_cell:
                final_state = state
                break

            if t >= max_steps:
                continue

            for dx, dy in moves:
                nxt = (x + dx, y + dy)

                if not in_bounds(nxt) or blocked[nxt]:
                    continue

                # Do not cut diagonally between blocked cells.
                if dx != 0 and dy != 0:
                    if (
                        blocked[x + dx, y] or
                        blocked[x, y + dy]
                    ):
                        continue

                nxt_world = world(nxt)
                move_distance = distance(current_world, nxt_world)

                # Conservative discrete timing: diagonal motion takes
                # two ticks, cardinal motion one, waiting one.
                duration = max(
                    1,
                    int(math.ceil(move_distance / cell_size - 1e-9))
                )

                next_t = t + duration

                if next_t > max_steps:
                    continue

                # Check every intermediate tick, not just the endpoint.
                conflict = False

                for check_t in range(t + 1, next_t + 1):
                    alpha = (check_t - t) / duration

                    check_position = (
                        current_world[0] +
                        alpha * (nxt_world[0] - current_world[0]),
                        current_world[1] +
                        alpha * (nxt_world[1] - current_world[1])
                    )

                    if reserved_conflict(check_position, check_t):
                        conflict = True
                        break

                if conflict:
                    continue

                # Reject head-on swaps with a previously planned robot.
                previous_positions = reservations.get(t, [])
                next_positions = reservations.get(next_t, [])

                for previous in previous_positions:
                    for following in next_positions:
                        if (
                            distance(current_world, following) < clearance
                            and distance(nxt_world, previous) < clearance
                        ):
                            conflict = True
                            break
                    if conflict:
                        break

                if conflict:
                    continue

                next_state = (
                    nxt[0],
                    nxt[1],
                    next_t
                )

                new_cost = cost[state] + duration

                if new_cost < cost.get(next_state, float("inf")):
                    cost[next_state] = new_cost
                    parent[next_state] = state

                    priority = new_cost + heuristic(nxt)

                    heapq.heappush(
                        heap,
                        (priority, next_t, next_state)
                    )
        print(
            f"[SEARCH DEBUG] {robot}: explored_states={len(closed)}, "
            f"spatial_cells={len({(s[0], s[1]) for s in closed})}, "
            f"goal_cell={goal_cell}"
        )
        if final_state is None:
            print(
                f"[plan_all] No conflict-free route found for {robot}"
            )
            return None

        # Reconstruct the time-expanded route.
        states = []
        state = final_state

        while state in parent:
            states.append(state)
            state = parent[state]

        states.append(start_state)
        states.reverse()

        # Build a trajectory with a common t=0 reference.
        trajectory = [(0.0, start[0], start[1])]

        last_position = start
        last_step = 0

        for sx, sy, step in states[1:]:
            point = world((sx, sy))
            t_seconds = step * dt

            if distance(point, last_position) > 1e-6:
                trajectory.append(
                    (t_seconds, point[0], point[1])
                )
                last_position = point
                last_step = step
            elif step > last_step:
                # Explicit repeated position means the robot waits.
                trajectory.append(
                    (t_seconds, last_position[0], last_position[1])
                )
                last_step = step

        # Connect the final grid cell to the exact assigned goal.
        final_time = states[-1][2] * dt

        if distance(last_position, goal) > 1e-6:
            final_time += distance(last_position, goal) / PLAN_SPEED
            trajectory.append(
                (final_time, goal[0], goal[1])
            )

        # Reserve the trajectory at every discrete time step.
        # Interpolate positions between trajectory waypoints.
        def position_at_time(traj, t_seconds):
            if t_seconds <= traj[0][0]:
                return traj[0][1], traj[0][2]

            for a, b in zip(traj, traj[1:]):
                if t_seconds <= b[0]:
                    t0, x0, y0 = a
                    t1, x1, y1 = b

                    if t1 <= t0:
                        return x1, y1

                    u = (t_seconds - t0) / (t1 - t0)

                    return (
                        x0 + u * (x1 - x0),
                        y0 + u * (y1 - y0)
                    )

            return traj[-1][1], traj[-1][2]

        end_step = int(math.ceil(final_time / dt))

        for step in range(end_step + 1):
            t_seconds = step * dt
            position = position_at_time(trajectory, t_seconds)

            reservations.setdefault(step, []).append(position)

        # Keep the final robot parked on its goal for all later robots.
        # This prevents another robot from planning through the occupied goal.
        goal_reservation_start = end_step + 1

        for step in range(goal_reservation_start, max_steps + 1):
            reservations.setdefault(step, []).append(goal)

        plans[robot] = trajectory

        print(
            f"[plan_all] {robot}: {len(trajectory)} waypoints, "
            f"arrival approximately {final_time:.2f}s"
        )

    return plans
    ##################################################


######################### NODE ################################

class PathPlanner(Node):
    """Given, except to_path_msg(). Waits for every /rN/odom, plans once, and
    publishes each path on /rN/plan (latched) with one shared start time."""

    def __init__(self):
        super().__init__("task_2c_path_planner")
        self.pose, self.pubs = {}, {}
        for r in ROBOTS:
            self.create_subscription(Odometry, f"/{r}/odom", self._odom_cb(r), 10)
            self.pubs[r] = self.create_publisher(Path, f"/{r}/plan", LATCHED)
        self.planned = False
        self.create_timer(0.2, self.tick)
        self.get_logger().info("task 2C planner: goals %s" % GOALS)

    def _odom_cb(self, robot):
        def cb(msg):
            p = msg.pose.pose.position
            self.pose[robot] = (p.x, p.y)
        return cb

    def to_path_msg(self, plan, start):
        """Convert [(t, x, y), ...] to a timed nav_msgs/Path."""

        path = Path()
        path.header.frame_id = "odom"
        path.header.stamp = start.to_msg()

        for t, x, y in plan:
            pose = PoseStamped()
            pose.header.frame_id = "odom"
            pose.header.stamp = (
                start + Duration(seconds=float(t))
            ).to_msg()

            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.position.z = 0.0

            pose.pose.orientation.x = 0.0
            pose.pose.orientation.y = 0.0
            pose.pose.orientation.z = 0.0
            pose.pose.orientation.w = 1.0

            path.poses.append(pose)

        return path
        ##################################################

    def tick(self):
        if self.planned or len(self.pose) < len(ROBOTS):
            return                              # wait for every robot's odom
        self.planned = True

        frame = read_frame()
        occupied = remove_drivable(frame, frame_to_occupancy(frame),
                                   robots=list(self.pose.values()), goals=list(GOALS.values()))
                # Save the raw occupancy map before obstacle inflation.
        cv2.imwrite(
            "/tmp/task2c_occupancy.png",
            occupied.astype(np.uint8) * 255
        )
        print("[DIAGNOSTIC] Raw occupancy saved to /tmp/task2c_occupancy.png")
        blocked, _ = choose_grid(occupied, self.pose)
                # Diagnostic: save the actual planning grid.
        # White = free; black = blocked.
        grid_image = (blocked.T.astype(np.uint8) * 255)
                # Diagnostic: save planning grid with starts and goals marked.
        grid_image = (blocked.T.astype(np.uint8) * 255)
        grid_image = cv2.cvtColor(grid_image, cv2.COLOR_GRAY2BGR)

        for robot in ROBOTS:
            sx, sy = to_cell(self.pose[robot])
            gx, gy = to_cell(GOALS[robot])

            # Start: green circle; goal: red circle.
            cv2.circle(grid_image, (sx, sy), 2, (0, 255, 0), -1)
            cv2.circle(grid_image, (gx, gy), 2, (0, 0, 255), -1)

            print(
                f"[GRID] {robot}: start_cell={(sx, sy)}, "
                f"start_blocked={bool(blocked[sx, sy])}, "
                f"goal_cell={(gx, gy)}, "
                f"goal_blocked={bool(blocked[gx, gy])}"
            )

        grid_image = cv2.resize(
            grid_image, (610, 610), interpolation=cv2.INTER_NEAREST
        )
        cv2.imwrite("/tmp/task2c_blocked_marked.png", grid_image)
        print("[DIAGNOSTIC] Saved /tmp/task2c_blocked_marked.png")

        plans = plan_all(blocked, self.pose)
        if plans is None:
            self.get_logger().error("no conflict-free joint plan. Starts and goals, as the planner saw them:")
            for r in ROBOTS:
                self.get_logger().error("  %s start %s %s -> goal %s %s" % (
                    r, self.pose[r], "BLOCKED" if blocked[to_cell(self.pose[r])] else "free",
                    GOALS[r], "BLOCKED" if blocked[to_cell(GOALS[r])] else "free"))
            return

        start = self.get_clock().now() + Duration(seconds=START_DELAY)   # shared by all three
        for r in ROBOTS:
            self.pubs[r].publish(self.to_path_msg(plans[r], start))
            length = sum(math.dist(a[1:], b[1:]) for a, b in zip(plans[r], plans[r][1:]))
            self.get_logger().info("%s: published /%s/plan, %d poses, %.2f m, arrives at t=%.1f s"
                                   % (r, r, len(plans[r]), length, plans[r][-1][0]))


def main():
    rclpy.init()
    node = PathPlanner()
    try:
        rclpy.spin(node)                        # keeps the latched paths available
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
