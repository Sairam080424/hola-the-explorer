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
*  This script is to implement Task 2B of Hola The Explorer (HE) Theme (eYRC 2026-27).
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
#  r2 must visit the three GOALS in order without touching an obstacle. This
#  node plans its path ONCE and publishes it on /r2/plan; path_follower.py
#  drives it.
#
#    camera frame --frame_to_occupancy()--> grid       (given)
#                 --remove_drivable()-----> grid       (YOURS)
#                 --planning_grid()-------> blocked    (given)
#                 --plan_route()----------> plan       (YOURS)
#                 --to_path_msg()---------> /r2/plan   (YOURS)
#
#  A plan is [(t, x, y), ...]: be at (x, y) t seconds after setting off.
#  To stop on a goal, repeat its point with a later t.
#
#  Frame (/r2/odom): origin at the arena's TOP-LEFT corner, x right, y DOWN.
#
#  Run:  ros2 launch hb_description task2b.launch.py
#        ros2 run task_2b path_planner
#        ros2 run task_2b path_follower
#
###############################################################################

import math
from os import path
from tracemalloc import start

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
ROBOTS = ("r2",)
START_CIRCLES = [(0.8969, 2.2616), (1.2192, 2.2616), (1.5415, 2.2616)]
GOALS = [(1.2192, 0.4992),           # visited in this order
         (0.3592, 1.5592),
         (2.0792, 0.6992)]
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
PLAN_SPEED = 0.24                    # m/s, the speed the path is timed at
GOAL_STOP = 2.0                      # s, stop this long on each goal
START_DELAY = 2.0                    # s, from publishing to setting off

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


######################### OCCUPANCY GRID ######################

def read_frame(url=CAMERA_URL):
    """Given. One BGR frame from the overhead camera."""
    cap = cv2.VideoCapture(url)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("no frame from %s -- is task2b.launch.py running?" % url)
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
    """Free what a robot may drive over; return the grid.

    frame_to_occupancy() marks everything that is not sand as an obstacle --
    including the painted floor, the start circles, the robot and the goal
    dots, which leaves NO path. Keep the pillars (and each pad's payload)."""
    ##############  ADD YOUR CODE HERE  ##############
    # TODO:

   

    crop = crop_arena(frame)
    hsv = cv2.cvtColor(
        cv2.medianBlur(crop, 5),
        cv2.COLOR_BGR2HSV
    )

    # Identify saturated coloured regions in the arena.
    # Verify visually that this does not clear real obstacles.
    coloured_paint = (
        (hsv[:, :, 1] >= 55) &
        (hsv[:, :, 2] >= 65)
    )
    # Resize the camera mask to match the occupancy grid.
    coloured_paint_grid = cv2.resize(
        coloured_paint.astype(np.uint8),
        (GRID_CELLS, GRID_CELLS),
        interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    occupied[coloured_paint_grid] = False
   

    # Clear the known starting circles.
    for point in START_CIRCLES:
        clear_circle(occupied, point, 0.13)

    # Clear the observed robot locations.
    for point in robots:
        clear_circle(
            occupied,
            point,
            ROBOT_RADIUS + 0.025
        )

    # Clear the goal-marker regions.
    for point in goals:
        clear_circle(
            occupied,
            point,
            ROBOT_RADIUS + 0.045
        )

    
    #   - painted floor: find it by colour in crop_arena(frame) and free it
    #     (the pillars are grey, so colour separates them)
    #   - start circles, robots, goal dots: clear_circle(), with room round
    #     each goal for the whole robot
    return occupied
    ##################################################


######################### PLANNING GRID #######################

def planning_grid(occupied):
    """Given. Grid -> blocked[i, j] = blocked[x, y] (NOTE: x first) of PLAN_CELL
    cells. Obstacles grow by ROBOT_RADIUS + SAFETY_MARGIN, so plan the robot's
    centre as a point. The arena's edge is a wall."""
    pad = ROBOT_RADIUS + SAFETY_MARGIN
    k = int(math.ceil(pad / CELL_SIZE))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    inflated = cv2.dilate(occupied.astype(np.uint8), disc) > 0

    # a planning cell is blocked if the robot's centre, standing on the cell's
    # centre, would be too close to an obstacle
    n = int(round(ARENA_SIZE / PLAN_CELL))
    centre = (np.arange(n) + 0.5) * PLAN_CELL
    fine = np.minimum((centre / CELL_SIZE).astype(int), GRID_CELLS - 1)
    blocked = inflated[np.ix_(fine, fine)].T        # [row=y, col=x] -> [i=x, j=y]
    near_wall = (centre < pad) | (centre > ARENA_SIZE - pad)
    blocked[near_wall, :] = True
    blocked[:, near_wall] = True
    return blocked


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

def _line_is_clear(blocked, a, b):
    """Check whether a straight line crosses a blocked cell."""

    distance = math.dist(a, b)

    steps = max(
        1,
        int(math.ceil(distance / (PLAN_CELL * 0.25)))
    )

    ax, ay = a
    bx, by = b

    for k in range(steps + 1):
        ratio = k / steps

        x = ax + ratio * (bx - ax)
        y = ay + ratio * (by - ay)

        cell = to_cell((x, y))

        if blocked[cell]:
            return False

    return True


def _astar(blocked, start_cell, goal_cell):
    """A* search with diagonal movement and corner-cutting prevention."""

    import heapq

    if blocked[start_cell] or blocked[goal_cell]:
        return None

    if start_cell == goal_cell:
        return [start_cell]

    neighbours = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2)),
        (-1, 1, math.sqrt(2)),
        (1, -1, math.sqrt(2)),
        (1, 1, math.sqrt(2)),
    ]

    def heuristic(cell):
        return math.hypot(
            goal_cell[0] - cell[0],
            goal_cell[1] - cell[1]
        )

    open_heap = [
        (heuristic(start_cell), 0.0, start_cell)
    ]

    came_from = {}
    g_score = {start_cell: 0.0}
    closed = set()

    while open_heap:
        _, cost, current = heapq.heappop(open_heap)

        if current in closed:
            continue

        if current == goal_cell:
            path = [current]

            while current in came_from:
                current = came_from[current]
                path.append(current)

            path.reverse()
            return path

        closed.add(current)

        for di, dj, step_cost in neighbours:
            nxt = (
                current[0] + di,
                current[1] + dj
            )

            if not (
                0 <= nxt[0] < blocked.shape[0] and
                0 <= nxt[1] < blocked.shape[1]
            ):
                continue

            if blocked[nxt] or nxt in closed:
                continue

            # Prevent diagonal movement between blocked cells.
            if di != 0 and dj != 0:
                if (
                    blocked[current[0] + di, current[1]] or
                    blocked[current[0], current[1] + dj]
                ):
                    continue

            tentative = g_score[current] + step_cost

            if tentative < g_score.get(
                nxt, float("inf")
            ):
                came_from[nxt] = current
                g_score[nxt] = tentative

                priority = tentative + heuristic(nxt)

                heapq.heappush(
                    open_heap,
                    (priority, tentative, nxt)
                )

    return None

def plan_route(blocked, start):
    """start -> GOALS[0] -> GOALS[1] -> GOALS[2] on `blocked`.
    Returns [(t, x, y), ...] starting with (0.0, *start), or None."""
    ##############  ADD YOUR CODE HERE  ##############
    # TODO:
   

    if blocked.ndim != 2:
        raise ValueError("Expected a 2D planning grid")

    current_point = (
        float(start[0]),
        float(start[1])
    )

    route = [
        (0.0, current_point[0], current_point[1])
    ]

    elapsed = 0.0

    for goal in GOALS:

        # Find nearby free cells for the start and goal.
        start_cell = nearest_free(
            blocked,
            current_point
        )

        goal_cell = nearest_free(
            blocked,
            goal,
            max_r=0.30
        )

        if start_cell is None or goal_cell is None:
            return None

        # Run A* for this section of the route.
        cells = _astar(
            blocked,
            start_cell,
            goal_cell
        )

        if cells is None:
            return None

        points = [
            to_world(cell)
            for cell in cells
        ]

        # Ensure the connection to the selected start cell is safe.
        cell_start = to_world(start_cell)

        if math.dist(current_point, cell_start) > 1e-6:
            if not _line_is_clear(
                blocked,
                current_point,
                cell_start
            ):
                return None

            points.insert(0, current_point)

        else:
            points[0] = current_point

        # Check the final approach to the exact goal.
        cell_goal = to_world(goal_cell)

        if not _line_is_clear(
            blocked,
            cell_goal,
            goal
        ):
            return None

        points[-1] = goal

        # Add timed waypoints.
        for point in points[1:]:

            distance = math.dist(
                current_point,
                point
            )

            if distance > 1e-9:
                elapsed += distance / PLAN_SPEED

                route.append(
                    (
                        elapsed,
                        float(point[0]),
                        float(point[1])
                    )
                )

                current_point = point

        # Repeat the goal position to represent a stop.
        elapsed += GOAL_STOP

        route.append(
            (
                elapsed,
                float(goal[0]),
                float(goal[1])
            )
        )

        current_point = (
            float(goal[0]),
            float(goal[1])
        )

    return route
    #   1. each leg: search the grid between two cells (A* is a good start;
    #      nearest_free() gives a free start/end cell)
    #   2. straighten the zig-zags where the straight line is clear
    #   3. t = distance so far / PLAN_SPEED; on each goal add its point again
    #      at t + GOAL_STOP; end exactly on each goal
    pass
    ##################################################


######################### NODE ################################

class PathPlanner(Node):
    """Given, except to_path_msg(). Waits for /r2/odom, plans once, and
    publishes the path on /r2/plan (latched, so a late follower still gets it)."""

    def __init__(self):
        super().__init__("task_2b_path_planner")
        self.pose, self.pubs = {}, {}
        for r in ROBOTS:
            self.create_subscription(Odometry, f"/{r}/odom", self._odom_cb(r), 10)
            self.pubs[r] = self.create_publisher(Path, f"/{r}/plan", LATCHED)
        self.planned = False
        self.create_timer(0.2, self.tick)
        self.get_logger().info("task 2B planner: %s visits %s" % (ROBOTS[0], GOALS))

    def _odom_cb(self, robot):
        def cb(msg):
            p = msg.pose.pose.position
            self.pose[robot] = (p.x, p.y)
        return cb

    def to_path_msg(self, plan, start):
        """[(t, x, y), ...] and start (rclpy Time) -> nav_msgs/Path."""
        ##############  ADD YOUR CODE HERE  ##############
        # TODO: 
      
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

            # Identity quaternion.
            pose.pose.orientation.x = 0.0
            pose.pose.orientation.y = 0.0
            pose.pose.orientation.z = 0.0
            pose.pose.orientation.w = 1.0

            path.poses.append(pose)

        return path
        # frame_id "odom" on the path and each PoseStamped; path stamp =
        # start, each pose's stamp = start + Duration(seconds=t) (.to_msg()).
        pass
        ##################################################

    def tick(self):
        if self.planned or len(self.pose) < len(ROBOTS):
            return                              # wait for the robot's odom
        self.planned = True
        robot = ROBOTS[0]

        frame = read_frame()
        occupied = remove_drivable(frame, frame_to_occupancy(frame),
                                   robots=list(self.pose.values()), goals=GOALS)
        blocked = planning_grid(occupied)
        self.get_logger().info("occupancy grid: %.1f%% obstacle; planning grid %d x %d"
                               % (100.0 * occupied.mean(), *blocked.shape))

        route = plan_route(blocked, self.pose[robot])
        if route is None:
            self.get_logger().error("no route. Start and goals, as the planner saw them:")
            for name, p in [("start", self.pose[robot])] + [("goal %d" % (k + 1), g) for k, g in enumerate(GOALS)]:
                self.get_logger().error("  %s %s %s" % (name, p, "BLOCKED" if blocked[to_cell(p)] else "free"))
            return

        start = self.get_clock().now() + Duration(seconds=START_DELAY)
        self.pubs[robot].publish(self.to_path_msg(route, start))
        length = sum(math.dist(a[1:], b[1:]) for a, b in zip(route, route[1:]))
        self.get_logger().info("%s: published /%s/plan, %d poses, %.2f m, finishes at t=%.1f s"
                               % (robot, robot, len(route), length, route[-1][0]))


def main():
    rclpy.init()
    node = PathPlanner()
    try:
        rclpy.spin(node)                        # keeps the latched path available
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
