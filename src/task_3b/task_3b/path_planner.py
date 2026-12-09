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
# Filename:         path_planner.py
# Functions:        read_frame, crop_arena, pixel_to_world, find_payload,
#                   _detect_station_footprints, frame_to_occupancy, clear_circle,
#                   mark_square, remove_drivable, clear_destination_floor_markings,
#                   remove_isolated_noise, planning_grid, _carry_kernel,
#                   clear_carried_footprint, carry_grid, to_cell, to_world,
#                   nearest_free, _line_is_clear, _astar, plan_route, plan_all,
#                   plan_carry, to_path_msg, seconds_to_time_msg, builtin_zero_time, main
# Global variables: ARENA_SIZE, ROBOT_RADIUS, CHASSIS_RADIUS, SAFETY_MARGIN,
#                   ROBOT_CLEARANCE, ROBOTS, STARTS, DESTINATION, DOCKING_SLOTS,
#                   STANDOFF_DISTANCE, STANDOFF_SLOTS, DOCK_YAWS, PAYLOAD_NAME,
#                   PAYLOAD_HALF_X, PAYLOAD_HALF_Y, CAMERA_URL, ARENA_LEFT, ARENA_TOP,
#                   ARENA_PIXELS, GRID_CELLS, CELL_SIZE, PLAN_CELL, VIOLET_HSV_LOW,
#                   VIOLET_HSV_HIGH, PERSPECTIVE_PULLBACK, APPROACH_SPEED, CARRY_SPEED,
#                   START_DELAY, LATCHED, STATION_HSV_BANDS

import math
import heapq
import itertools
import time

import cv2
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from builtin_interfaces.msg import Time


# -----------------------------------------------------------------------------
# Task 3B Geometry & Arena Parameters (/odom frame: origin top-left, x right, y down)
# -----------------------------------------------------------------------------
ARENA_SIZE = 2.4384
CHASSIS_RADIUS = 0.06412
ROBOT_RADIUS = 0.070
SAFETY_MARGIN = 0.015
ROBOT_CLEARANCE = 0.22   # Planned centre-to-centre gap between robots (contact is at 128.2 mm,
                         # so this leaves ~9 cm of slack for tracking error)
CLEARANCE_FALLBACK = (0.22, 0.20, 0.18, 0.16)   # tried in order if the first is infeasible
TIME_SLACK_STEPS = 12    # +/-0.6 s of schedule slip tolerated when reserving space-time (dt = 0.05 s)

ROBOTS = ("r1", "r2", "r3")

# Known start positions and yaws (all facing up, yaw = -pi/2)
STARTS = {
    "r1": (0.8969, 2.2616),
    "r2": (1.2192, 2.2616),
    "r3": (1.5415, 2.2616),
}
START_YAW = -math.pi / 2.0

DESTINATION = (1.2192, 1.2192)

# Docking slots relative to crate centre: (dx, dy)
DOCKING_SLOTS = {
    "r1": (0.0, -0.1827),    # above payload, facing down
    "r2": (-0.1796, 0.0),    # left of payload, facing right
    "r3": (0.0, 0.1827),     # below payload, facing up
}

# Safe standoff distance between payload and robots during approach
STANDOFF_DISTANCE = 0.06

# Standoff waiting positions relative to crate centre: (dx, dy)
STANDOFF_SLOTS = {
    "r1": (0.0, -0.1827 - STANDOFF_DISTANCE),   # above payload with standoff gap
    "r2": (-0.1796 - STANDOFF_DISTANCE, 0.0),   # left of payload with standoff gap
    "r3": (0.0, 0.1827 + STANDOFF_DISTANCE),    # below payload with standoff gap
}

# Required docking headings (in /odom radians)
DOCK_YAWS = {
    "r1": math.pi / 2.0,     # facing down (+y)
    "r2": 0.0,               # facing right (+x)
    "r3": -math.pi / 2.0,    # facing up (-y)
}

PAYLOAD_NAME = "payload_gamma"
PAYLOAD_HALF_X = 0.1066
PAYLOAD_HALF_Y = 0.1097

CAMERA_URL = "http://127.0.0.1:8080/stream"
ARENA_LEFT, ARENA_TOP, ARENA_PIXELS = 304, 24, 671
GRID_CELLS = 244
CELL_SIZE = ARENA_SIZE / GRID_CELLS
PLAN_CELL = 0.01

# HSV colour band for payload_gamma (violet/lapis top)
VIOLET_HSV_LOW = np.array([120, 110, 100], dtype=np.uint8)
VIOLET_HSV_HIGH = np.array([160, 255, 255], dtype=np.uint8)

# Perspective pullback factor for elevated crate top
PERSPECTIVE_PULLBACK = 0.98

APPROACH_SPEED = 0.23 # planned speed < follower cap (0.30) so a lagging robot can catch up
CARRY_SPEED = 0.20
START_DELAY = 0.3

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)

# Broad hue bands for all coloured stations/payloads
STATION_HSV_BANDS = (
    (np.array([5, 130, 130], np.uint8), np.array([22, 255, 255], np.uint8)),    # orange
    (np.array([78, 130, 120], np.uint8), np.array([101, 255, 255], np.uint8)),  # teal
    (np.array([125, 130, 120], np.uint8), np.array([155, 255, 255], np.uint8)), # violet/purple
    (np.array([165, 130, 130], np.uint8), np.array([179, 255, 255], np.uint8)), # pink
)


# -----------------------------------------------------------------------------
# Camera and Image Processing
# -----------------------------------------------------------------------------
def read_frame(url=CAMERA_URL):
    cap = cv2.VideoCapture(url)
    frame = None
    for _ in range(5):
        ok, cur = cap.read()
        if ok and cur is not None:
            frame = cur
    cap.release()
    return frame


def crop_arena(frame):
    return frame[ARENA_TOP:ARENA_TOP + ARENA_PIXELS,
                 ARENA_LEFT:ARENA_LEFT + ARENA_PIXELS]


def pixel_to_world(u, v, pullback=PERSPECTIVE_PULLBACK):
    """Convert full-image pixels to floor-plane /odom metres."""
    nadir_u = ARENA_LEFT + ARENA_PIXELS / 2.0
    nadir_v = ARENA_TOP + ARENA_PIXELS / 2.0
    floor_u = nadir_u + (float(u) - nadir_u) * pullback
    floor_v = nadir_v + (float(v) - nadir_v) * pullback
    x = (floor_u - ARENA_LEFT) * ARENA_SIZE / ARENA_PIXELS
    y = (floor_v - ARENA_TOP) * ARENA_SIZE / ARENA_PIXELS
    return float(x), float(y)


def find_payload(frame):
    """Detect payload_gamma's violet/lapis top and return its /odom (x, y)."""
    crop = crop_arena(frame)
    hsv = cv2.cvtColor(cv2.medianBlur(crop, 5), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, VIOLET_HSV_LOW, VIOLET_HSV_HIGH)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        aspect = w / float(max(h, 1))
        if not (250.0 <= area <= 3000.0):
            continue
        if not (18 <= w <= 75 and 18 <= h <= 75):
            continue
        if not (0.60 <= aspect <= 1.60):
            continue
        moments = cv2.moments(contour)
        if moments["m00"] <= 1e-6:
            continue
        cx = moments["m10"] / moments["m00"] + ARENA_LEFT
        cy = moments["m01"] / moments["m00"] + ARENA_TOP
        point = pixel_to_world(cx, cy)
        # payload_gamma starts on its pad, never inside the central destination hexagon
        if math.dist(point, DESTINATION) < 0.30:
            continue
        fill = area / float(max(w * h, 1))
        score = area * (0.5 + fill)
        candidates.append((score, point, area, (x, y, w, h)))

    if not candidates:
        cv2.imwrite("/tmp/task3b_violet_mask.png", mask)
        return None

    _, point, area, bbox = max(candidates, key=lambda item: item[0])
    return point


def _detect_station_footprints(frame):
    """Detect payload crate tops to preserve non-target crates as obstacles."""
    crop = crop_arena(frame)
    hsv = cv2.cvtColor(cv2.medianBlur(crop, 5), cv2.COLOR_BGR2HSV)
    found = []

    for low, high in STATION_HSV_BANDS:
        mask = cv2.inRange(hsv, low, high)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)
            aspect = w / float(max(h, 1))

            if not (400.0 <= area <= 2500.0):
                continue
            if not (22 <= w <= 65 and 22 <= h <= 65):
                continue
            if not (0.65 <= aspect <= 1.45):
                continue

            moments = cv2.moments(contour)
            if moments["m00"] <= 1e-6:
                continue
            u = moments["m10"] / moments["m00"] + ARENA_LEFT
            v = moments["m01"] / moments["m00"] + ARENA_TOP
            centre = pixel_to_world(u, v)

            if math.dist(centre, DESTINATION) < 0.24:
                continue
            found.append((centre, PAYLOAD_HALF_X, PAYLOAD_HALF_Y))

    unique = []
    for centre, hx, hy in found:
        match = next(
            (i for i, item in enumerate(unique) if math.dist(centre, item[0]) < 0.12),
            None,
        )
        if match is None:
            unique.append((centre, hx, hy))
        else:
            old = unique[match]
            unique[match] = (old[0], max(old[1], hx), max(old[2], hy))
    return unique


def frame_to_occupancy(frame):
    """Return grid[y, x], True means obstacle. Sand is initially free."""
    hsv = cv2.cvtColor(cv2.medianBlur(crop_arena(frame), 5), cv2.COLOR_BGR2HSV)
    sand_low = np.array([10, 40, 170], dtype=np.uint8)
    sand_high = np.array([30, 120, 255], dtype=np.uint8)
    obstacles = cv2.bitwise_not(cv2.inRange(hsv, sand_low, sand_high))
    obstacles = cv2.morphologyEx(obstacles, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(obstacles, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(obstacles, contours, -1, 255, cv2.FILLED)
    small = cv2.resize(obstacles, (GRID_CELLS, GRID_CELLS), interpolation=cv2.INTER_AREA)
    return small > 0


def clear_circle(occupied, xy, radius):
    rows, cols = np.indices(occupied.shape)
    x = (cols + 0.5) * CELL_SIZE
    y = (rows + 0.5) * CELL_SIZE
    occupied[(x - xy[0]) ** 2 + (y - xy[1]) ** 2 <= radius ** 2] = False


def mark_square(occupied, xy, half_x=PAYLOAD_HALF_X, half_y=PAYLOAD_HALF_Y):
    """Mark a rectangular payload footprint in grid[y, x]."""
    x0 = max(0, int(math.floor((xy[0] - half_x) / CELL_SIZE)))
    x1 = min(GRID_CELLS, int(math.ceil((xy[0] + half_x) / CELL_SIZE)) + 1)
    y0 = max(0, int(math.floor((xy[1] - half_y) / CELL_SIZE)))
    y1 = min(GRID_CELLS, int(math.ceil((xy[1] + half_y) / CELL_SIZE)) + 1)
    occupied[y0:y1, x0:x1] = True


def remove_drivable(frame, occupied, robots, station_footprints, target_payload=None):
    """Clear painted floor markings while preserving obstacles and crates."""
    hsv = cv2.cvtColor(cv2.medianBlur(crop_arena(frame), 5), cv2.COLOR_BGR2HSV)
    coloured_paint = ((hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 65))
    paint_coverage = cv2.resize(
        coloured_paint.astype(np.float32),
        (GRID_CELLS, GRID_CELLS),
        interpolation=cv2.INTER_AREA
    )
    occupied[paint_coverage >= 0.35] = False

    # Clear robot start positions
    for start_pos in STARTS.values():
        clear_circle(occupied, start_pos, 0.14)
    for robot_xy in robots:
        clear_circle(occupied, robot_xy, ROBOT_RADIUS + 0.02)

    # Restore all payloads as obstacles
    for centre, half_x, half_y in station_footprints:
        mark_square(occupied, centre, half_x, half_y)

    # Clear station pad floor markings around target payload, but keep crate marked as obstacle
    if target_payload is not None:
        clear_circle(occupied, target_payload, 0.35)
        mark_square(occupied, target_payload, PAYLOAD_HALF_X, PAYLOAD_HALF_Y)

    return occupied


def clear_destination_floor_markings(occupied, radius=0.38):
    """Remove decorative floor markings inside the central hexagon."""
    cleaned = occupied.copy()
    clear_circle(cleaned, DESTINATION, radius)
    return cleaned


def remove_isolated_noise(occupied, min_area=15):
    """Remove sensor noise speckles."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        occupied.astype(np.uint8), connectivity=8
    )
    cleaned = occupied.copy()
    for label_id in range(1, count):
        if stats[label_id, cv2.CC_STAT_AREA] < min_area:
            cleaned[labels == label_id] = False
    return cleaned


# -----------------------------------------------------------------------------
# Carry Kernel and Carry Grid (Union of Crate + 3 Docked Robots)
# -----------------------------------------------------------------------------
def _carry_kernel(margin=0.008):
    """
    Generate the physical footprint of payload_gamma and all 3 docked robots.
    margin: extra clearance added to the physical bodies.
    """
    r_eff = CHASSIS_RADIUS + margin
    hx = PAYLOAD_HALF_X + margin
    hy = PAYLOAD_HALF_Y + margin

    dx_min = math.floor((-0.1796 - r_eff) / CELL_SIZE)
    dx_max = math.ceil(hx / CELL_SIZE)
    dy_min = math.floor((-0.1827 - r_eff) / CELL_SIZE)
    dy_max = math.ceil((0.1827 + r_eff) / CELL_SIZE)

    dx_values = np.arange(dx_min, dx_max + 1)
    dy_values = np.arange(dy_min, dy_max + 1)

    dx, dy_grid = np.meshgrid(dx_values * CELL_SIZE, dy_values * CELL_SIZE)
    cell_margin = CELL_SIZE * math.sqrt(2) / 2.0

    crate = (np.abs(dx) <= hx + cell_margin) & (np.abs(dy_grid) <= hy + cell_margin)
    r1_circle = (dx ** 2 + (dy_grid - (-0.1827)) ** 2 <= (r_eff + cell_margin) ** 2)
    r2_circle = ((dx - (-0.1796)) ** 2 + dy_grid ** 2 <= (r_eff + cell_margin) ** 2)
    r3_circle = (dx ** 2 + (dy_grid - 0.1827) ** 2 <= (r_eff + cell_margin) ** 2)

    kernel = (crate | r1_circle | r2_circle | r3_circle).astype(np.uint8)
    anchor = (-dx_min, -dy_min)
    return kernel, anchor


def clear_carried_footprint(occupied, payload_xy, margin=0.010):
    """Clear payload and docked robots footprint from obstacle map."""
    clear_circle(occupied, payload_xy, 0.28)


def carry_grid(occupied, source_payload, destination, margin=0.008):
    """Inflate obstacles by the combined 3-robot-and-crate footprint."""
    base = occupied.copy()
    clear_carried_footprint(base, source_payload, margin)
    clear_carried_footprint(base, destination, margin)

    # Retain outer boundary walls
    base[0, :] = True
    base[-1, :] = True
    base[:, 0] = True
    base[:, -1] = True

    kernel, anchor = _carry_kernel(margin=margin)
    carried = cv2.dilate(base.astype(np.uint8), kernel, anchor=anchor) > 0
    return carried


# -----------------------------------------------------------------------------
# Spatial Representation & Route Planning
# -----------------------------------------------------------------------------
def planning_grid(occupied, pad=ROBOT_RADIUS + SAFETY_MARGIN):
    """Convert grid[y, x] to blocked[x, y] in PLAN_CELL resolution."""
    k = int(math.ceil(pad / CELL_SIZE))
    if k > 0:
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*k + 1, 2*k + 1))
        inflated = cv2.dilate(occupied.astype(np.uint8), disc) > 0
    else:
        inflated = occupied.copy()
    n = int(round(ARENA_SIZE / PLAN_CELL))
    res = cv2.resize(inflated.astype(np.uint8), (n, n), interpolation=cv2.INTER_NEAREST)
    return (res > 0).T


def to_cell(p):
    return (int(round(float(p[0]) / PLAN_CELL)),
            int(round(float(p[1]) / PLAN_CELL)))


def to_world(c):
    return (float(c[0]) * PLAN_CELL, float(c[1]) * PLAN_CELL)


def nearest_free(blocked, p, max_r=0.35):
    c0 = to_cell(p)
    nx, ny = blocked.shape
    if 0 <= c0[0] < nx and 0 <= c0[1] < ny and not blocked[c0]:
        return c0
    max_k = int(math.ceil(max_r / PLAN_CELL))
    for k in range(1, max_k + 1):
        for dx in range(-k, k + 1):
            for dy in (-k, k):
                c = (c0[0] + dx, c0[1] + dy)
                if 0 <= c[0] < nx and 0 <= c[1] < ny and not blocked[c]:
                    return c
        for dy in range(-k + 1, k):
            for dx in (-k, k):
                c = (c0[0] + dx, c0[1] + dy)
                if 0 <= c[0] < nx and 0 <= c[1] < ny and not blocked[c]:
                    return c
    return None


def _line_is_clear(blocked, a, b):
    nx, ny = blocked.shape
    steps = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
    if steps == 0:
        return 0 <= a[0] < nx and 0 <= a[1] < ny and not blocked[a]
    for step in range(steps + 1):
        x = int(round(a[0] + (b[0] - a[0]) * (step / steps)))
        y = int(round(a[1] + (b[1] - a[1]) * (step / steps)))
        if not (0 <= x < nx and 0 <= y < ny) or blocked[x, y]:
            return False
    return True


def _astar(blocked, start_cell, goal_cell):
    nx, ny = blocked.shape
    if blocked[start_cell] or blocked[goal_cell]:
        return None

    def heuristic(c):
        return math.hypot(c[0] - goal_cell[0], c[1] - goal_cell[1])

    open_set = [(heuristic(start_cell), 0.0, start_cell)]
    came_from = {}
    g_score = {start_cell: 0.0}
    closed = set()
    moves = [(-1, 0), (1, 0), (0, -1), (0, 1),
             (-1, -1), (-1, 1), (1, -1), (1, 1)]

    while open_set:
        _, current_g, current = heapq.heappop(open_set)
        if current in closed:
            continue
        closed.add(current)
        if current == goal_cell:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path

        for dx, dy in moves:
            nxt = (current[0] + dx, current[1] + dy)
            if not (0 <= nxt[0] < nx and 0 <= nxt[1] < ny) or blocked[nxt]:
                continue
            if dx != 0 and dy != 0:
                if blocked[current[0] + dx, current[1]] or blocked[current[0], current[1] + dy]:
                    continue
            step_cost = 1.41421356 if dx != 0 and dy != 0 else 1.0
            tentative_g = current_g + step_cost
            if tentative_g < g_score.get(nxt, float('inf')):
                came_from[nxt] = current
                g_score[nxt] = tentative_g
                heapq.heappush(open_set, (tentative_g + heuristic(nxt), tentative_g, nxt))
    return None


def plan_route(blocked, start, goal, speed):
    """Plan a single leg with A* and string-pulling line-of-sight smoothing."""
    sc = nearest_free(blocked, start)
    gc = nearest_free(blocked, goal)
    if sc is None or gc is None:
        return None
    cells = _astar(blocked, sc, gc)
    if cells is None:
        return None

    pts = [to_world(c) for c in cells]
    pts[0] = (float(start[0]), float(start[1]))
    pts[-1] = (float(goal[0]), float(goal[1]))

    # String-pulling
    smoothed = [pts[0]]
    curr_idx = 0
    while curr_idx < len(pts) - 1:
        furthest = curr_idx + 1
        for next_idx in range(len(pts) - 1, curr_idx, -1):
            if _line_is_clear(blocked, to_cell(pts[curr_idx]), to_cell(pts[next_idx])):
                furthest = next_idx
                break
        smoothed.append(pts[furthest])
        curr_idx = furthest

    route, elapsed = [(0.0, smoothed[0][0], smoothed[0][1])], 0.0
    for a, b in zip(smoothed, smoothed[1:]):
        dist = math.hypot(b[0] - a[0], b[1] - a[1])
        elapsed += dist / speed
        route.append((elapsed, b[0], b[1]))
    return route


# -----------------------------------------------------------------------------
# Multi-Robot Time-Space Prioritised Planning (plan_all)
# -----------------------------------------------------------------------------
def _sample_route(route, dt):
    """Resample a timed route [(t, x, y)] on a fixed dt grid -> ndarray (N, 2)."""
    t_total = route[-1][0]
    steps = int(math.ceil(t_total / dt))
    ts = np.arange(steps + 1) * dt
    rt = np.array([p[0] for p in route])
    rx = np.array([p[1] for p in route])
    ry = np.array([p[2] for p in route])
    return np.column_stack((np.interp(ts, rt, rx), np.interp(ts, rt, ry)))


def _conflicts(traj, reserved, clearance, slack):
    """True if `traj` (N,2) ever comes within `clearance` of any reserved trajectory,
    allowing the other robot to be anywhere within +/-slack steps of its scheduled time."""
    n = len(traj)
    horizon = max([n] + [r["active"] for r in reserved]) + 2 * slack + 20
    cand = np.empty((horizon, 2))
    cand[:n] = traj
    cand[n:] = traj[-1]
    idx0 = np.arange(horizon)
    for r in reserved:
        arr = r["xy"]
        for dk in range(-slack, slack + 1):
            idx = np.clip(idx0 + dk, 0, len(arr) - 1)
            d = np.hypot(cand[:, 0] - arr[idx, 0], cand[:, 1] - arr[idx, 1])
            if np.any(d < clearance):
                return True
    return False


def plan_all(grids, starts, goals):
    """
    Plan r1, r2, r3 approaches together in space and time (prioritised planning).
    A robot is only allowed onto a path if it stays >= ROBOT_CLEARANCE away from every
    previously planned robot at the same time AND at +/-TIME_SLACK_STEPS around it, so
    small schedule slips in execution can never turn into a collision.
    Returns {robot: [(t, x, y), ...]} or None.
    """
    dt = 0.05
    HOR = 6000          # 300 s of reserved horizon
    max_delay = 600     # up to 30 s of waiting at the start

    routes = {}
    for robot in ROBOTS:
        route = plan_route(grids[robot], starts[robot], goals[robot], APPROACH_SPEED)
        if route is None:
            return None
        routes[robot] = _sample_route(route, dt)

    for clearance in CLEARANCE_FALLBACK:
        best, best_span = None, None
        for order in itertools.permutations(ROBOTS):
            reserved, plans, success = [], {}, True
            for robot in order:
                sampled = routes[robot]
                start = np.array(starts[robot], dtype=float)
                found = None
                for delay in range(0, max_delay + 1, 2):
                    traj = np.vstack((np.tile(start, (delay, 1)), sampled)) if delay else sampled
                    if not _conflicts(traj, reserved, clearance, TIME_SLACK_STEPS):
                        found = traj
                        break
                if found is None:
                    success = False
                    break
                arr = np.empty((HOR, 2))
                arr[:len(found)] = found
                arr[len(found):] = found[-1]
                reserved.append({"xy": arr, "active": len(found)})
                plans[robot] = [(i * dt, float(x), float(y)) for i, (x, y) in enumerate(found)]
            if success:
                # keep the ordering whose slowest robot finishes first (shortest approach phase)
                span = max(len(p) for p in plans.values())
                if best is None or span < best_span:
                    best, best_span = plans, span
        if best is not None:
            return best
    return None


# -----------------------------------------------------------------------------
# Carry Route Planning with Multi-Margin Fallback
# -----------------------------------------------------------------------------
def plan_carry(occupied, payload_xy):
    """Plan the payload-centre route using the composite 3-robot+crate footprint."""
    carry_source_map = clear_destination_floor_markings(occupied)

    # Try decreasing margin layers to successfully negotiate narrow gaps
    for margin in (0.012, 0.008, 0.004, 0.001):
        carried_occupied = carry_grid(carry_source_map, payload_xy, DESTINATION, margin=margin)
        blocked = planning_grid(carried_occupied, pad=0.0)
        route = plan_route(blocked, payload_xy, DESTINATION, speed=CARRY_SPEED)
        if route is not None:
            return route
    return None


# -----------------------------------------------------------------------------
# Path Message Conversion
# -----------------------------------------------------------------------------
def seconds_to_time_msg(seconds):
    whole = int(math.floor(max(0.0, seconds)))
    nanoseconds = int(round((max(0.0, seconds) - whole) * 1e9))
    if nanoseconds >= 1_000_000_000:
        whole += 1
        nanoseconds -= 1_000_000_000
    return Time(sec=whole, nanosec=nanoseconds)


def builtin_zero_time():
    return Time(sec=0, nanosec=0)


def to_path_msg(plan, start_time=None):
    """Convert timed (t, x, y) waypoints to nav_msgs/Path."""
    msg = Path()
    msg.header.frame_id = "odom"
    msg.header.stamp = (start_time.to_msg() if start_time is not None
                        else builtin_zero_time())
    for t, x, y in plan:
        pose = PoseStamped()
        pose.header.frame_id = "odom"
        if start_time is None:
            pose.header.stamp = seconds_to_time_msg(float(t))
        else:
            pose.header.stamp = (start_time + Duration(seconds=float(t))).to_msg()
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.position.z = 0.0
        pose.pose.orientation.w = 1.0
        msg.poses.append(pose)
    return msg


# -----------------------------------------------------------------------------
# ROS 2 Planner Node
# -----------------------------------------------------------------------------
class Task3BPlanner(Node):
    def __init__(self):
        super().__init__("task_3b_path_planner")
        self.r1_plan_pub = self.create_publisher(Path, "/r1/plan", LATCHED)
        self.r2_plan_pub = self.create_publisher(Path, "/r2/plan", LATCHED)
        self.r3_plan_pub = self.create_publisher(Path, "/r3/plan", LATCHED)
        self.carry_pub = self.create_publisher(Path, "/carry_plan", LATCHED)

        self.odom_received = {}
        for r in ROBOTS:
            self.create_subscription(
                Odometry, f"/{r}/odom", self._make_odom_cb(r), 10
            )

        self.timer = self.create_timer(0.2, self.tick)
        self.planned = False
        self.get_logger().info("Task 3B Planner initialized; waiting for odometry...")

    def _make_odom_cb(self, robot):
        def cb(msg):
            p = msg.pose.pose.position
            self.odom_received[robot] = (p.x, p.y)
        return cb

    def tick(self):
        if self.planned:
            return
        if len(self.odom_received) < len(ROBOTS):
            return

        self.get_logger().info("Received initial odometry for all robots; planning...")

        # 1. Capture frame and find payload_gamma
        frame = read_frame()
        if frame is None:
            self.get_logger().info("Waiting for camera stream frame...")
            return
        payload_xy = find_payload(frame)
        if payload_xy is None:
            self.get_logger().info("Detecting payload_gamma...")
            return
        self.get_logger().info(f"Found {PAYLOAD_NAME} at ({payload_xy[0]:.4f}, {payload_xy[1]:.4f})")

        # 2. Build base occupancy grid
        raw_occupied = frame_to_occupancy(frame)
        station_footprints = _detect_station_footprints(frame)
        robot_positions = [self.odom_received[r] for r in ROBOTS]
        occupied = remove_drivable(
            frame, raw_occupied, robot_positions, station_footprints, target_payload=payload_xy
        )
        occupied = remove_isolated_noise(occupied)

        # 3. Compute standoff goals for all three robots (keeping safe distance from payload)
        goals = {}
        for r in ROBOTS:
            dx, dy = STANDOFF_SLOTS[r]
            goals[r] = (payload_xy[0] + dx, payload_xy[1] + dy)

        grids = {}
        starts = {r: self.odom_received[r] for r in ROBOTS}
        for r in ROBOTS:
            r_blocked = None
            for margin in (0.050, 0.040, 0.030, 0.020, 0.015, 0.010, 0.005):   # extra clearance around the crate/obstacles first
                b = planning_grid(occupied, pad=ROBOT_RADIUS + margin)
                # Clear robot r's own goal cell neighbourhood
                c_goal = to_cell(goals[r])
                for i in range(-3, 4):
                    for j in range(-3, 4):
                        if i * i + j * j <= 10:
                            ci, cj = c_goal[0] + i, c_goal[1] + j
                            if 0 <= ci < b.shape[0] and 0 <= cj < b.shape[1]:
                                b[ci, cj] = False
                if plan_route(b, starts[r], goals[r], APPROACH_SPEED) is not None:
                    r_blocked = b
                    break
            if r_blocked is None:
                r_blocked = b
            grids[r] = r_blocked

        # 4. Multi-agent space-time planning for approaches to standoff positions
        starts = {r: self.odom_received[r] for r in ROBOTS}
        approach_plans = plan_all(grids, starts, goals)

        if approach_plans is None:
            self.get_logger().error("no conflict-free approach")
            return

        # 5. Plan carry trajectory from payload_xy to DESTINATION
        carry_plan = plan_carry(occupied, payload_xy)
        if carry_plan is None:
            self.get_logger().error("no way to carry")
            return

        # 6. Publish plans (only mark planned once both succeed)
        self.planned = True
        start_time = self.get_clock().now() + Duration(seconds=START_DELAY)

        r1_msg = to_path_msg(approach_plans["r1"], start_time)
        r2_msg = to_path_msg(approach_plans["r2"], start_time)
        r3_msg = to_path_msg(approach_plans["r3"], start_time)
        carry_msg = to_path_msg(carry_plan, start_time=None)

        self.r1_plan_pub.publish(r1_msg)
        self.get_logger().info("published /r1/plan")

        self.r2_plan_pub.publish(r2_msg)
        self.get_logger().info("published /r2/plan")

        self.r3_plan_pub.publish(r3_msg)
        self.get_logger().info("published /r3/plan")

        self.carry_pub.publish(carry_msg)
        self.get_logger().info("published /carry_plan")


def main(args=None):
    rclpy.init(args=args)
    node = Task3BPlanner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
