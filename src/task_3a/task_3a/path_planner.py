#!/usr/bin/env python3
"""Task 3A planner for Hola The Explorer.

Adapts the user's Task 2B occupancy-grid/A* planner for the three Task 3A
segments: approach, carry (crate-centre path), and return.

Important calibration constants (especially TEAL_HSV_LOW/HIGH and
PERSPECTIVE_PULLBACK) should be checked against the live simulator camera.
"""

import math
import heapq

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
# Task 3A geometry, all in /odom (arena top-left origin, x right, y down).
# -----------------------------------------------------------------------------
ARENA_SIZE = 2.4384
ROBOT_RADIUS = 0.084
SAFETY_MARGIN = 0.030

START = (1.2192, 2.2616)
START_YAW = -math.pi / 2.0
DESTINATION = (1.2192, 1.2192)
SLOT = (-0.1798, 0.0)  # robot centre relative to crate centre; red arrow faces +x
DOCK_YAW = 0.0
PAYLOAD_NAME = "payload_beta"

CAMERA_URL = "http://127.0.0.1:8080/stream"
ARENA_LEFT, ARENA_TOP, ARENA_PIXELS = 304, 24, 671
GRID_CELLS = 244
CELL_SIZE = ARENA_SIZE / GRID_CELLS
PLAN_CELL = 0.01

# Initial teal-top HSV limits based on the uploaded simulator screenshot.
# OpenCV hue range is 0..179.
TEAL_HSV_LOW = np.array([80, 150, 130], dtype=np.uint8)
TEAL_HSV_HIGH = np.array([100, 255, 255], dtype=np.uint8)

# Raised objects appear radially displaced away from the camera nadir.
# 0.98 is a conservative initial correction; calibrate after the first dock test.
PERSPECTIVE_PULLBACK = 0.98

# Mild speed increase for the first tuned trial. Keep these synchronized with
# the matching *_MAX_SPEED constants in path_follower.py.
APPROACH_SPEED = 0.42
CARRY_SPEED = 0.30
RETURN_SPEED = 0.46

# Clearance-aware routing for the approach and return legs.
# HARD pads are tried in order; SOFT is the clearance (m) below which the
# route is penalised so it stays in the middle of gaps instead of hugging
# the inflated obstacle edge.
HARD_PADS = (ROBOT_RADIUS + 0.035, ROBOT_RADIUS + 0.022, ROBOT_RADIUS + 0.012,
             ROBOT_RADIUS + 0.005, ROBOT_RADIUS)
SOFT_CLEARANCE = 0.20
CLEARANCE_WEIGHT = 4.0
START_DELAY = 0.3

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)

# Broad hue bands for the other coloured payload tops, used to put them back
# into the obstacle map after clearing painted floor regions.
STATION_HSV_BANDS = (
    (np.array([5, 130, 130], np.uint8), np.array([22, 255, 255], np.uint8)),    # orange
    (np.array([78, 130, 120], np.uint8), np.array([101, 255, 255], np.uint8)),  # teal
    (np.array([128, 130, 120], np.uint8), np.array([155, 255, 255], np.uint8)), # purple
    (np.array([165, 130, 130], np.uint8), np.array([179, 255, 255], np.uint8)),# pink
)


# -----------------------------------------------------------------------------
# Camera and occupancy grid
# -----------------------------------------------------------------------------
def read_frame(url=CAMERA_URL):
    cap = cv2.VideoCapture(url)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"No frame received from {url}; is task3a.launch.py running?")
    return frame


def crop_arena(frame):
    return frame[ARENA_TOP:ARENA_TOP + ARENA_PIXELS,
                 ARENA_LEFT:ARENA_LEFT + ARENA_PIXELS]


def pixel_to_world(u, v, pullback=PERSPECTIVE_PULLBACK):
    """Convert full-image pixels to floor-plane /odom metres.

    The camera nadir is the centre of the arena crop. Pulling the raised top
    slightly toward that point compensates for perspective displacement.
    """
    nadir_u = ARENA_LEFT + ARENA_PIXELS / 2.0
    nadir_v = ARENA_TOP + ARENA_PIXELS / 2.0
    floor_u = nadir_u + (float(u) - nadir_u) * pullback
    floor_v = nadir_v + (float(v) - nadir_v) * pullback
    x = (floor_u - ARENA_LEFT) * ARENA_SIZE / ARENA_PIXELS
    y = (floor_v - ARENA_TOP) * ARENA_SIZE / ARENA_PIXELS
    return float(x), float(y)


def find_payload(frame):
    """Detect payload_beta's bright teal top and return its /odom (x, y).

    The area/aspect filters reject the larger circular pad and small teal
    markings. The selected component is the compact, approximately square top.
    """
    crop = crop_arena(frame)
    hsv = cv2.cvtColor(cv2.medianBlur(crop, 5), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, TEAL_HSV_LOW, TEAL_HSV_HIGH)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        aspect = w / float(max(h, 1))
        if not (450.0 <= area <= 2400.0):
            continue
        if not (24 <= w <= 60 and 24 <= h <= 60):
            continue
        if not (0.70 <= aspect <= 1.35):
            continue
        moments = cv2.moments(contour)
        if moments["m00"] <= 1e-6:
            continue
        cx = moments["m10"] / moments["m00"] + ARENA_LEFT
        cy = moments["m01"] / moments["m00"] + ARENA_TOP
        # Prefer a compact square component (high fill ratio) and larger area.
        fill = area / float(max(w * h, 1))
        score = area * (0.5 + fill)
        candidates.append((score, cx, cy, area, (x, y, w, h)))

    if not candidates:
        cv2.imwrite("/tmp/task3a_teal_mask.png", mask)
        raise RuntimeError(
            "payload_beta not found. Saved /tmp/task3a_teal_mask.png; "
            "inspect the mask and adjust TEAL_HSV_LOW/HIGH."
        )

    _, cx, cy, area, bbox = max(candidates, key=lambda item: item[0])
    point = pixel_to_world(cx, cy)

    return point


def _detect_station_footprints(frame):
    """Detect payload objects, not the coloured floor pads beneath them.

    The coloured circular/large pad is painted floor and must remain drivable.
    Only compact, approximately square payload tops are restored as obstacles.
    """
    crop = crop_arena(frame)
    hsv = cv2.cvtColor(cv2.medianBlur(crop, 5), cv2.COLOR_BGR2HSV)
    found = []

    for low, high in STATION_HSV_BANDS:
        mask = cv2.inRange(hsv, low, high)
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)
            aspect = w / float(max(h, 1))

            # The four coloured pads are larger than the crate tops. Do not
            # treat those painted pads as physical obstacles.
            if not (450.0 <= area <= 2500.0):
                continue
            if not (24 <= w <= 60 and 24 <= h <= 60):
                continue
            if not (0.70 <= aspect <= 1.35):
                continue

            moments = cv2.moments(contour)
            if moments["m00"] <= 1e-6:
                continue
            u = moments["m10"] / moments["m00"] + ARENA_LEFT
            v = moments["m01"] / moments["m00"] + ARENA_TOP
            centre = pixel_to_world(u, v)

            # Ignore any compact coloured detail on the destination marker.
            if math.dist(centre, DESTINATION) < 0.24:
                continue
            found.append((centre, 0.1088, 0.1089))

    # Merge multiple colour-mask detections of the same physical crate.
    unique = []
    for centre, hx, hy in found:
        match = next(
            (i for i, item in enumerate(unique)
             if math.dist(centre, item[0]) < 0.12),
            None,
        )
        if match is None:
            unique.append((centre, hx, hy))
        else:
            old = unique[match]
            unique[match] = (old[0], max(old[1], hx), max(old[2], hy))
    return unique


def frame_to_occupancy(frame):
    """Return grid[y, x], True means obstacle. Only sand is initially free."""
    hsv = cv2.cvtColor(cv2.medianBlur(crop_arena(frame), 5), cv2.COLOR_BGR2HSV)
    sand_low = np.array([10, 40, 170], dtype=np.uint8)
    sand_high = np.array([30, 120, 255], dtype=np.uint8)
    obstacles = cv2.bitwise_not(cv2.inRange(hsv, sand_low, sand_high))
    obstacles = cv2.morphologyEx(obstacles, cv2.MORPH_OPEN,
                                 np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(obstacles, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(obstacles, contours, -1, 255, cv2.FILLED)
    small = cv2.resize(obstacles, (GRID_CELLS, GRID_CELLS),
                        interpolation=cv2.INTER_AREA)
    return small > 0


def clear_circle(occupied, xy, radius):
    rows, cols = np.indices(occupied.shape)
    x = (cols + 0.5) * CELL_SIZE
    y = (rows + 0.5) * CELL_SIZE
    occupied[(x - xy[0]) ** 2 + (y - xy[1]) ** 2 <= radius ** 2] = False


def mark_square(occupied, xy, half_x=0.1088, half_y=0.1089):
    """Mark a rectangular payload/station footprint in grid[y, x]."""
    x0 = max(0, int(math.floor((xy[0] - half_x) / CELL_SIZE)))
    x1 = min(GRID_CELLS, int(math.ceil((xy[0] + half_x) / CELL_SIZE)) + 1)
    y0 = max(0, int(math.floor((xy[1] - half_y) / CELL_SIZE)))
    y1 = min(GRID_CELLS, int(math.ceil((xy[1] + half_y) / CELL_SIZE)) + 1)
    occupied[y0:y1, x0:x1] = True


def remove_drivable(frame, occupied, robots, station_footprints, target_payload=None):
    """Clear painted floor while preserving non-target stations and pillars.

    Only the target station's pad is locally cleared for the docking approach.
    The other station footprints remain obstacles.
    """
    hsv = cv2.cvtColor(
        cv2.medianBlur(crop_arena(frame), 5),
        cv2.COLOR_BGR2HSV
    )
    coloured_paint = (
        (hsv[:, :, 1] >= 55) &
        (hsv[:, :, 2] >= 65)
    )
    paint_coverage = cv2.resize(
        coloured_paint.astype(np.float32),
        (GRID_CELLS, GRID_CELLS),
        interpolation=cv2.INTER_AREA
    )
    occupied[paint_coverage >= 0.35] = False

    clear_circle(occupied, START, 0.14)
    for robot_xy in robots:
        clear_circle(
            occupied,
            robot_xy,
            ROBOT_RADIUS + SAFETY_MARGIN + 0.025
        )

    # Restore all payloads as obstacles; do not erase every station with a
    # large 0.22 m disk, which can also erase nearby fallen pillars.
    for centre, half_x, half_y in station_footprints:
        mark_square(occupied, centre, half_x, half_y)

    # The target station pad is the only local docking exception.
    # 0.18 m corresponds to the visible pad radius in the provided camera frame.
    if target_payload is not None:
        clear_circle(occupied, target_payload, 0.18)
        mark_square(occupied, target_payload)

    return occupied


def clear_destination_floor_markings(occupied, radius=0.38, max_component_area=80):
    """Remove small decorative line components inside the central hex marker.

    The central hexagon is painted floor, not a solid obstacle. Its dark
    outlines survive colour thresholding and otherwise become artificial
    barriers after the long carried footprint is applied. Small components
    predominantly inside the known marker region are cleared. Larger
    connected components are retained as possible fallen pillars.
    """
    cleaned = occupied.copy()
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        occupied.astype(np.uint8), connectivity=8
    )

    rows, cols = np.indices(occupied.shape)
    world_x = (cols + 0.5) * CELL_SIZE
    world_y = (rows + 0.5) * CELL_SIZE
    marker_region = (
        (world_x - DESTINATION[0]) ** 2
        + (world_y - DESTINATION[1]) ** 2
        <= radius ** 2
    )

    for label_id in range(1, count):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area > max_component_area:
            continue

        component = labels == label_id
        overlap = int(np.count_nonzero(component & marker_region))

        # Clear only small components that mostly belong to the marker.
        if overlap / float(max(area, 1)) >= 0.5:
            cleaned[component] = False

    return cleaned


def remove_isolated_noise(occupied, min_area=15):
    """Remove isolated sensor/texture noise speckles smaller than real obstacles."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        occupied.astype(np.uint8), connectivity=8
    )
    cleaned = occupied.copy()
    for label_id in range(1, count):
        if stats[label_id, cv2.CC_STAT_AREA] < min_area:
            cleaned[labels == label_id] = False
    return cleaned


# -----------------------------------------------------------------------------
# Planning grids and A*
# -----------------------------------------------------------------------------
def planning_grid(occupied, pad=ROBOT_RADIUS + SAFETY_MARGIN):
    """Convert grid[y,x] to blocked[x,y], inflating by `pad` metres."""
    k = int(math.ceil(pad / CELL_SIZE))
    if k > 0:
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*k + 1, 2*k + 1))
        inflated = cv2.dilate(occupied.astype(np.uint8), disc) > 0
    else:
        inflated = occupied.copy()
    n = int(round(ARENA_SIZE / PLAN_CELL))
    centre = (np.arange(n) + 0.5) * PLAN_CELL
    fine = np.minimum((centre / CELL_SIZE).astype(int), GRID_CELLS - 1)
    blocked = inflated[np.ix_(fine, fine)].T
    near_wall = (centre < pad) | (centre > ARENA_SIZE - pad)
    blocked[near_wall, :] = True
    blocked[:, near_wall] = True
    return blocked


def _carry_kernel():
    """
    Generate the combined physical footprint of the crate and robot.

    Robot trails the crate along the negative X direction.
    The returned kernel is indexed [y, x].
    """

    dx_min = math.floor(
        (SLOT[0] - ROBOT_RADIUS) / CELL_SIZE
    )

    dx_max = math.ceil(
        0.1088 / CELL_SIZE
    )

    dy = math.ceil(
        max(0.1089, ROBOT_RADIUS) / CELL_SIZE
    )

    dx_values = np.arange(dx_min, dx_max + 1)
    dy_values = np.arange(-dy, dy + 1)

    dx, dy_grid = np.meshgrid(
        dx_values * CELL_SIZE,
        dy_values * CELL_SIZE
    )

    # Account conservatively for the finite grid-cell dimensions.
    cell_margin = CELL_SIZE * math.sqrt(2) / 2.0

    # Crate footprint.
    crate = (
        (np.abs(dx) <= 0.1088 + cell_margin) &
        (np.abs(dy_grid) <= 0.1089 + cell_margin)
    )

    # Robot chassis footprint.
    robot = (
        (dx - SLOT[0]) ** 2 + dy_grid ** 2
        <= (ROBOT_RADIUS + cell_margin) ** 2
    )

    kernel = (crate | robot).astype(np.uint8)

    anchor = (-dx_min, dy)

    return kernel, anchor

def clear_carried_footprint(occupied, payload_xy):
    """Clear the crate's rasterized footprint from the obstacle map.

    IMPORTANT: use the exact same grid bounds as mark_square(). The previous
    centre-distance mask left the final row/column written by mark_square()
    occupied. After asymmetric footprint dilation, those residual cells
    falsely blocked the carrying route near its source/destination.
    """
    half_x = 0.1088
    half_y = 0.1089

    x0 = max(0, int(math.floor((payload_xy[0] - half_x) / CELL_SIZE)))
    x1 = min(
        GRID_CELLS,
        int(math.ceil((payload_xy[0] + half_x) / CELL_SIZE)) + 1
    )
    y0 = max(0, int(math.floor((payload_xy[1] - half_y) / CELL_SIZE)))
    y1 = min(
        GRID_CELLS,
        int(math.ceil((payload_xy[1] + half_y) / CELL_SIZE)) + 1
    )

    occupied[y0:y1, x0:x1] = False


def carry_grid(occupied, source_payload, destination):
    """
    Inflate obstacles by the combined robot-and-crate footprint.

    The source and destination footprints are cleared because
    the robot and crate are expected to occupy those positions.
    """

    base = occupied.copy()

    # Clear the exact physical footprint at both endpoints.
    clear_carried_footprint(base, source_payload)
    clear_carried_footprint(base, destination)

    # Keep arena boundaries as obstacles.
    base[0, :] = True
    base[-1, :] = True
    base[:, 0] = True
    base[:, -1] = True

    kernel, anchor = _carry_kernel()
    carried = cv2.dilate(
        base.astype(np.uint8),
        kernel,
        anchor=anchor
    ) > 0
    return carried




def to_cell(p):
    n = int(round(ARENA_SIZE / PLAN_CELL))
    return (min(max(int(p[0] / PLAN_CELL), 0), n - 1),
            min(max(int(p[1] / PLAN_CELL), 0), n - 1))


def to_world(c):
    return ((c[0] + 0.5) * PLAN_CELL, (c[1] + 0.5) * PLAN_CELL)


def nearest_free(blocked, p, max_r=0.35):
    """Return the nearest free cell within max_r, without a full Python scan.

    The old implementation visited every cell using nested Python loops.
    This version restricts work to the local square and evaluates candidates
    in NumPy. The candidate filter and Euclidean ranking match the old logic.
    """
    c = to_cell(p)
    if not blocked[c]:
        return c

    nx, ny = blocked.shape
    # A small one-cell margin makes the crop robust to cell-centre rounding;
    # the exact max_r box is applied to the candidates below.
    ix0 = max(0, int(math.floor((p[0] - max_r) / PLAN_CELL)) - 1)
    ix1 = min(nx, int(math.ceil((p[0] + max_r) / PLAN_CELL)) + 1)
    iy0 = max(0, int(math.floor((p[1] - max_r) / PLAN_CELL)) - 1)
    iy1 = min(ny, int(math.ceil((p[1] + max_r) / PLAN_CELL)) + 1)

    local_free = np.argwhere(~blocked[ix0:ix1, iy0:iy1])
    if local_free.size == 0:
        return None

    cells = local_free + np.array([ix0, iy0])
    wx = (cells[:, 0] + 0.5) * PLAN_CELL
    wy = (cells[:, 1] + 0.5) * PLAN_CELL
    valid = (np.abs(wx - p[0]) <= max_r) & (np.abs(wy - p[1]) <= max_r)
    if not np.any(valid):
        return None

    cells = cells[valid]
    dx = (cells[:, 0] + 0.5) * PLAN_CELL - p[0]
    dy = (cells[:, 1] + 0.5) * PLAN_CELL - p[1]
    best = int(np.argmin(dx * dx + dy * dy))
    return int(cells[best, 0]), int(cells[best, 1])


def _line_is_clear(blocked, a, b):
    distance = math.dist(a, b)
    steps = max(1, int(math.ceil(distance / (PLAN_CELL * 0.25))))
    for k in range(steps + 1):
        ratio = k / steps
        x = a[0] + ratio * (b[0] - a[0])
        y = a[1] + ratio * (b[1] - a[1])
        if blocked[to_cell((x, y))]:
            return False
    return True


def _astar(blocked, start_cell, goal_cell):
    if blocked[start_cell] or blocked[goal_cell]:
        return None
    if start_cell == goal_cell:
        return [start_cell]

    neighbours = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                  (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
                  (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2)))

    def heuristic(c):
        return math.hypot(goal_cell[0] - c[0], goal_cell[1] - c[1])

    open_heap = [(heuristic(start_cell), 0.0, start_cell)]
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
            nxt = (current[0] + di, current[1] + dj)
            if not (0 <= nxt[0] < blocked.shape[0] and
                    0 <= nxt[1] < blocked.shape[1]):
                continue
            if blocked[nxt] or nxt in closed:
                continue
            if di and dj and (blocked[current[0] + di, current[1]] or
                              blocked[current[0], current[1] + dj]):
                continue
            tentative = g_score[current] + step_cost
            if tentative < g_score.get(nxt, float("inf")):
                came_from[nxt] = current
                g_score[nxt] = tentative
                heapq.heappush(open_heap,
                               (tentative + heuristic(nxt), tentative, nxt))
    return None


def _clear_blocked_circle(blocked, point, radius, wall_pad):
    """Local exception at a start/dock point without clearing arena walls."""
    # `blocked` is indexed [i=x, j=y], unlike the camera occupancy grid
    # which is indexed [row=y, col=x]. Keep the axes in world-coordinate order.
    ix, iy = np.indices(blocked.shape)
    x = (ix + 0.5) * PLAN_CELL
    y = (iy + 0.5) * PLAN_CELL
    inside = ((x - point[0]) ** 2 + (y - point[1]) ** 2 <= radius ** 2)
    away_from_wall = ((x >= wall_pad) & (x <= ARENA_SIZE - wall_pad) &
                      (y >= wall_pad) & (y <= ARENA_SIZE - wall_pad))
    blocked[inside & away_from_wall] = False


def plan_route(blocked, start, goal, speed, wall_pad=ROBOT_RADIUS + SAFETY_MARGIN,
               start_clear=0.075, goal_clear=0.12):
    """Plan one leg and return timed (t,x,y) waypoints, or None."""
    if blocked.ndim != 2:
        raise ValueError("Expected a 2-D planning grid")

    start = (float(start[0]), float(start[1]))
    goal = (float(goal[0]), float(goal[1]))
    grid = blocked.copy()
    # Allow the exact start/docking point to connect to nearby free space.
    _clear_blocked_circle(grid, start, start_clear, wall_pad)
    _clear_blocked_circle(grid, goal, goal_clear, wall_pad)

    sc = nearest_free(grid, start)
    gc = nearest_free(grid, goal)
    if sc is None or gc is None:
        return None
    cells = _astar(grid, sc, gc)
    if cells is None:
        return None

    raw = [start]
    raw.extend(to_world(c) for c in cells[1:-1])
    raw.append(goal)

    # Greedy line-of-sight smoothing: take the farthest reachable next point.
    smooth = [raw[0]]
    i = 0
    while i < len(raw) - 1:
        j = len(raw) - 1
        while j > i + 1 and not _line_is_clear(grid, raw[i], raw[j]):
            j -= 1
        if not _line_is_clear(grid, raw[i], raw[j]):
            return None
        smooth.append(raw[j])
        i = j

    route = [(0.0, start[0], start[1])]
    elapsed = 0.0
    previous = start
    for point in smooth[1:]:
        distance = math.dist(previous, point)
        if distance > 1e-8:
            elapsed += distance / max(float(speed), 1e-3)
            route.append((elapsed, float(point[0]), float(point[1])))
            previous = point
    # Small settle interval at the endpoint.
    route.append((elapsed + 0.5, goal[0], goal[1]))
    return route



# -----------------------------------------------------------------------------
# Clearance-aware planning (approach / return legs)
# -----------------------------------------------------------------------------
def fine_raw_occupancy(occupied):
    """occupied[row=y, col=x] -> raw[x, y] at PLAN_CELL, with NO inflation."""
    n = int(round(ARENA_SIZE / PLAN_CELL))
    centre = (np.arange(n) + 0.5) * PLAN_CELL
    fine = np.minimum((centre / CELL_SIZE).astype(int), GRID_CELLS - 1)
    return occupied[np.ix_(fine, fine)].T.copy()


def clearance_field(raw):
    """Metres from every cell centre to the nearest obstacle or arena wall."""
    padded = np.pad(raw, 1, constant_values=True)   # walls count as obstacles
    dist = cv2.distanceTransform((~padded).astype(np.uint8), cv2.DIST_L2, 5)
    return dist[1:-1, 1:-1] * PLAN_CELL


def _astar_clearance(blocked, clearance, start_cell, goal_cell, hard):
    """A* whose step cost rises as clearance falls below SOFT_CLEARANCE."""
    if blocked[start_cell] or blocked[goal_cell]:
        return None
    span = max(SOFT_CLEARANCE - hard, 1e-6)
    penalty = np.clip((SOFT_CLEARANCE - clearance) / span, 0.0, 1.0) ** 2
    neighbours = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                  (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
                  (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2)))

    def heuristic(c):
        return math.hypot(goal_cell[0] - c[0], goal_cell[1] - c[1])

    heap = [(heuristic(start_cell), 0.0, start_cell)]
    came_from, g_score, closed = {}, {start_cell: 0.0}, set()
    while heap:
        _, cost, current = heapq.heappop(heap)
        if current in closed:
            continue
        if current == goal_cell:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return path[::-1]
        closed.add(current)
        for di, dj, step in neighbours:
            nxt = (current[0] + di, current[1] + dj)
            if not (0 <= nxt[0] < blocked.shape[0] and
                    0 <= nxt[1] < blocked.shape[1]):
                continue
            if blocked[nxt] or nxt in closed:
                continue
            if di and dj and (blocked[current[0] + di, current[1]] or
                              blocked[current[0], current[1] + dj]):
                continue
            tentative = cost + step * (1.0 + CLEARANCE_WEIGHT * penalty[nxt])
            if tentative < g_score.get(nxt, float("inf")):
                g_score[nxt] = tentative
                came_from[nxt] = current
                heapq.heappush(heap,
                               (tentative + heuristic(nxt), tentative, nxt))
    return None


def _smooth_keep_clearance(cells, blocked, clearance, slack=0.020):
    """Line-of-sight smoothing that never gives back clearance.

    A shortcut i->j is accepted only if every sample on it is unblocked AND
    has at least as much clearance as the A* path itself had on that stretch
    (capped at SOFT_CLEARANCE). The old smoothing took the straightest line
    that merely avoided the inflated cells, which hugs obstacle corners.
    """
    pts = [((c[0] + 0.5) * PLAN_CELL, (c[1] + 0.5) * PLAN_CELL) for c in cells]
    nx, ny = blocked.shape

    def segment_ok(i, j):
        need = min(SOFT_CLEARANCE, min(clearance[c] for c in cells[i:j + 1])) - slack
        a, b = pts[i], pts[j]
        steps = max(1, int(math.dist(a, b) / (PLAN_CELL * 0.25)))
        for k in range(steps + 1):
            r = k / steps
            x, y = a[0] + r * (b[0] - a[0]), a[1] + r * (b[1] - a[1])
            c = (min(max(int(x / PLAN_CELL), 0), nx - 1),
                 min(max(int(y / PLAN_CELL), 0), ny - 1))
            if blocked[c] or clearance[c] < need:
                return False
        return True

    keep, i = [0], 0
    while i < len(cells) - 1:
        j = len(cells) - 1
        while j > i + 1 and not segment_ok(i, j):
            j -= 1
        keep.append(j)
        i = j
    return [pts[k] for k in keep]


def plan_route_clear(occupied, start, goal, speed, start_clear=0.075,
                     goal_clear=0.12):
    """Clearance-aware replacement for plan_route() on the free-roaming legs.

    Returns timed (t, x, y) waypoints. Each segment's time stamp encodes a
    clearance-dependent speed (slower in tight gaps), which the follower reads.
    """
    start = (float(start[0]), float(start[1]))
    goal = (float(goal[0]), float(goal[1]))
    raw = fine_raw_occupancy(occupied)
    clearance = clearance_field(raw)
    ix, iy = np.indices(raw.shape)
    wx, wy = (ix + 0.5) * PLAN_CELL, (iy + 0.5) * PLAN_CELL
    inner = ((wx >= ROBOT_RADIUS) & (wx <= ARENA_SIZE - ROBOT_RADIUS) &
             (wy >= ROBOT_RADIUS) & (wy <= ARENA_SIZE - ROBOT_RADIUS))

    for hard in HARD_PADS:
        blocked = clearance < hard
        # Local exceptions at the start circle / docking point only.
        for point, radius in ((start, start_clear), (goal, goal_clear)):
            blocked[(((wx - point[0]) ** 2 + (wy - point[1]) ** 2)
                     <= radius ** 2) & inner] = False
        sc = nearest_free(blocked, start)
        gc = nearest_free(blocked, goal)
        if sc is None or gc is None:
            continue
        cells = _astar_clearance(blocked, clearance, sc, gc, hard)
        if cells is None:
            continue
        pts = _smooth_keep_clearance(cells, blocked, clearance)
        pts[0], pts[-1] = start, goal

        route, elapsed = [(0.0, start[0], start[1])], 0.0
        for a, b in zip(pts, pts[1:]):
            length = math.dist(a, b)
            if length < 1e-8:
                continue
            n = max(1, int(length / 0.01))
            seg_clear = min(
                clearance[min(max(int((a[0] + (b[0] - a[0]) * k / n) / PLAN_CELL), 0), raw.shape[0] - 1),
                          min(max(int((a[1] + (b[1] - a[1]) * k / n) / PLAN_CELL), 0), raw.shape[1] - 1)]
                for k in range(n + 1))
            # Full speed with >= 0.18 m clearance, 75 % speed at 0.10 m.
            frac = min(max((seg_clear - 0.10) / 0.08, 0.0), 1.0)
            elapsed += length / max(speed * (0.75 + 0.25 * frac), 1e-3)
            route.append((elapsed, float(b[0]), float(b[1])))
        route.append((elapsed + 0.5, goal[0], goal[1]))
        return route
    return None



def save_plan_overlay(frame, occupied, legs, path="/tmp/task3a_plan_overlay.png"):
    """Draw every planned leg on the exact frame the planner used.

    legs: {name: [(t, x, y), ...]}. Circles are ROBOT_RADIUS wide. Also logs
    the smallest centre-to-obstacle clearance of each leg (docking pocket
    excluded) so a collision can be matched to a planned squeeze.
    """
    crop = crop_arena(frame).copy()
    clearance = clearance_field(fine_raw_occupancy(occupied))
    colours = {"approach": (255, 200, 0), "carry": (0, 255, 0), "return": (255, 0, 255)}
    scale = ARENA_PIXELS / ARENA_SIZE
    report = []
    for name, route in legs.items():
        if not route:
            continue
        pts = [(x, y) for _, x, y in route]
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            cv2.line(crop, (int(x1 * scale), int(y1 * scale)),
                     (int(x2 * scale), int(y2 * scale)), colours[name], 2)
        low = (9.9, 0.0, 0.0)
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            steps = max(1, int(math.dist((x1, y1), (x2, y2)) / 0.01))
            for k in range(steps + 1):
                x = x1 + (x2 - x1) * k / steps
                y = y1 + (y2 - y1) * k / steps
                if math.dist((x, y), pts[0]) < 0.25 or math.dist((x, y), pts[-1]) < 0.25:
                    continue
                c = clearance[min(max(int(x / PLAN_CELL), 0), clearance.shape[0] - 1),
                              min(max(int(y / PLAN_CELL), 0), clearance.shape[1] - 1)]
                if c < low[0]:
                    low = (c, x, y)
        for x, y in pts[1:-1]:
            cv2.circle(crop, (int(x * scale), int(y * scale)),
                       int(ROBOT_RADIUS * scale), (255, 255, 255), 1)
        if low[0] < 9.0:
            cv2.circle(crop, (int(low[1] * scale), int(low[2] * scale)),
                       int(ROBOT_RADIUS * scale), (0, 0, 255), 2)
            report.append("%s min clearance %.3f m at (%.2f, %.2f)" % ((name,) + low))
    cv2.imwrite(path, crop)
    return report


def plan_carry(occupied, payload_xy):
    """Plan the crate-centre route using the full robot-plus-payload footprint."""
    carry_source_map = clear_destination_floor_markings(occupied)
    carried_occupied = carry_grid(carry_source_map, payload_xy, DESTINATION)

    # carry_grid already applies the combined footprint, so do not inflate again.
    blocked = planning_grid(carried_occupied, pad=0.0)
    return plan_route(
        blocked,
        payload_xy,
        DESTINATION,
        CARRY_SPEED,
        wall_pad=0.0,
        start_clear=0.0,
        goal_clear=0.0,
    )


def to_path_msg(plan, start_time=None):
    """Convert timed (t,x,y) points to nav_msgs/Path.

    start_time=None means pose stamps are relative durations from zero. For the
    approach path, start_time is an absolute ROS time (Task 2B convention).
    """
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


def seconds_to_time_msg(seconds):
    whole = int(math.floor(max(0.0, seconds)))
    nanoseconds = int(round((max(0.0, seconds) - whole) * 1e9))
    if nanoseconds >= 1_000_000_000:
        whole += 1
        nanoseconds -= 1_000_000_000
    return Time(sec=whole, nanosec=nanoseconds)


def builtin_zero_time():
    return Time(sec=0, nanosec=0)


# -----------------------------------------------------------------------------
# ROS 2 planner node
# -----------------------------------------------------------------------------
class PathPlanner(Node):
    def __init__(self):
        super().__init__("task_3a_path_planner")
        self.pose = None
        self.planned = False
        self.odom_sub = self.create_subscription(Odometry, "/r2/odom",
                                                 self.odom_cb, 10)
        self.approach_pub = self.create_publisher(Path, "/r2/plan", LATCHED)
        self.carry_pub = self.create_publisher(Path, "/carry_plan", LATCHED)
        self.return_pub = self.create_publisher(Path, "/r2/return_plan", LATCHED)
        self.timer = self.create_timer(0.5, self.tick)
        self.get_logger().info("Task 3A planner waiting for /r2/odom")

    def odom_cb(self, msg):
        p = msg.pose.pose.position
        self.pose = (float(p.x), float(p.y))

    def tick(self):
        if self.planned or self.pose is None:
            return
        try:
            frame = read_frame()
            payload_xy = find_payload(frame)
            station_footprints = _detect_station_footprints(frame)
            if all(math.dist(payload_xy, item[0]) > 0.05
                   for item in station_footprints):
                station_footprints.append((payload_xy, 0.1088, 0.1089))

            occupied = frame_to_occupancy(frame)
            occupied = remove_drivable(
                frame, occupied, [self.pose], station_footprints,
                target_payload=payload_xy
            )

            # The central hexagon is painted floor, not a physical obstacle.
            # Clean its small decorative outline components for ALL three legs,
            # not only inside plan_carry(). Larger components are retained.
            occupied = clear_destination_floor_markings(occupied)
            occupied = remove_isolated_noise(occupied)

            # 1) Approach: crate remains on its pad and is an obstacle.
            dock_xy = (payload_xy[0] + SLOT[0], payload_xy[1] + SLOT[1])
            approach_blocked = planning_grid(occupied, pad=ROBOT_RADIUS)
            self.get_logger().info(
                "Planning approach: robot=(%.3f, %.3f), payload=(%.3f, %.3f), "
                "dock=(%.3f, %.3f), detected payload footprints=%d" %
                (self.pose[0], self.pose[1], payload_xy[0], payload_xy[1],
                 dock_xy[0], dock_xy[1], len(station_footprints))
            )
            approach = plan_route_clear(
                occupied, self.pose, dock_xy, APPROACH_SPEED,
                start_clear=0.075, goal_clear=0.12
            )
            if approach is None:  # fall back to the original shortest-path planner
                approach = plan_route(
                    approach_blocked,
                    self.pose,
                    dock_xy,
                    APPROACH_SPEED,
                    wall_pad=ROBOT_RADIUS,
                    start_clear=0.075,
                    goal_clear=0.12
                )
            if approach is None:
                raise RuntimeError("no route to payload docking point")

            # 2) Carry: plan the crate centre using the complete carried shape.
            carry = plan_carry(occupied, payload_xy)
            if carry is None:
                raise RuntimeError("no way to carry payload to destination")

            # 3) Return: old pad is empty; payload now occupies destination.
            return_occupied = occupied.copy()
            clear_circle(return_occupied, payload_xy, 0.18)
            return_occupied = clear_destination_floor_markings(return_occupied)
            mark_square(return_occupied, DESTINATION)
            return_blocked = planning_grid(return_occupied, pad=ROBOT_RADIUS)
            return_xy = (DESTINATION[0] + SLOT[0], DESTINATION[1] + SLOT[1])
            return_plan = plan_route_clear(
                return_occupied, return_xy, START, RETURN_SPEED,
                start_clear=0.12, goal_clear=0.075
            )
            if return_plan is None:  # fall back to the original planner
                return_plan = plan_route(
                    return_blocked,
                    return_xy,
                    START,
                    RETURN_SPEED,
                    wall_pad=ROBOT_RADIUS,
                    start_clear=0.12,
                    goal_clear=0.075
                )
            if return_plan is None:
                raise RuntimeError("no route back to the start circle")

            # Publish all three latched plans. Only the approach has a future
            # absolute start time; carry and return are relative to service events.
            approach_start = self.get_clock().now() + Duration(seconds=START_DELAY)
            self.approach_pub.publish(to_path_msg(approach, approach_start))
            self.carry_pub.publish(to_path_msg(carry, None))
            self.return_pub.publish(to_path_msg(return_plan, None))

            self.planned = True
            self.get_logger().info(
                "payload_beta detected at (%.3f, %.3f); published /r2/plan, "
                "/carry_plan and /r2/return_plan" % payload_xy
            )
            self.get_logger().info(
                "approach=%d poses, carry=%d poses, return=%d poses" %
                (len(approach), len(carry), len(return_plan))
            )
        except Exception as exc:
            self.get_logger().error(f"Task 3A planning failed: {exc}")
            self.planned = False


def main():
    rclpy.init()
    node = PathPlanner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
