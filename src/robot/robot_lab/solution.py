"""Your code for the Robot branch: fill in every ``# BEGIN TODO n`` ... ``# END TODO n`` block.

Units: metres, seconds, radians. Angles counter-clockwise, ``yaw = 0`` along +x.
Grids are indexed ``occ[i, j]`` with ``i`` along x and ``j`` along y (see ``world.GridSpec``).

TODO 1  fk_2link, ik_2link                 arm kinematics (2 revolute joints)
TODO 2  inflate_grid, scan_to_grid         occupancy grid from a LiDAR scan
TODO 3  astar                              grid planner, 8-connected
TODO 4  rrt_star                           sampling planner
TODO 5  shortcut, path_curvature           smoothing and the curvature it leaves
TODO 6  pure_pursuit                       steering law for a unicycle
TODO 7  navigate                           closed loop: follow a path until goal / contact / timeout
Bonus   navigate_replan                    plan on your own LiDAR map and replan while driving
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from .world import (DT, ROBOT_RADIUS, V_MAX, W_MAX, GridSpec, grid_segment_free, lidar_scan, resample,
                    unicycle_step, wrap)

__all__ = ["fk_2link", "ik_2link", "inflate_grid", "scan_to_grid", "astar", "rrt_star", "shortcut",
           "path_curvature", "pure_pursuit", "navigate", "navigate_replan"]


# ============================================================================ TODO 1 · arm kinematics
def fk_2link(q, l1: float = 0.4, l2: float = 0.3) -> np.ndarray:
    """Forward kinematics of a planar arm with two revolute joints, base at the origin.

    Args:
        q: Joint angles ``(q1, q2)``; ``q2`` is measured relative to link 1.
        l1, l2: Link lengths (m).

    Returns:
        End-effector position ``array([x, y])``.
    """
    # BEGIN TODO 1
    q1, q2 = q
    return np.array([l1 * math.cos(q1) + l2 * math.cos(q1 + q2),
                     l1 * math.sin(q1) + l2 * math.sin(q1 + q2)])
    # END TODO 1


def ik_2link(x: float, y: float, l1: float = 0.4, l2: float = 0.3, elbow_up: bool = True):
    """Analytic inverse kinematics of the same arm.

    Returns:
        ``array([q1, q2])`` that reaches ``(x, y)``, or ``None`` if the point is out of reach.
        ``elbow_up=True`` picks the solution with ``q2 <= 0`` (elbow above the line base -> target for a target on +x).
        Both angles wrapped to ``[-pi, pi)``.
    """
    # BEGIN TODO 1
    c2 = (x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    # Allow only floating-point roundoff beyond the workspace boundaries.
    tol = 8 * np.finfo(float).eps
    if c2 < -1.0 - tol or c2 > 1.0 + tol:
        return None
    c2 = float(np.clip(c2, -1.0, 1.0))
    q2 = -math.acos(c2) if elbow_up else math.acos(c2)
    q1 = math.atan2(y, x) - math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))
    return wrap(np.array([q1, q2]))
    # END TODO 1


# ============================================================================ TODO 2 · occupancy grid
def inflate_grid(occ, res: float, radius: float):
    """Grow every occupied cell by a disc of ``radius`` metres (a cell is occupied if its centre is within
    ``radius`` of an occupied cell centre). ``radius <= 0`` returns a copy."""
    # BEGIN TODO 2
    occupied = np.asarray(occ, dtype=bool)
    inflated = occupied.copy()
    if radius <= 0:
        return inflated
    nx, ny = occupied.shape
    extent = math.ceil(radius / res)
    for di in range(-min(extent, nx - 1), min(extent, nx - 1) + 1):
        for dj in range(-min(extent, ny - 1), min(extent, ny - 1) + 1):
            if (di * res) ** 2 + (dj * res) ** 2 > radius ** 2:
                continue
            i0, i1 = max(0, -di), min(nx, nx - di)
            j0, j1 = max(0, -dj), min(ny, ny - dj)
            inflated[i0 + di:i1 + di, j0 + dj:j1 + dj] |= occupied[i0:i1, j0:j1]
    return inflated
    # END TODO 2


def scan_to_grid(ranges, angles, pose, spec: GridSpec, max_range: float = 6.0, inflate: float = 0.0, occ=None):
    """Mark the end point of every beam that hit something (``range < max_range``) as occupied, then inflate.

    Args:
        ranges, angles: From ``world.lidar_scan`` (angles relative to the robot heading).
        pose: Robot pose ``(x, y, yaw)`` at the time of the scan.
        spec: Grid geometry; end points outside the grid are ignored.
        inflate: Inflation radius (m) applied with ``inflate_grid``.
        occ: Optional existing grid (hits before inflation) to add to; it is not modified.

    Returns:
        ``(hits, occ_inflated)``: the raw hit grid (use it as ``occ`` for the next scan) and the inflated grid.
    """
    # BEGIN TODO 2
    hits = np.zeros(spec.shape, dtype=bool) if occ is None else np.array(occ, dtype=bool, copy=True)
    x, y, yaw = pose
    for distance, angle in zip(ranges, angles):
        if distance < max_range:
            endpoint = (x + distance * math.cos(yaw + angle),
                        y + distance * math.sin(yaw + angle))
            if not (spec.x0 <= endpoint[0] < spec.x0 + spec.nx * spec.res
                    and spec.y0 <= endpoint[1] < spec.y0 + spec.ny * spec.res):
                continue
            cell = list(spec.to_cell(endpoint))
            for axis, origin in enumerate((spec.x0, spec.y0)):
                offset = endpoint[axis] - origin
                scaled = offset / spec.res
                nearest = round(scaled)
                # Bound rounding in subtraction/division; snap only near a cell boundary.
                tol = ((math.ulp(endpoint[axis]) + math.ulp(origin) + math.ulp(offset))
                       / spec.res + math.ulp(scaled))
                if abs(scaled - nearest) <= tol:
                    cell[axis] = nearest
            cell = tuple(cell)
            if spec.inside(cell):
                hits[cell] = True
    return hits, inflate_grid(hits, spec.res, inflate)
    # END TODO 2


# ============================================================================ TODO 3 · A*
def astar(occ, start, goal):
    """A* on an 8-connected grid.

    Moves cost 1 (straight) or sqrt(2) (diagonal); a diagonal move is allowed only if both side cells are free
    (no corner cutting). Use an admissible heuristic (octile or Euclidean distance).

    Args:
        occ: Bool grid, ``True`` = blocked.
        start, goal: Cells ``(i, j)``.

    Returns:
        ``(path, n_expanded)``: list of cells from start to goal inclusive (``None`` if no path or if start/goal
        is blocked or outside the grid) and the number of cells popped from the open list.
    """
    # BEGIN TODO 3
    start, goal = tuple(start), tuple(goal)
    nx, ny = occ.shape

    def valid(cell):
        return 0 <= cell[0] < nx and 0 <= cell[1] < ny and not occ[cell]

    if not valid(start) or not valid(goal):
        return None, 0

    def heuristic(cell):
        dx, dy = abs(cell[0] - goal[0]), abs(cell[1] - goal[1])
        return max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy)

    queue = [(heuristic(start), 0.0, start)]
    costs = {start: 0.0}
    parents = {}
    closed = set()
    n_expanded = 0
    while queue:
        _, cost, cell = heapq.heappop(queue)
        n_expanded += 1  # Count every pop, including stale entries, as documented.
        if cost != costs[cell] or cell in closed:
            continue
        closed.add(cell)
        if cell == goal:
            path = [cell]
            while cell != start:
                cell = parents[cell]
                path.append(cell)
            return path[::-1], n_expanded
        i, j = cell
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                neighbor = (i + di, j + dj)
                if not valid(neighbor) or neighbor in closed:
                    continue
                if di and dj and (occ[i + di, j] or occ[i, j + dj]):
                    continue
                candidate = cost + (math.sqrt(2) if di and dj else 1.0)
                if candidate < costs.get(neighbor, math.inf):
                    costs[neighbor] = candidate
                    parents[neighbor] = cell
                    heapq.heappush(queue, (candidate + heuristic(neighbor), candidate, neighbor))
    return None, n_expanded
    # END TODO 3


# ============================================================================ TODO 4 · RRT*
def rrt_star(is_free, start, goal, bounds, rng, n_iter: int = 1500, step: float = 0.5, radius: float = 1.0,
             goal_bias: float = 0.1, goal_tol: float = 0.3):
    """RRT* in the plane.

    Each iteration: sample a point (the goal with probability ``goal_bias``, else uniform in ``bounds``), steer
    from the nearest node at most ``step`` m towards it, and if ``is_free(nearest, new)``:
    choose the parent among the nodes within ``radius`` that gives the lowest cost-to-come through a free segment,
    then rewire those neighbours through the new node when that lowers their cost.
    Keep iterating after the goal is first reached (that is what makes it RRT*, not RRT).

    Args:
        is_free: ``is_free(a, b) -> bool`` for the straight segment ``a -> b``.
        start, goal: ``(x, y)``.
        bounds: ``(xmin, ymin, xmax, ymax)``.
        rng: ``np.random.Generator`` (use only this for randomness).
        goal_tol: A node within this distance of the goal with a free segment to it can finish the path.

    Returns:
        ``(path, info)``: ``path`` is an ``(N, 2)`` array from start to exactly ``goal`` (``None`` if not found);
        ``info = {"n_nodes": int, "cost": float (path length, inf if none), "first_iter": int or None}``
        where ``first_iter`` is the iteration at which the goal was first reached.
    """
    # BEGIN TODO 4
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    xmin, ymin, xmax, ymax = bounds
    nodes = np.empty((n_iter + 1, 2), dtype=float)
    nodes[0] = start
    parents = [-1]
    costs = [0.0]
    children = [set()]
    goal_connections = {}
    first_iter = None
    distance = float(np.linalg.norm(start - goal))
    if distance <= goal_tol and is_free(start, goal):
        goal_connections[0] = distance
        first_iter = 0
    for iteration in range(n_iter):
        sample = goal if rng.random() < goal_bias else rng.uniform((xmin, ymin), (xmax, ymax))
        n = len(parents)
        distances = np.linalg.norm(nodes[:n] - sample, axis=1)
        nearest = int(np.argmin(distances))
        distance = float(distances[nearest])
        if distance == 0:
            continue
        new = nodes[nearest] + (sample - nodes[nearest]) * min(1.0, step / distance)
        if not is_free(nodes[nearest], new):
            continue
        distances = np.linalg.norm(nodes[:n] - new, axis=1)
        neighbors = np.flatnonzero(distances <= radius)
        parent = nearest
        cost = costs[nearest] + float(distances[nearest])
        for index in neighbors:
            candidate = costs[index] + float(distances[index])
            if candidate < cost and is_free(nodes[index], new):
                parent, cost = int(index), candidate
        nodes[n] = new
        parents.append(parent)
        costs.append(cost)
        children.append(set())
        children[parent].add(n)
        # Ancestors cannot be rewired below the new node without forming a cycle.
        ancestors = set()
        ancestor = parent
        while ancestor != -1:
            ancestors.add(ancestor)
            ancestor = parents[ancestor]
        for index in neighbors:
            index = int(index)
            if index in ancestors:
                continue
            candidate = costs[n] + float(distances[index])
            if candidate < costs[index] and is_free(new, nodes[index]):
                children[parents[index]].remove(index)
                parents[index] = n
                children[n].add(index)
                costs[index] = candidate
                # Recompute every descendant from its current parent after rewiring.
                pending = list(children[index])
                while pending:
                    descendant = pending.pop()
                    predecessor = parents[descendant]
                    costs[descendant] = costs[predecessor] + float(
                        np.linalg.norm(nodes[descendant] - nodes[predecessor]))
                    pending.extend(children[descendant])
        distance = float(np.linalg.norm(new - goal))
        if distance <= goal_tol and is_free(new, goal):
            goal_connections[n] = distance
            if first_iter is None:
                first_iter = iteration
    info = {"n_nodes": len(parents), "cost": math.inf, "first_iter": first_iter}
    if not goal_connections:
        return None, info
    best = min(goal_connections, key=lambda index: costs[index] + goal_connections[index])
    indices = []
    index = best
    while index != -1:
        indices.append(index)
        index = parents[index]
    path = nodes[indices[::-1]].copy()
    if not np.array_equal(path[-1], goal):
        path = np.vstack((path, goal))
    info["cost"] = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    return path, info
    # END TODO 4


# ============================================================================ TODO 5 · smoothing
def shortcut(path, is_free, rng, n_iter: int = 200):
    """Random shortcutting: pick two points on the path, and if the straight segment between them is free,
    replace everything in between by that segment. The first and last points never move.

    Returns:
        ``(N, 2)`` array, never longer than the input path.
    """
    # BEGIN TODO 5
    result = np.array(path, dtype=float, copy=True).reshape(-1, 2)
    for _ in range(n_iter):
        if len(result) < 3:
            break
        i, j = sorted(rng.choice(len(result), size=2, replace=False))
        if j > i + 1 and is_free(result[i], result[j]):
            result = np.concatenate((result[:i + 1], result[j:]))
    return result
    # END TODO 5


def path_curvature(path, spacing: float = 0.05) -> np.ndarray:
    """Curvature (1/m) along the path after ``world.resample(path, spacing)``.

    For three consecutive points ``a, b, c`` use the Menger curvature ``4 * area(a, b, c) / (|ab| |bc| |ca|)``
    with a sign: positive for a left turn. Returns an array with one value per interior point
    (empty if fewer than 3 points).
    """
    # BEGIN TODO 5
    points = np.asarray(path, dtype=float).reshape(-1, 2)
    if len(points) == 0:
        return np.empty(0, dtype=float)
    points = resample(points, spacing)
    if len(points) < 3:
        return np.empty(0, dtype=float)
    ab = points[1:-1] - points[:-2]
    bc = points[2:] - points[1:-1]
    ac = points[2:] - points[:-2]
    cross = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    denominator = (np.linalg.norm(ab, axis=1) * np.linalg.norm(bc, axis=1)
                   * np.linalg.norm(ac, axis=1))
    curvature = np.zeros(len(points) - 2, dtype=float)
    np.divide(2 * cross, denominator, out=curvature, where=denominator > 0)
    return curvature
    # END TODO 5


# ============================================================================ TODO 6 · pure pursuit
def pure_pursuit(pose, path, idx: int, lookahead: float, v_ref: float = 0.6, w_max: float = W_MAX):
    """Pure pursuit for a unicycle.

    1. Move ``idx`` forward (never backward) to the path point closest to the robot, searching only a short
       window ahead (at most ``2 * lookahead`` m of path) so a path that comes back near itself is not skipped.
    2. Target = first path point at least ``lookahead`` m from the robot, searching forward from ``idx``;
       if none is that far, the last point.
    3. ``alpha`` = bearing of the target in the robot frame. If ``|alpha| > pi/2`` turn in place:
       ``v = 0, w = w_max * sign(alpha)``. Otherwise ``w = 2 v_ref sin(alpha) / L`` with ``L`` the distance to the
       target; if ``|w| > w_max`` clip it and lower ``v`` so the turning radius stays the same.

    Args:
        pose: ``(x, y, yaw)``.
        path: ``(N, 2)`` points, densely spaced (use ``world.resample``).

    Returns:
        ``(v, w, idx, target)``.
    """
    # BEGIN TODO 6
    points = np.asarray(path, dtype=float)
    xy = np.asarray(pose[:2], dtype=float)
    end = idx
    arclength = 0.0
    while end + 1 < len(points):
        segment = float(np.linalg.norm(points[end + 1] - points[end]))
        if arclength + segment > 2 * lookahead:
            break
        arclength += segment
        end += 1
    distances = np.linalg.norm(points[idx:end + 1] - xy, axis=1)
    idx += int(np.argmin(distances))
    target = points[-1]
    for point in points[idx:]:
        if np.linalg.norm(point - xy) >= lookahead:
            target = point
            break
    delta = target - xy
    distance = float(np.linalg.norm(delta))
    if distance <= 1e-12:
        return 0.0, 0.0, idx, target
    alpha = float(wrap(math.atan2(delta[1], delta[0]) - pose[2]))
    if abs(alpha) > math.pi / 2:
        return 0.0, math.copysign(w_max, alpha), idx, target
    v = v_ref
    w = 2 * v * math.sin(alpha) / distance
    if abs(w) > w_max:
        scale = w_max / abs(w)
        v *= scale
        w *= scale
    return v, w, idx, target
    # END TODO 6


# ============================================================================ TODO 7 · closed loop
def navigate(world, path, lookahead: float = 0.6, v_ref: float = 0.6, max_time: float = 60.0, goal_tol: float = 0.15,
             start_pose=None):
    """Follow ``path`` with ``pure_pursuit`` on the simulated robot until one of:

    * ``"goal"``: the robot centre is within ``goal_tol`` of the last path point,
    * ``"collision"``: ``world.collides(xy)`` after a step (stop there),
    * ``"timeout"``: ``max_time`` seconds elapsed.

    Steps: resample the path every 0.05 m; state ``[x, y, yaw, v, w]`` starts at ``start_pose`` (default
    ``world.start``) at rest; each step call ``pure_pursuit`` then ``unicycle_step`` from ``world.py`` (time step ``DT``).
    Within ``lookahead`` of the goal, scale ``v_ref`` by ``distance / lookahead`` (but at least 0.1 m/s) so the
    robot does not overshoot.

    Returns:
        ``{"status": str, "time": float, "traj": (T+1, 5) array of states including the start}``.
    """
    # BEGIN TODO 7
    points = resample(path, 0.05)
    pose = world.start if start_pose is None else start_pose
    state = np.zeros(5, dtype=float)
    state[:3] = np.asarray(pose, dtype=float)[:3]
    trajectory = [state.copy()]
    idx = 0
    # Complete DT steps only; nextafter corrects rounding at integral step counts.
    max_steps = math.floor(math.nextafter(max_time / DT, math.inf))
    for iteration in range(max_steps + 1):
        distance = float(np.linalg.norm(state[:2] - points[-1]))
        if distance <= goal_tol:
            return {"status": "goal", "time": iteration * DT, "traj": np.asarray(trajectory)}
        if iteration == max_steps:
            return {"status": "timeout", "time": iteration * DT, "traj": np.asarray(trajectory)}
        speed = max(0.1, v_ref * distance / lookahead) if distance < lookahead else v_ref
        v, w, idx, _ = pure_pursuit(state[:3], points, idx, lookahead, v_ref=speed)
        state = unicycle_step(state, v, w, DT)
        trajectory.append(state.copy())
        if world.collides(state[:2]):
            return {"status": "collision", "time": (iteration + 1) * DT,
                    "traj": np.asarray(trajectory)}
    # END TODO 7


# ============================================================================ Bonus · plan on your own map
def navigate_replan(world, lookahead: float = 0.6, v_ref: float = 0.6, res: float = 0.05,
                    inflate: float = ROBOT_RADIUS + 0.05, noise_std: float = 0.0, replan_every: float = 1.0,
                    max_time: float = 90.0, goal_tol: float = 0.15, seed: int = 0, n_beams: int = 180):
    """Drive from ``world.start`` to ``world.goal`` WITHOUT the prior map: the robot starts with an empty grid
    (unknown = free), scans with ``lidar_scan(world, pose, n_beams, noise_std=noise_std, rng=...)``, adds the hits
    with your ``scan_to_grid``, plans with your ``astar`` on the inflated grid and follows with ``pure_pursuit``.
    Every ``replan_every`` seconds it scans again and replans from where it is. If the robot's own cell or the goal
    cell becomes blocked in the inflated grid, clear a disc of ``inflate`` around it before planning.

    Returns:
        ``{"status": "goal"|"collision"|"timeout"|"no_path", "time", "traj", "n_replans", "map_hits": int}``.
    """
    # BEGIN BONUS
    raise NotImplementedError("bonus chưa làm")
    # END BONUS
