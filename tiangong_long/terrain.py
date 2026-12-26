"""LoNG Sec. IV-E, S1.4 & S5. Metres, local XY origin at tile centre, Z up.

Both physics backends and the observation grid come from the same solids. The
checked route is metadata for the time budget, never a policy input. See
TERRAIN.md for the choices left unspecified by the paper.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

FAMILIES = (
    "pyramid_up",
    "pyramid_down",
    "ledge_up",
    "ledge_down",
    "open_up",
    "open_down",
    "islands",
    "boxes",
    "steps",
    "rough_fine",
    "rough_coarse",
    "stones",
    "gaps",
    "flat",
    "barrier_v",
    "barrier_u",
    "barrier_l",
    "barrier_staggered",
    "maze",
)
# 59 regular + 5 barrier + 10 maze columns. S5 does not specify the order or
# allocation within a group. Give each regular family four copies, plus extras.
COLUMNS = (
    FAMILIES[:14] * 4
    + ("islands", "rough_coarse", "flat")
    + FAMILIES[14:18]
    + ("barrier_u",)
    + ("maze",) * 10
)
TILE_SIZE = 8.0
LEVELS = 10
CLEARANCE = 0.35  # conservative footprint half-width for the route checker
_SPAWN_RADIUS = 0.23
_BOTTOM = -1.0

# A rectangular solid is represented by (cx,cy,cz,length,width,height,yaw).
_CORNERS = (
    np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        np.float32,
    )
    / 2
)
_FACES = np.array(
    [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ],
    np.int32,
)


def next_level(level, walking, reached_position, failure_or_timeout):
    """S5, after one episode. A position hit takes precedence over yaw timeout."""
    change = np.where(walking, np.where(reached_position, 1, np.where(failure_or_timeout, -1, 0)), 0)
    return np.clip(np.asarray(level) + change, 0, LEVELS - 1)


def route_length(route):
    return float(np.linalg.norm(np.diff(route, axis=0), axis=-1).sum())


def time_budget(start, goal, route, kind="ordinary"):
    """S1.4 & S5. A 1 rad/s allowance for each end turn is a local choice."""
    delta = np.diff(route, axis=0)
    headings = np.arctan2(delta[:, 1], delta[:, 0])
    turns = np.array([start[3] - headings[0], goal[3] - headings[-1]])
    allowance = np.abs((turns + np.pi) % (2 * np.pi) - np.pi).sum()
    distance = (
        route_length(route) if kind in ("maze", "barrier") else np.linalg.norm(goal[:2] - start[:2])
    )
    factor = 1.5 if kind == "barrier" else 2.5
    if kind in ("maze", "barrier"):
        allowance += 1.0  # settling
    return float(min(60 if kind == "maze" else 40, max(8.0, factor * distance / 0.8) + allowance))


def _clear(segments, hazards, margin=CLEARANCE):
    """Vectorised slab test in each rectangle's coordinates, including pits.

    segments: [S,2,2], hazards: [H,5] centre XY, full length/width, yaw.
    Inflating by a square rather than a disk errs on the conservative side.
    """
    if not len(hazards):
        return np.ones(len(segments), bool)
    xy = np.asarray(segments, float)[:, None, :, :] - hazards[None, :, None, :2]
    c, s = np.cos(hazards[:, 4])[None, :, None], np.sin(hazards[:, 4])[None, :, None]
    x, y = xy[..., 0], xy[..., 1]
    p = np.stack((x * c + y * s, y * c - x * s), -1)
    a, d = p[:, :, 0], p[:, :, 1] - p[:, :, 0]
    half = hazards[None, :, 2:4] / 2 + margin
    parallel = np.abs(d) < 1e-10
    d = np.where(parallel, 1.0, d)
    t0, t1 = (-half - a) / d, (half - a) / d
    enter = np.where(parallel, -np.inf, np.minimum(t0, t1)).max(-1)
    leave = np.where(parallel, np.inf, np.maximum(t0, t1)).min(-1)
    outside = (parallel & (np.abs(a) > half)).any(-1)
    hit = ~outside & (enter <= 1) & (leave >= 0) & (enter <= leave)
    return ~hit.any(axis=1)


def _raster(boxes, hazards, n):
    """Top envelope for map queries. Open rails keep their voids in the meshes."""
    coords = (np.arange(n) + 0.5) * TILE_SIZE / n - 4
    height = np.full((n, n), _BOTTOM, np.float32)
    blocked = np.zeros((n, n), bool)
    for x, y, z, length, width, h, yaw in boxes:
        if abs(yaw) < 1e-9:
            i, j = coords.searchsorted((x - length / 2 - 1e-7, x + length / 2 - 1e-7))
            k, row_end = coords.searchsorted((y - width / 2 - 1e-7, y + width / 2 - 1e-7))
            patch = height[k:row_end, i:j]
            np.maximum(patch, z + h / 2, out=patch)
        else:
            mask = _footprint(coords, x, y, length, width, yaw)
            height[mask] = np.maximum(height[mask], z + h / 2)
    for rect in hazards:
        blocked |= _footprint(coords, *rect)
    return height, blocked


def _footprint(coords, x, y, length, width, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = coords[None, :] - x, coords[:, None] - y
    return (np.abs(dx * c + dy * s) <= length / 2) & (np.abs(dy * c - dx * s) <= width / 2)


def _pairs(route):
    return np.stack((route[:-1], route[1:]), 1)


def _detour(pair, hazards):
    """Try one or two corners of an inflated obstacle for a cluttered tile.

    Ordinary tiles retain their straight-line budget even on a detour. This
    avoids teaching on only the subset of goals with perfect line of sight.
    """
    start, goal = pair
    options = []
    corners = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    for x, y, length, width, yaw in hazards:
        c, s = math.cos(yaw), math.sin(yaw)
        pts = corners * (np.array([length, width]) / 2 + CLEARANCE + 0.08)
        pts = pts @ np.array([[c, s], [-s, c]]) + [x, y]
        options.extend([[a, b] for a, b in zip(pts, np.roll(pts, -1, axis=0))])
        options.extend([[a, b] for a, b in zip(pts, np.roll(pts, 1, axis=0))])
        options.extend([[a, a] for a in pts])
    if not options:
        return None
    via = np.array(options)
    via = via[(np.abs(via) < 4 - CLEARANCE).all(axis=(1, 2))]
    if len(via) == 0:
        return None
    routes = np.empty((len(via), 4, 2))
    routes[:, 0], routes[:, 3], routes[:, 1:3] = start, goal, via
    segments = np.stack((routes[:, :-1], routes[:, 1:]), 2)
    free = _clear(segments.reshape(-1, 2, 2), hazards).reshape(-1, 3).all(-1)
    if not free.any():
        return None
    choices = routes[free]
    shortest = np.linalg.norm(np.diff(choices, axis=1), axis=2).sum(axis=1).argmin()
    p = choices[shortest]
    return p[[0, 1, 3]] if np.array_equal(p[1], p[2]) else p


@dataclass
class Tile:
    family: str
    level: int
    resolution: float
    height: np.ndarray
    blocked: np.ndarray
    _solids: np.ndarray = field(repr=False)
    _hazards: np.ndarray = field(repr=False)
    _routes: list = field(repr=False)
    _kind: str
    start: np.ndarray = field(init=False)
    goal: np.ndarray = field(init=False)
    route: np.ndarray = field(init=False)
    budget_s: float = field(init=False)

    @property
    def kind(self):
        return self._kind

    def boxes(self):
        """[N,7] float32, (x,y,z, full length,width,height, yaw radians)."""
        return self._solids.copy()

    def mesh(self):
        """Closed, outward-facing solids, including real gaps under the rails."""
        b = self._solids
        verts = _CORNERS[None] * b[:, None, 3:6]
        c, s = np.cos(b[:, 6:7]), np.sin(b[:, 6:7])
        x, y = verts[:, :, 0], verts[:, :, 1]
        verts[:, :, 0], verts[:, :, 1] = x * c - y * s, x * s + y * c
        verts += b[:, None, :3]
        faces = _FACES[None] + 8 * np.arange(len(b), dtype=np.int32)[:, None, None]
        return verts.reshape(-1, 3), faces.reshape(-1, 3)

    def route_clear(self, route, margin=CLEARANCE):
        """XY obstacle test, not a claim of dynamically feasible foot placement."""
        route = np.asarray(route)
        return bool(
            (np.abs(route) <= 4 - margin).all() and _clear(_pairs(route), self._hazards, margin).all()
        )

    def _surface(self, xy):
        """Exact top Z at point(s), independent of observation resolution."""
        b = self._solids
        x = xy[..., 0, None] - b[:, 0]
        y = xy[..., 1, None] - b[:, 1]
        c, s = np.cos(b[:, 6]), np.sin(b[:, 6])
        inside = (np.abs(x * c + y * s) <= b[:, 3] / 2 + 1e-6) & (
            np.abs(y * c - x * s) <= b[:, 4] / 2 + 1e-6
        )
        return np.where(inside, b[:, 2] + b[:, 5] / 2, _BOTTOM).max(axis=-1)

    def sample(self, seed):
        """A walking episode on existing geometry. No route waypoints go to PPO."""
        rng = np.random.default_rng(seed)
        if self.kind == "maze":
            # Pick distance first so the many short routes cannot dominate.
            pool = self._routes[rng.integers(len(self._routes))]
            route = pool[rng.integers(len(pool))].copy()
        elif self.family == "pillar":
            route = self._routes[0].copy()
            route[[0, -1], 0] *= rng.uniform(0.72, 1.24, 2)
            route[[0, -1], 1] = rng.uniform(-0.65, 0.65, 2)
            route[1:3, 1] *= rng.choice([-1, 1])
            if rng.random() < 0.5:
                route = route[::-1]
        elif self.kind == "barrier":
            route = self._routes[0].copy()
            jitter = rng.uniform(-0.14, 0.14, (2, 2))
            route[[0, -1]] += jitter
            if not self.route_clear(route):
                route = self._routes[0].copy()
        else:
            route = self._regular_route(rng)
        route = np.array(route, dtype=np.float32)
        if not self.route_clear(route):
            raise RuntimeError(f"Blocked route on {self.family} level {self.level}")
        z = self._surface(route[[0, -1]])
        start, goal = np.column_stack((route[[0, -1]], z, rng.uniform(-np.pi, np.pi, 2))).astype(
            np.float32
        )
        if self.family == "pillar":
            goal[3] = np.arctan2(*(goal[:2] - start[:2])[::-1])
        return start, goal, route, time_budget(start, goal, route, self.kind)

    def _regular_route(self, rng):
        # A batch of proposals is cheaper than one call to the checker per attempt.
        f = self.family
        for _ in range(12):
            n = 64
            if f.startswith(("ledge", "open")) or f == "islands":
                starts = rng.uniform((-3.6, -3.6), (-2.4, 3.6), (n, 2))
                ends = rng.uniform((2.4, -3.6), (3.6, 3.6), (n, 2))
                if f == "islands":
                    starts[:, 1] *= 0.3
                    ends[:, 1] *= 0.3
                if f.endswith("down"):
                    starts, ends = ends, starts
            elif f.startswith("pyramid") or f in ("stones", "gaps"):
                starts = rng.uniform(-0.67, 0.67, (n, 2))
                ends = rng.uniform(-3.6, 3.6, (n, 2))
                axis = rng.integers(2, size=n)
                ends[np.arange(n), axis] = rng.choice([-1, 1], n) * rng.uniform(3.37, 3.6, n)
                if f == "pyramid_up" or (f in ("stones", "gaps") and rng.random() < 0.5):
                    starts, ends = ends, starts
            else:
                # Uniform straight-line proposal 0.5..10m, conditioned on an
                # admissible angle in this bounded tile and a clear corridor.
                d = rng.uniform(0.5, 10.0, n)
                theta = rng.uniform(-np.pi, np.pi, n)
                offset = np.column_stack((np.cos(theta), np.sin(theta))) * d[:, None]
                bound = 3.60 - np.abs(offset) / 2
                ok = (bound >= 0).all(-1)
                mid = rng.uniform(-1, 1, bound[ok].shape) * bound[ok]
                starts, ends = mid - offset[ok] / 2, mid + offset[ok] / 2
            candidates = np.stack((starts, ends), 1)
            candidates = candidates[np.linalg.norm(ends - starts, axis=1) <= 10.0]
            direct = _clear(candidates, self._hazards)
            for i, pair in enumerate(candidates):
                if not direct[i] and (
                    i > 2 or not _clear(np.repeat(pair[:, None], 2, axis=1), self._hazards).all()
                ):
                    continue
                xy = pair[0] + np.array([[0.0, 0.0], [-1, -1], [-1, 1], [1, -1], [1, 1]]) * _SPAWN_RADIUS
                heights = self._surface(xy)
                if np.ptp(heights) <= 0.055:
                    if direct[i]:
                        return pair
                    route = _detour(pair, self._hazards)
                    if route is not None:
                        return route
        # All extra hazards were placed away from this guaranteed passage.
        return self._routes[0].copy()


class _Builder:
    def __init__(self, family, level, rng):
        self.family = family
        self.level = level
        self.t = level / (LEVELS - 1)
        self.rng = rng
        self.solids = []
        self.hazards = []
        self.routes = []
        self.kind = "ordinary"

    def box(self, x, y, length, width, top, bottom=_BOTTOM, yaw=0.0):
        self.solids.append((x, y, (bottom + top) / 2, length, width, top - bottom, yaw))

    def wall(self, a, b, rail=False, height=1.55, thickness=0.12, bottom=-0.05):
        delta = np.subtract(b, a)
        length, yaw = np.linalg.norm(delta), math.atan2(delta[1], delta[0])
        x, y = (np.array(a) + b) / 2
        self.hazards.append((x, y, length, thickness, yaw))
        if rail:
            for px, py in (a, b):
                self.box(px, py, 0.08, 0.08, height, bottom)
            for h in (0.66 * height, height):
                self.box(x, y, length, 0.065, h, h - 0.065, yaw)
        else:
            self.box(x, y, length, thickness, height, bottom, yaw)

    def floor(self, pits):
        """Partition a flat floor exactly around rectangular pits without overlap."""
        rects = [(-4.0, -4.0, 4.0, 4.0)]
        for x, y, box_length, w in pits:
            x0, y0, x1, y1 = x - box_length / 2, y - w / 2, x + box_length / 2, y + w / 2
            out = []
            for a, b, c, d in rects:
                i, j, k, m = max(a, x0), max(b, y0), min(c, x1), min(d, y1)
                if i >= k or j >= m:
                    out.append((a, b, c, d))
                    continue
                out.extend(
                    r
                    for r in [(a, b, i, d), (k, b, c, d), (i, b, k, j), (i, m, k, d)]
                    if r[2] - r[0] > 1e-5 and r[3] - r[1] > 1e-5
                )
            rects = out
        for a, b, c, d in rects:
            self.box((a + c) / 2, (b + d) / 2, c - a, d - b, 0.0, -0.75)
        if pits:
            self.box(0, 0, 8, 8, -0.75)

    def ring(self, outer, inner, top):
        """Square annulus with half-widths outer and inner."""
        d = outer - inner
        for sign in (-1, 1):
            x = sign * (outer + inner) / 2
            self.box(x, 0.0, d, 2 * outer, top)
            self.box(0.0, x, 2 * inner, d, top)

    def barrier(self, shape):
        """Canonical paths follow Fig. 5(c). Verify the shortcut is blocked."""
        self.kind = "barrier"
        left, right = -1.25, 1.08
        h = 1.10 + 0.82 * self.t + self.rng.uniform(-0.08, 0.08)
        start, goal = [-1.20, 0.0], [2.95, 0.0]
        a, b, c, d = [left, h], [right, h], [right, -h], [left, -h]
        exit_x = left - 0.76
        if shape == "barrier_staggered":
            self.wall((-0.72, -h), (-0.72, h + 0.68))
            self.wall((0.72, -h - 0.68), (0.72, h))
            route = [
                [-3.0, 0.0],
                [-3.0, -h - 0.67],
                [0.0, -h - 0.67],
                [0.0, h + 0.67],
                [2.95, h + 0.67],
                goal,
            ]
        else:
            if shape == "barrier_v":
                self.wall(a, [right, 0.0])
                self.wall(d, [right, 0.0])
            else:
                self.wall(b, c)
                self.wall(c, d)
                if shape == "barrier_u":
                    self.wall(a, b)
            route = [start, [exit_x, 0.0], [exit_x, h + 0.75], [2.26, h + 0.75], goal]
            if shape == "barrier_l":
                route = [start, [left, h + 0.75], [2.26, h + 0.75], goal]
        route = np.array(route, float)
        if _clear(route[[0, -1]][None], np.array(self.hazards), 0.0)[0]:
            raise RuntimeError("Barrier shortcut was not blocked")
        self.routes = [route]

    def maze(self, flat_only=False):
        """Randomised Kruskal tree, then reopen loops on the easier rows.

        A 4x4 cell graph lets us precompute all shortest checked routes once.
        """
        self.kind = "maze"
        rng = self.rng
        coords = np.array([(x, y) for y in (-3, -1, 1, 3) for x in (-3, -1, 1, 3)], float)
        edges = [
            (i, j)
            for i in range(16)
            for j in range(i + 1, 16)
            if np.abs(coords[i] - coords[j]).sum() == 2
        ]
        graph = [[] for _ in coords]
        groups = np.arange(16)
        closed = []
        rng.shuffle(edges)
        for i, j in edges:
            if groups[i] != groups[j]:
                groups[groups == groups[j]] = groups[i]
                graph[i].append(j)
                graph[j].append(i)
            else:
                closed.append((i, j))
        rng.shuffle(closed)
        # Reopen 6 of the 9 spare edges on row 0, none by row 4.
        reopened = (6, 4, 2, 1, 0)[min(self.level, 4)]
        if flat_only:
            reopened = 7 - (self.level * 5 // 9)
        for k, (i, j) in enumerate(closed):
            if k < reopened:
                graph[i].append(j)
                graph[j].append(i)
                continue
            p = (coords[i] + coords[j]) / 2
            normal = (coords[j] - coords[i])[::-1] / 2
            self.wall(p - normal * 0.96, p + normal * 0.96, rail=rng.random() < 1 / 3)
        for a in (-3.93, 3.93):
            self.wall((a, -3.94), (a, 3.94))
            self.wall((-3.94, a), (3.94, a))
        low, high = [(1, 2), (1, 3), (2, 4), (1, 7), (1, 8)][min(self.level, 4)]
        if flat_only:
            low, high = 1 + self.level // 5, 2 + self.level // 3
        pools = {d: [] for d in range(low, high + 1)}
        for start in range(16):
            queue = deque([[start]])
            seen = {start}
            while queue:
                path = queue.popleft()
                steps = len(path) - 1
                if steps >= low:
                    pools[steps].append(coords[path])
                if steps < high:
                    for nbr in graph[path[-1]]:
                        if nbr not in seen:
                            seen.add(nbr)
                            queue.append(path + [nbr])
        self.routes = [p for p in pools.values() if p]
        if flat_only:
            return
        # Corner hazards keep the centre lines of *all* open edges free.
        pits = []
        for i, cell in enumerate(rng.permutation(coords)[: 2 + self.level]):
            x, y = cell + rng.choice([-1, 1], 2) * 0.57
            if i % 3 == 0:
                self.box(x, y, 0.26, 0.26, 1.7, 0.0)
                self.hazards.append((x, y, 0.26, 0.26, 0.0))
            elif i % 3 == 1:
                pits.append((x, y, 0.38, 0.38))
                self.hazards.append((x, y, 0.38, 0.38, 0.0))
            else:
                # Avoid aligning a discontinuity exactly with a 5 cm map
                # sample centre (the box ray and raster could pick either side).
                self.patch(cell[0], cell[1], 1.44, 6, 0.04 + 0.08 * self.t)
        self.floor(pits)

    def patch(self, x, y, size, count, amplitude):
        w = size / count
        heights = self.rng.uniform(0.0, amplitude, (count, count))
        for i, j in np.ndindex(heights.shape):
            cx, cy = (i + 0.5) * w - size / 2 + x, (j + 0.5) * w - size / 2 + y
            # Reserve a small spawn patch on the rough-terrain family.
            z = amplitude / 2 if abs(cx) < 0.3 and abs(cy) < 0.3 else heights[i, j]
            self.box(cx, cy, w, w, z, -0.03)

    def base(self):
        f, t, rng = self.family, self.t, self.rng
        self.routes = [np.array([[0.0, 0.0], [3.5, 0.0]])]
        if f.startswith("pyramid"):
            rise = 0.035 + 0.265 * t
            self.ring(4.0, 3.05, 0.0)
            for i in range(1, 6):
                self.ring(3.05 - 0.35 * (i - 1), 3.05 - 0.35 * i, i * rise)
            self.box(0, 0, 2.6, 2.6, 6 * rise)
            if f.endswith("up"):
                self.routes[0] = self.routes[0][::-1]
        elif f.startswith(("ledge", "open")):
            opened = f.startswith("open")
            rise = 0.035 + (0.165 if opened else 0.265) * t
            self.box(-3.0, 0.0, 2.0, 8.0, 0.0)
            for i in range(10):
                z = (i + 1) * rise
                bottom = z - 0.03 if opened else _BOTTOM
                if f == "open_up" and i == 0:
                    bottom = _BOTTOM  # Extend the first riser to -1 m, like ledge_up.
                self.box(-1.8 + i * 0.4, 0.0, 0.4, 8.0, z, bottom)
            self.box(3.0, 0.0, 2.0, 8.0, rise * 11)
            if opened:
                self.box(0.0, 0.0, 4.0, 8.0, -0.7)
            self.routes = [np.array([[-3.5, 0.0], [3.5, 0.0]])]
            if f.endswith("down"):
                self.routes[0] = self.routes[0][::-1]
        elif f == "islands":
            rise = 0.04 + 0.18 * t
            for i in range(-4, 5):
                self.box(i * 0.4, 0.0, 0.4, 2.0, (5 - abs(i)) * rise, 0.0)
            self.routes = [np.array([[-3.35, 0.0], [3.35, 0.0]])]
        elif f == "gaps":
            gap = 0.14 + 0.16 * t
            self.box(0, 0, 8, 8, -0.7)
            self.box(0, 0, 2, 2, 0.0, -0.7)
            for i in range(3):
                self.ring(1.7 + 0.7 * i, 1.0 + 0.7 * i + gap, 0.0)
            self.ring(4.0, 3.1, 0.0)
        elif f == "stones":
            width = 0.40 - 0.10 * t
            gap = 0.05 + 0.09 * t
            pitch = width + gap
            # Snap both platforms to the stone grid. Keep a full spawn footprint
            # at the innermost allowed outer start and the furthest centre start.
            inner_cells = math.ceil((2 * (0.67 + _SPAWN_RADIUS) + gap) / pitch - 1e-9)
            limit = 2 * (3.37 - _SPAWN_RADIUS) - gap
            rows = math.floor((limit / pitch - inner_cells) / 2 + 1e-9)
            cells = inner_cells + 2 * rows
            inner = (inner_cells * pitch - gap) / 2
            outer = (cells * pitch + gap) / 2
            self.box(0, 0, 8, 8, -0.7)
            self.box(0, 0, 2 * inner, 2 * inner, 0.0, -0.7)
            self.ring(4.0, outer, 0.0)
            for i, j in np.ndindex((cells, cells)):
                x, y = (i + 0.5 - cells / 2) * pitch, (j + 0.5 - cells / 2) * pitch
                if not (rows <= i < cells - rows and rows <= j < cells - rows):
                    self.box(x, y, width, width, rng.uniform(-0.035, 0.035) * t, -0.7)
        elif f.startswith("rough"):
            self.patch(0.0, 0.0, 8.0, 40 if f == "rough_fine" else 20, 0.02 + 0.105 * t)
        elif f == "steps":
            self.patch(0.0, 0.0, 8.0, 14, 0.04 + 0.155 * t)
        elif f == "boxes":
            self.box(0.0, 0.0, 8.0, 8.0, 0.0)
            for _ in range(135):
                box_length, w = rng.uniform(0.23, 0.85, 2)
                x, y = rng.uniform(-3.5, 3.5, 2)
                if abs(x) > box_length / 2 + 0.38 or abs(y) > w / 2 + 0.38:
                    self.box(x, y, box_length, w, rng.uniform(0.01, 0.035 + 0.145 * t), 0.0)

    def overlays(self):
        rng, f = self.rng, self.family
        has_floor = f in ("flat", "islands") or f.startswith("barrier_")
        hard = self.level >= 4
        pits = []

        def position(box_length, w):
            # Reject hazards before placement, never cut the reserved route.
            for _ in range(64):
                x, y = rng.uniform(
                    (-3.9 + box_length / 2, -3.9 + w / 2), (3.9 - box_length / 2, 3.9 - w / 2)
                )
                if f == "islands" and abs(x) < 1.9 + box_length / 2 and abs(y) < 1.1 + w / 2:
                    continue
                h = np.array([[x, y, box_length, w, 0.0]])
                if not _clear(_pairs(self.routes[0]), h, 0.62).all():
                    continue
                if (
                    self.hazards
                    and not _clear(
                        np.array([[[x, y], [x, y]]]),
                        np.array(self.hazards),
                        max(box_length, w) / 2 + 0.1,
                    )[0]
                ):
                    continue
                return x, y
            return None

        if f == "flat" or (has_floor and hard):
            for _ in range(rng.integers(1, 4)):
                box_length, w = rng.uniform(0.74, 1.36, 2)
                pos = position(box_length, w)
                if pos:
                    pits.append((*pos, box_length, w))
                    self.hazards.append((*pos, box_length, w, 0.0))
        if has_floor:
            self.floor(pits)
        if f.startswith("barrier_") and not hard:
            return
        # Nominally 1..3 pillars/poles and 0..2 walls (1 in 3 open).
        base = 0.0 if has_floor else -0.10
        top = 1.75
        if f.startswith(("pyramid", "open", "ledge")):
            top += max(z + h / 2 for _, _, z, _, _, h, _ in self.solids)
        for _ in range(rng.integers(1, 4)):
            w = rng.choice([0.075, 0.32, 0.42])
            pos = position(w, w)
            if pos:
                self.box(*pos, w, w, top, base)
                self.hazards.append((*pos, w, w, 0.0))
        for _ in range(rng.integers(0, 3)):
            width = rng.uniform(0.72, 2.8 if f == "flat" else 1.65)
            box_length, w = (width, 0.12) if rng.random() < 0.5 else (0.12, width)
            pos = position(box_length, w)
            if pos:
                dx, dy = (0.5 * box_length, 0.0) if box_length > w else (0.0, 0.5 * w)
                x, y = pos
                self.wall((x - dx, y - dy), (x + dx, y + dy), rng.random() < 1 / 3, top, bottom=base)


def make_tile(family: str, level: int, seed: int, resolution: float = 0.05, *, clear_flat=False) -> Tile:
    """Build one reproducible 8x8m tile, row 0 (easiest) .. 9 (hardest)."""
    if family not in (*FAMILIES, "pillar"):
        raise ValueError(f"Unknown LoNG family {family!r}, expected one of {FAMILIES}")
    if not isinstance(level, (int, np.integer)) or not 0 <= level < LEVELS:
        raise ValueError("level must be an integer in [0,9]")
    if not 0.005 <= resolution <= 0.25 or abs(8 / resolution - round(8 / resolution)) > 1e-6:
        raise ValueError("resolution must divide 8 m and be between 0.005 m and 0.25 m")
    rng = np.random.default_rng(seed)
    b = _Builder(family, level, rng)
    if clear_flat:
        if family != "flat":
            raise ValueError("clear_flat requires flat terrain")
        b.floor([])
    elif family == "pillar":
        # Separate practice course, outside the original 74 columns.
        b.floor([])
        b.wall([-0.2, 0.0], [0.2, 0.0], height=1.6, thickness=0.4, bottom=0.0)
        b.kind = "barrier"
        b.routes = [np.array([[-2.5, 0.0], [-0.85, 0.9], [0.85, 0.9], [2.5, 0.0]])]
    elif family == "maze":
        b.maze()
    else:
        b.base()
        if family.startswith("barrier_"):
            b.barrier(family)
        elif family == "rough_coarse" and level >= 4 and rng.random() < 0.18:
            b.barrier(rng.choice(FAMILIES[14:18]))
        if family not in ("gaps", "stones"):
            b.overlays()
    boxes = np.array(b.solids, np.float32)
    hazards = np.array(b.hazards, float).reshape(-1, 5)
    height, blocked = _raster(b.solids, hazards, round(8 / resolution))
    tile = Tile(family, int(level), resolution, height, blocked, boxes, hazards, b.routes, b.kind)
    tile.start, tile.goal, tile.route, tile.budget_s = tile.sample(seed)
    return tile
