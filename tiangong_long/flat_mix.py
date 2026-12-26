"""Level floors only. One column is 5% of the parallel environments."""

import numpy as np

from .terrain import LEVELS, Tile, _Builder, _raster, time_budget

# Reuse one of the five posts columns, preserving the other tile IDs and seeds.
MIX = (
    ("clear",) * 3
    + ("posts",) * 4
    + ("side_exit",)
    + ("walls",) * 4
    + ("barrier_v",) * 2
    + ("barrier_l",) * 2
    + ("barrier_u",) * 2
    + ("barrier_staggered", "maze")
)

DOOR_X = 1.60
WALL_DEPTH = 0.40


def door_width(level):
    return 0.70 - 0.30 * level / (LEVELS - 1)


class SideExitTile(Tile):
    """Square room with one full-height slot in the middle of the +x wall."""

    def route_clear(self, route, margin=0.172):
        # Only this tile uses the side-on envelope (34.1 cm in nominal stance).
        # The centreline is a geometric check, not an action or a waypoint reward.
        return super().route_clear(route, margin)

    def sample(self, seed):
        # Consecutive task slots are left/right mirror pairs, even with small pools.
        rng = np.random.default_rng(seed // 2)
        t = self.level / (LEVELS - 1)
        side = 1 if seed % 2 else -1
        yaw = side * (1 + rng.uniform(-1, 1) * t) * np.pi / 2
        # The default sagittal footprint extends 6 cm farther forward than its centre.
        x = 0.76 - 0.76 * t + rng.uniform(-0.04, 0.04) * (1 + 6 * t)
        y = side * (-0.06 + rng.uniform(-1, 1) * (0.015 + 0.65 * t))
        gx, gy = rng.uniform(2.75, 3.4), side * rng.uniform(-1, 1) * (0.05 + 0.95 * t)
        start = np.array([x, y, 0.0, yaw], np.float32)
        goal = np.array([gx, gy, 0.0, np.arctan2(gy - y, gx - x)], np.float32)
        route = np.array([[x, y], [1.0, 0.0], [2.2, 0.0], [gx, gy]], np.float32)
        if not self.route_clear(route):
            raise ValueError("Blocked side exit")
        return start, goal, route, time_budget(start, goal, route)


def _side_exit(b):
    # Axis-aligned boxes keep the clear width exact and the corners sealed.
    inner, outer = DOOR_X - WALL_DEPTH / 2, DOOR_X + WALL_DEPTH / 2
    half = door_width(b.level) / 2

    def wall(x, y, length, width):
        b.box(x, y, length, width, 2.1, -0.05)
        b.hazards.append((x, y, length, width, 0.0))

    wall(-DOOR_X, 0.0, WALL_DEPTH, 2 * outer)
    for sign in (-1, 1):
        wall(0.0, sign * DOOR_X, 2 * inner, WALL_DEPTH)
        wall(DOOR_X, sign * (outer + half) / 2, WALL_DEPTH, outer - half)


class FlatTile(Tile):
    def sample(self, seed):
        if self.family not in ("clear", "posts", "walls"):
            return super().sample(seed)
        rng = np.random.default_rng(seed)
        # Keep enough room on each side of the obstacle cluster to turn.
        extent = max(
            (
                abs(x) + (box_length * abs(np.cos(a)) + w * abs(np.sin(a))) / 2
                for x, y, box_length, w, a in self._hazards
            ),
            default=0.0,
        )
        half = rng.uniform(extent + 0.9, 3.55)
        y = rng.uniform(-0.42, 0.42, 2)
        route = np.array([[-half, y[0]], [-half, 2.85], [half, 2.85], [half, y[1]]], np.float32)
        if rng.random() < 0.5:
            route = route[::-1]
        if not self.route_clear(route):
            raise ValueError("No clear bypass")
        start, goal = np.column_stack(
            (route[[0, -1]], np.zeros(2), rng.uniform(-np.pi, np.pi, 2))
        ).astype(np.float32)
        return start, goal, route, max(8.0, 2.5 * np.linalg.norm(goal[:2] - start[:2]) / 0.8)


def mixed_tile(family, level, seed):
    rng = np.random.default_rng(seed)
    b = _Builder(family, level, rng)
    b.floor([])
    if family == "side_exit":
        _side_exit(b)
    elif family == "maze":
        b.maze(flat_only=True)
        b.routes = [[p for p in group if np.linalg.norm(p[0] - p[-1]) <= 7.6] for group in b.routes]
        b.routes = [group for group in b.routes if group]
    elif family.startswith("barrier_"):
        b.barrier(family)
    elif family == "posts":
        count = 1 + level // 3
        xs = np.linspace(-1.65, 1.65, count) if count > 1 else [0.0]
        for j, x in enumerate(xs):
            width = rng.choice([0.08, 0.14, 0.32, 0.44])
            x += rng.uniform(-0.18, 0.18)
            y = rng.uniform(-0.2, 0.2) if j == count // 2 else rng.uniform(-1.0, 1.0)
            b.box(x, y, width, width, 1.6, 0.0)
            b.hazards.append((x, y, width, width, 0.0))
    elif family == "walls":
        for j, x in enumerate([0.0] if level < 5 else [-0.95, 0.95]):
            x += rng.uniform(-0.28, 0.28)
            y = rng.uniform(-0.32, 0.32) + ((-1) ** j) * 0.35 * b.t
            h = rng.uniform(0.35, 0.60) + 0.90 * b.t
            b.wall((x, y - h), (x, y + h), rail=rng.random() < 1 / 3)
    elif family != "clear":
        raise ValueError(family)
    hazards = np.asarray(b.hazards, float).reshape(-1, 5)
    h, blocked = _raster(b.solids, hazards, 160)
    cls = SideExitTile if family == "side_exit" else FlatTile
    t = cls(family, level, 0.05, h, blocked, np.asarray(b.solids, np.float32), hazards, b.routes, b.kind)
    t.start, t.goal, t.route, t.budget_s = t.sample(seed * 1000 if family == "side_exit" else seed)
    return t
