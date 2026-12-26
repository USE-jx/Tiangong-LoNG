"""U/V escape curriculum. The route is only used to set the time budget."""

from dataclasses import dataclass

import numpy as np

from .terrain import LEVELS, Tile, _Builder, _raster, time_budget

_DEPTH = (1.2, 1.4, 1.5, 1.7, 1.9, 2.1, 2.3, 2.5, 2.8, 3.0)
_INSIDE = (0.3, 0.4, 0.5, 0.7, 0.9, 1.1, 1.2, 1.5, 1.8, 2.2)
_FROM_EXIT = (
    (0, 20),
    (0, 30),
    (0, 45),
    (0, 60),
    (0, 60),
    (0, 90),
    (45, 120),
    (90, 150),
    (120, 180),
    (150, 180),
)
_V_ANGLE = (120, 112, 106, 100, 91, 83, 75, 67, 60, 52, 45)


@dataclass
class EscapeTile(Tile):
    mouth_x: float
    half_width: float
    depth: float

    def sample(self, seed):
        # The atlas uses uid*1000 + slot. Each block of twelve has six left
        # and six right goals. L6+ has five curriculum, five approach, two
        # random-heading interior episodes. Alternate the unpaired two by map.
        slot = seed % 1000 % 12
        rng = np.random.default_rng(seed // 2)
        level, mouth, h = self.level, self.mouth_x, self.half_width
        back = mouth + self.depth
        side = 1 if (slot + seed // 1000) % 2 else -1
        outside = level >= 6 and slot in (2, 3, 8, 9, 11)
        offset = -rng.uniform(1.1, 1.4) if outside else _INSIDE[level]
        x, y = mouth + offset, side * rng.uniform(-0.06, 0.06)

        if level < 2:
            # Walk through the mouth, first straight and then at an angle.
            gx = mouth - rng.uniform(0.95, 1.20)
            gy = side * rng.uniform(*((0.0, 0.18) if level == 0 else (0.55, 0.9)))
            path = [[x, y], [gx, gy]]
        else:
            # An exterior approach can bypass the trap without entering it.
            # Interior starts must first leave through the open (-x) end.
            corner = x if outside else mouth - 0.80
            flank = side * (h + 0.80)
            path = [[x, y]]
            if not outside:
                path.append([corner, 0.0])
            path.append([corner, flank])
            if level < 6:
                gx = back + 0.18 if level == 5 else mouth + (0.0, 0.2, 0.7)[level - 2] * self.depth
                gy = flank
            else:
                path.append([back + 0.80, flank])
                gx = back + rng.uniform(1.05, 1.25)
                gy = side * h * (1.0, 0.60, 0.25, 0.0)[level - 6]
            path.append([gx, gy])

        bearing = np.arctan2(gy - y, gx - x)
        if outside:
            yaw = bearing + side * np.deg2rad(rng.uniform(-15, 15))
        elif level >= 6 and slot in (4, 5):
            yaw = side * rng.uniform(-np.pi, np.pi)
        else:
            yaw = side * (np.pi - np.deg2rad(rng.uniform(*_FROM_EXIT[level])))
        route = np.asarray(path, np.float32)
        if not self.route_clear(route):
            raise ValueError(f"Blocked escape route on {self.family} L{level} seed {seed}")
        start = np.array([x, y, 0.0, yaw], np.float32)
        goal = np.array([gx, gy, 0.0, bearing], np.float32)
        return start, goal, route, time_budget(start, goal, route, self.kind)


def make_escape_tile(family, level, seed, *, complex_floor=False):
    """Build a left-opening trap, with room to turn even at the V apex."""
    if family not in ("barrier_u", "barrier_v"):
        raise ValueError(f"Not a U/V trap: {family}")
    if not isinstance(level, (int, np.integer)) or not 0 <= level < LEVELS:
        raise ValueError("level must be an integer in [0,9]")
    rng = np.random.default_rng(seed)
    builder = _Builder(family, level, rng)
    if not complex_floor:
        # Atlas expands the first solid on the flat columns only.
        builder.floor([])
    depth = _DEPTH[level]
    if family == "barrier_v":
        angle = rng.uniform(_V_ANGLE[level + 1], _V_ANGLE[level])
        alpha = np.deg2rad(angle / 2)
        # Perpendicular clearance from the spawn centreline to either arm
        # before deducting 6 cm wall half-thickness and 6 cm lateral jitter.
        depth = max(depth, _INSIDE[level] + 0.68 / np.sin(alpha))
        h = depth * np.tan(alpha)
    else:
        h = 1.1 + 0.82 * builder.t + rng.uniform(-0.08, 0.08)
    mouth, back = -depth / 2, depth / 2
    if family == "barrier_u":
        builder.wall((back, -h), (back, h))
    for sign in (-1, 1):
        builder.wall((mouth, sign * h), (back, sign * h if family == "barrier_u" else 0.0))

    # Reserve both bypasses and all approach/exit paths before adding pits or
    # poles. The existing overlay sampler checks one polyline, so backtrack
    # each route to its start before joining the next along the empty axis.
    tile = EscapeTile(
        family,
        level,
        0.05,
        None,
        None,
        None,
        np.asarray(builder.hazards),
        [],
        "barrier",
        mouth,
        h,
        depth,
    )
    routes = [tile.sample(seed * 1000 + k)[2] for k in range(12)]
    if complex_floor:
        builder.routes = [np.vstack([p for r in routes for p in (r, r[::-1])])]
        builder.overlays()
    tile._hazards = np.asarray(builder.hazards)
    tile._solids = np.asarray(builder.solids, np.float32)
    tile._routes = routes
    tile.height, tile.blocked = _raster(builder.solids, tile._hazards, 160)
    tile.start, tile.goal, tile.route, tile.budget_s = tile.sample(seed * 1000)
    return tile
