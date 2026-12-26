"""Flat U/V recovery. No change to obstacles on uneven ground."""

import numpy as np

from .complex_mix import ESCAPE_COMPLEX, REBALANCED_COUNTS, rebalance_escape
from .flat_mix import mixed_tile
from .terrain import time_budget

CLASSIC = (12, 13, 16, 17)
INSIDE = (2, 6)
OUTSIDE = (5, 10)
NEW = CLASSIC + INSIDE + OUTSIDE
changes = {
    2: 48,
    5: 32,
    6: 32,
    10: 32,
    12: 48,
    13: 48,
    16: 56,
    17: 56,
    20: 20,
    22: 20,
    21: 48,
    23: 48,
    30: 40,
    31: 40,
    39: 48,
    40: 48,
    41: 48,
    42: 48,
}
COUNTS = tuple(changes.get(i, n) for i, n in enumerate(REBALANCED_COUNTS))
assert sum(COUNTS) == 2048 and len(COUNTS) == len(ESCAPE_COMPLEX)


def migrate(saved):
    import torch

    cols, source = rebalance_escape(saved, COUNTS)
    old = saved["terrain_columns"].cpu()
    reset = torch.isin(cols, torch.tensor(NEW))
    assert reset.sum() == 352 and torch.equal(cols[~reset], old[~reset])
    assert torch.equal(source[~reset], torch.arange(2048)[~reset])
    if saved.get("phase_a"):
        assert torch.equal(cols, old)
        reset.zero_()
    elif saved["iteration"] != 12400 or old.bincount().tolist() != list(REBALANCED_COUNTS):
        raise ValueError("Unexpected phase A source")
    return cols, source, reset


def recovery_tile(family, level, uid, col):
    assert col in NEW and family == ESCAPE_COMPLEX[col]
    t = mixed_tile(family, level, uid)
    t.mouth_x, t.depth = -1.25, 2.33
    t.half_width = h = float(abs(t._hazards[:, 1]).max()) * (2 if family == "barrier_v" else 1)
    if col in CLASSIC:
        return t

    def sample(seed):
        rng = np.random.default_rng(seed)
        w = level / 9
        side = 1 if seed % 2 else -1
        outside = col in OUTSIDE
        if outside:
            x = t.mouth_x - rng.uniform(0.5, 2.0)
            y = rng.uniform(-0.25, 0.25)
            yaw = np.deg2rad(rng.uniform(-20, 20))
        else:
            upper = 1.55 if family == "barrier_v" else 1.89
            x = t.mouth_x + rng.uniform(0.3 + 1.2 * w, 0.6 + (upper - 0.6) * w)
            y = rng.uniform(-0.04, 0.04)
            yaw = np.deg2rad(rng.uniform(-30, 30))
        gx, gy = 2.95, side * h * (1 - w)
        flank = side * (h + 0.75)
        corner = min(x, t.mouth_x - 0.8) if outside else t.mouth_x - 0.8
        path = [[x, y]]
        if not outside:
            path.append([corner, 0.0])
        path.extend([[corner, flank], [2.26, flank], [gx, gy]])
        route = np.array(path, np.float32)
        if not t.route_clear(route):
            raise ValueError((family, level, seed, path))
        start = np.array([x, y, 0.0, yaw], np.float32)
        goal = np.array([gx, gy, 0.0, np.arctan2(gy - y, gx - x)], np.float32)
        return start, goal, route, time_budget(start, goal, route, t.kind)

    t.sample = sample
    t.start, t.goal, t.route, t.budget_s = sample(uid * 1000)
    return t
