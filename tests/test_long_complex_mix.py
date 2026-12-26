from unittest import skipUnless

import torch

from tiangong_long.complex_mix import COMPLEX, GROUPS, assign_columns, restore_levels
from tiangong_long.env import LongEnv
from tiangong_long.flat_mix import MIX
from tiangong_long.robot import DEFAULT_XML


def test_complex_allocation_and_resume():
    col = assign_columns(2048, "cpu")
    assert torch.equal(col[:512], torch.arange(512) % len(MIX))
    base = 0
    for count, group in GROUPS:
        assert ((col >= base) & (col < base + len(group))).sum() == count
        base += len(group)
    assert set(col.tolist()) == set(range(len(COMPLEX)))
    old = torch.arange(2048) % 10
    level = torch.ones_like(old)
    restore_levels(level, {"level": old}, 10)
    assert torch.equal(old[:512], level[:512]) and not level[512:].any()
    restore_levels(level, {"level": old, "complex_mix": True}, 10)
    assert torch.equal(old, level)


@skipUnless(DEFAULT_XML.is_file(), "requires xSIM")
def test_complex_physics_and_labels():
    torch.manual_seed(42)
    env = LongEnv(
        80,
        families=COMPLEX,
        levels=1,
        pools=12,
        flat_near=True,
        forward_stage=4,
        forward_weight=0.0,
        route_budget=True,
    )
    a = env.atlas
    tid = torch.tensor([0, len(MIX)])
    xy = a.offsets[tid, None, :2] + torch.tensor([[[4.2, 0.0]]])
    assert a.lookup(tid, xy).flatten().tolist() == [0.0, -1.0]
    assert set(env.col.tolist()) == set(range(len(COMPLEX)))
    for i, tile in enumerate(a.tiles):
        assert tile.route_clear(tile.route)
        assert tile.height.shape == ((400, 400) if i < len(MIX) else (160, 160))
        grid = a.h[i, 120:280, 120:280] if i >= len(MIX) else a.h[i]
        assert torch.equal(grid, torch.as_tensor(tile.height))
    obs = env.reset()
    assert torch.isfinite(obs["policy"]).all()
    radius = (env.sim.read()["xy"] - env.goal[:, :2]).norm(dim=1)[env.walking]
    assert (radius >= 1.0).all() and (radius <= 8.0).all()
    env.switch[:] = 0.0
    env.step(torch.zeros(80, 31))
    assert (env.reward.budget_steps > 0).all()
