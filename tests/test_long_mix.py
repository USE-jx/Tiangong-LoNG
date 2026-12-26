from unittest import skipUnless

import numpy as np
import torch

from tiangong_long.env import LongEnv
from tiangong_long.flat_mix import MIX
from tiangong_long.robot import DEFAULT_XML


@skipUnless(DEFAULT_XML.is_file(), "requires xSIM")
def test_flat_mix():
    torch.manual_seed(42)
    e = LongEnv(40, families=MIX, levels=10, flat_near=True, forward_stage=4, turn_weight=1.0)
    a = e.atlas
    assert len(a.tiles) == 200 and a.pool.shape == (200, 12, 9)
    for t in a.tiles:
        assert t.route_clear(t.route)
        assert t.height.min() == 0 and (t.boxes()[0, 3:5] == 20).all()
        assert np.all((t.height == 0) | (t.height > 0.5))
        if t.family == "clear":
            assert not t.blocked.any()
        else:
            assert t.blocked.any()
    for lv in range(10):
        e.level.fill_(lv)
        obs = e.reset()
        assert torch.isfinite(obs["policy"]).all()
        assert (e.tid == e.col + lv * 20).all()
        dist = (e.sim.read()["xy"] - e.goal[:, :2]).norm(dim=1)[e.walking]
        assert (dist >= 1).all() and (dist <= 8).all()
    e.level.fill_(4)
    e.reset()
    e.walking[:] = True
    e.switch[:] = 0
    e.step(torch.zeros(40, 31))
    e.reward.budget_steps[:] = e.reward.goal_ticks + 1
    e.reward.arrived[:20] = True
    e.goal[20:, :2] = e.sim.read()["xy"][20:] + 2
    e.reward.arrived[20:] = False
    e.step(torch.zeros(40, 31))
    assert (e.level[:20] == 5).all() and (e.level[20:] == 3).all()
    assert "turn_progress" in e.reward.last_terms and "forward" in e.reward.last_terms
