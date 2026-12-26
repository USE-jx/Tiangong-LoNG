from unittest import skipUnless

import numpy as np
import torch

from tiangong_long.env import LongEnv
from tiangong_long.flat_mix import MIX
from tiangong_long.robot import DEFAULT_XML
from tiangong_long.route_budget import adjust_budget, rejoin
from tiangong_long.terrain import _clear, _pairs


@skipUnless(DEFAULT_XML.is_file(), "requires xSIM")
def test_paper_budget():
    torch.manual_seed(42)
    e = LongEnv(
        20,
        families=MIX,
        levels=10,
        flat_near=True,
        forward_stage=4,
        turn_weight=0.0,
        forward_weight=0.0,
        route_budget=True,
    )
    a = e.atlas
    ids = torch.arange(200).repeat_interleave(12)
    slots = torch.arange(12).repeat(200)
    pool = a.pool[ids, slots]
    goal = torch.cat((pool[:, 4:6] + a.offsets[ids, :2], pool[:, 7:8]), 1)
    b = adjust_budget(
        a,
        ids,
        slots,
        pool[:, :2] + a.offsets[ids, :2],
        pool[:, 3],
        goal,
        torch.full((2400,), 11.0),
        False,
    )
    assert torch.allclose(b[a.detour[ids]], pool[a.detour[ids], 8], atol=1.0e-4)
    assert (b[~a.detour[ids]] == 11.0).all()
    for tid, t in enumerate(a.tiles):
        if t.kind == "ordinary":
            continue
        for j, path in enumerate(a.routes[tid]):
            start = a.routes[tid][(j + 1) % 12][1]
            if np.linalg.norm(start - path[-1]) < 1:
                continue
            p = rejoin(t, start, path[-1])
            assert p is not None and _clear(_pairs(p), t._hazards).all()
            assert np.allclose(p[0], start) and np.allclose(p[-1], path[-1])
    e.level.fill_(9)
    e.reset()
    e.switch[e.walking] = 0
    e.step(torch.zeros(20, 31))
    assert "forward" not in e.reward.last_terms and "turn_progress" not in e.reward.last_terms
    assert {"position", "heading", "turn", "backward"} <= e.reward.last_terms.keys()
    assert (e.reward.budget_steps > 0).all()
