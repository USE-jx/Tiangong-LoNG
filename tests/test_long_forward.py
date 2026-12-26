import math
from unittest import skipUnless

import torch

from tiangong_long.env import LongEnv
from tiangong_long.forward_eval import passes
from tiangong_long.rewards import forward_rate, wrap
from tiangong_long.robot import DEFAULT_XML


def test_reward_conditions():
    s = dict(
        goal=torch.tensor([[2.0, 0.0]] * 6),
        xy=torch.zeros(6, 2),
        yaw=torch.tensor([0.0, 0.0, 0.0, math.pi, 0.0, 0.0]),
        lin_vel=torch.tensor([[0.6], [0.0], [-0.4], [0.6], [0.6], [0.6]]),
        forward_walk=torch.tensor([1, 1, 1, 1, 1, 0], dtype=torch.bool),
    )
    r = forward_rate(s, torch.tensor([2.0, 2.0, 2.0, 2.0, 0.4, 2.0]))
    assert 2.68 < r[0] < 2.69 and not r[1:].any()


@skipUnless(DEFAULT_XML.is_file(), "requires xSIM")
def test_flat_course():
    for stage in (1, 2, 3, 4):
        torch.manual_seed(44)
        e = LongEnv(16, families=["flat"], levels=1, flat_near=True, forward_stage=stage)
        e.reset()
        idx = e.walking.clone()
        for j in range(2):
            s = e.sim.read()
            delta = e.goal[idx, :2] - s["xy"][idx]
            d = delta.norm(dim=1)
            lo, hi = e.forward_range
            assert ((d >= lo) & (d <= hi)).all()
            bearing = torch.atan2(delta[:, 1], delta[:, 0])
            assert wrap(bearing - e.goal[idx, 2]).abs().max() < 1e-5
            assert wrap(bearing - s["yaw"][idx]).abs().max() <= math.radians(e.half_angle)
            e.switch[idx] = 0
            e.step(torch.zeros(16, 31))
            assert "forward" in e.reward.last_terms


def test_gate():
    a = dict(forward_rate=0.75, arrival_rate=0.60, failure_rate=0.10, by_angle={"0": 0.5})
    assert passes(a)
    for key, v in dict(
        forward_rate=0.74, arrival_rate=0.59, failure_rate=0.11, by_angle={"0": 0.49}
    ).items():
        assert not passes(dict(a, **{key: v}))


def test_chain_control():
    from unittest.mock import patch

    from tiangong_long import forward_chain as chain

    for passed in [False, True]:
        result = dict(
            forward_rate=float(passed), arrival_rate=1.0, failure_rate=0.0, by_angle={"0": 1.0}
        )
        with (
            patch.object(chain, "verify", return_value="1800"),
            patch.object(chain, "train", side_effect=["2100", "2400"]) as train,
            patch.object(chain, "evaluate", return_value=result) as check,
        ):
            chain.main()
            assert train.call_count == 1 + int(passed)
            assert check.call_count == 2 + int(passed)
            assert train.call_args_list[0].args == (chain.ONE, "1800", 1, 2100)
            if passed:
                assert train.call_args_list[1].args == (chain.TWO, "2100", 2, 2400)


@skipUnless(DEFAULT_XML.is_file(), "requires xSIM")
def test_long_ground():
    e = LongEnv(64, families=["flat"], levels=1, flat_near=True, forward_stage=4)
    e.reset()
    assert e.atlas.mesh[0][:, :2].max() == 10.0
    assert e.atlas.lookup(e.tid[:1], torch.tensor([[[8.0, 0.0], [10.0, 0.0]]])).tolist() == [[0.0, -1.0]]
    assert e.goal[e.walking, :2].norm(dim=1).max() > 6.0


@skipUnless(DEFAULT_XML.is_file(), "requires xSIM")
def test_pillar():
    e = LongEnv(32, families=["pillar"], levels=1, pools=64)
    e.reset()
    assert e.switch.isinf().all()
    assert e.atlas.lookup(e.tid[:1], torch.tensor([[[0.0, 0.0], [1.0, 0.0]]])).tolist() == [
        [torch.tensor(1.6).item(), 0.0]
    ]
    assert (e.atlas.pool[0, :, 0] * e.atlas.pool[0, :, 4] < 0).all()
    e.step(torch.zeros(32, 31))
    assert "forward" in e.reward.last_terms


def test_distance_gate():
    from tiangong_long.long_chain import ready

    cases = {f"{a}/8.0": dict(arrival_rate=0.9) for a in range(-180, 180, 45)}
    result = dict(
        cases=cases, forward_rate=1.0, arrival_rate=0.95, failure_rate=0.0, by_angle={"0": 1.0}
    )
    assert ready(result)
    cases["-180/8.0"]["arrival_rate"] = 0.0
    assert not ready(result)


def test_rear_turn_progress():
    from tiangong_long.rewards import turn_progress_rate

    before = torch.deg2rad(torch.tensor([180.0, -180.0, 150.0, 80.0, 100.0, 179.0, 100.0, 155.0, 140.0]))
    after = torch.deg2rad(torch.tensor([170.0, -170.0, 160.0, 60.0, 80.0, -179.0, 50.0, 135.0, 140.0]))
    s = dict(
        goal=torch.tensor([[2.0, 0.0]] * 9),
        xy=torch.zeros(9, 2),
        yaw=after,
        prev_heading=before,
        forward_walk=torch.tensor([True] * 7 + [False, True]),
    )
    distances = torch.tensor([2.0] * 6 + [0.4, 2.0, 2.0])
    assert torch.allclose(
        torch.rad2deg(turn_progress_rate(s, distances, 0.02) * 0.02),
        torch.tensor([10.0, 10.0, -10.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0]),
        atol=0.0001,
    )


@skipUnless(DEFAULT_XML.is_file(), "requires xSIM")
def test_long_pillar_course():
    torch.manual_seed(42)
    e = LongEnv(64, families=["pillar"], levels=1, flat_near=True, forward_stage=4, turn_weight=1.0)
    e.reset()
    assert e.atlas.mesh[0][:, :2].max() == 10
    assert e.atlas.lookup(e.tid[:1], torch.tensor([[[0.0, 0.0], [8.0, 0.0]]]))[0, 0] > 1.5
    assert e.switch.isfinite().any()
    xy = e.sim.read()["xy"]
    targets = e.goal[:, :2]
    distance = (targets - xy).norm(dim=1)[e.walking]
    assert distance.min() >= 1 and 7 < distance.max() <= 8
    assert xy.norm(dim=1).min() > 0.98 and targets.norm(dim=1).min() > 0.98
    assert (((targets + xy) / 2).norm(dim=1) < 0.2).any()
    e.switch[e.walking] = 0
    e.step(torch.zeros(64, 31))
    assert "turn_progress" in e.reward.last_terms
    assert torch.isfinite(e.reward.last_terms["turn_progress"]).all()
    assert e.goal[:, :2].norm(dim=1).min() > 0.98
