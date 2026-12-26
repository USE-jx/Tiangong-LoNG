from types import SimpleNamespace

import torch

from tiangong_long.complex_mix import (
    ESCAPE_COMPLEX,
    UV_NAMES,
    assign_columns,
    reset_new_escape_tasks,
    reset_new_side_exits,
    restore_levels,
)
from tiangong_long.escape_metrics import EscapeMetrics


def test_escape_migration_and_next_resume():
    cols = assign_columns(2048, "cpu", escape=True)
    names = [ESCAPE_COMPLEX[i] for i in cols]
    assert [
        names.count(s)
        for s in (
            "barrier_u",
            "barrier_v",
            "side_exit",
            "terrain_barrier_u",
            "terrain_barrier_v",
            "terrain_stones",
        )
    ] == [100, 100, 52, 52, 51, 51]
    assert torch.equal(cols[512:], assign_columns(2048, "cpu")[512:])
    uv = torch.tensor([s.removeprefix("terrain_") in UV_NAMES for s in names])
    side = torch.tensor([s == "side_exit" for s in names])
    old = torch.arange(2048) % 10
    for migrated in [False, True]:
        saved = {"level": old, "complex_mix": True}
        if migrated:
            saved.update(side_exit_mask=side, escape_curriculum=True)
        level = torch.zeros_like(old)
        restore_levels(level, saved, 10)
        reset_new_side_exits(level, side, saved)
        reset_new_escape_tasks(level, uv, saved)
        assert torch.equal(level, old if migrated else old.masked_fill(uv | side, 0))


def test_escape_stats_do_not_count_exterior_bypass_as_escape():
    # Interior success, interior collision, outside -> inside -> exit, outside bypass.
    tile = SimpleNamespace(family="barrier_u", depth=2.0, mouth_x=0.0, half_width=1.0)
    ids = torch.arange(4)
    env = SimpleNamespace(atlas=SimpleNamespace(tiles=[tile]), col=ids * 0, n=4, device="cpu")
    tracker = EscapeMetrics(env, ["barrier_u"])
    start = torch.tensor([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]])
    goal = torch.tensor([[3.0, 0.0]]).expand(4, 2)
    tracker.reset(ids, env.col, start, goal, torch.zeros(4))

    def step(xy, time, done=False):
        failure = torch.tensor([False, done, False, False])
        tracker.observe(
            xy,
            failure,
            dict(
                terminated=failure,
                walking=ids >= 0,
                level=ids + 6,
                success=~failure,
                arrived=~failure,
                done=torch.full((4,), done),
                distance=(goal - xy).norm(dim=1),
                elapsed=ids * 0.0 + time,
            ),
        )

    step(torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.5, 0.0], [-0.4, 1.4]]), 0.3)
    assert tracker.flush()["escape/barrier_u/ended"] == 0
    step(torch.tensor([[-0.3, 0.0], [1.0, 0.0], [-0.2, 0.0], [-0.1, 1.4]]), 1.5)
    step(torch.tensor([[0.3, 1.5], [1.0, 0.0], [0.3, 1.5], [0.5, 1.4]]), 3.0)
    step(torch.tensor([[3.0, 0.0], [1.5, 0.0], [3.0, 0.0], [3.0, 0.0]]), 5.0, True)
    stats = tracker.flush()
    for k, expected in dict(
        escape_rate=0.5,
        escape_success_rate=0.5,
        escape_time=1.5,
        max_goal_distance_increase=0.65,
        forward_spawn_success=0.5,
        collision_inside_rate=0.25,
        detour_rate=0.75,
        entered_escape_rate=1.0,
        bypass_success_rate=0.5,
        entered_from_outside=1,
    ).items():
        assert abs(stats["escape/barrier_u/" + k] - expected) < 1e-5


def test_rebalanced_levels_stay_on_original_map_and_resume_once():
    from tiangong_long.complex_mix import REBALANCED_COUNTS, rebalance_escape

    old = assign_columns(2048, "cpu", True)
    ids = torch.arange(len(old))
    side = (old == 4) | (old == 7)
    saved = dict(level=ids % 10, side_exit_mask=side, complex_mix=True, escape_curriculum=True)
    cols, source = rebalance_escape(saved)
    assert cols.bincount().tolist() == list(REBALANCED_COUNTS)
    assert torch.equal(old[source], cols)
    assert torch.equal(source == ids, old == cols)
    assert (source != ids).sum() == 494
    assert torch.equal(source[side], ids[side])
    saved.update(terrain_columns=cols, level=saved["level"][source])
    resumed, mapping = rebalance_escape(saved)
    assert torch.equal(resumed, cols) and torch.equal(mapping, ids)
