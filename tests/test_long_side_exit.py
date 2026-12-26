"""Static scene, checkpoint migration and side-crossing checks without physics or PPO."""

import numpy as np
import torch

from tiangong_long.atlas import Atlas
from tiangong_long.complex_mix import COMPLEX, assign_columns, reset_new_side_exits, restore_levels
from tiangong_long.env import side_crossing
from tiangong_long.flat_mix import DOOR_X, MIX, door_width
from tiangong_long.terrain import CLEARANCE


def test_room_is_sealed_and_door_narrows():
    a = Atlas(42, "cpu", families=MIX, large_flat=True)
    assert len(MIX) == 20 and len(set(MIX)) == 9
    for level in range(10):
        i = level * len(MIX) + MIX.index("side_exit")
        t = a.tiles[i]
        half = (0.70 - 0.30 * level / 9) / 2
        assert np.isclose(door_width(level), 2 * half)
        assert len(t._hazards) == 5
        # Sample the actual solids, independently of the route margin and 5 cm map.
        s = np.linspace(-DOOR_X, DOOR_X, 3201)
        c = np.full_like(s, DOOR_X)
        for p in ([-c, s], [s, c], [s, -c]):
            assert (t._surface(np.stack(p, 1)) > 2).all()
        wall = t._surface(np.stack([c, s], 1))
        assert (wall[np.abs(s) < half - 1.0e-5] == 0).all()
        assert (wall[np.abs(s) > half + 1.0e-5] > 2).all()
        signs = torch.tensor([1, -1, 1, -1, 1, -1, 1, -1, 1])
        torch.testing.assert_close(a.pool[i, ::2] * signs, a.pool[i, 1::2])
        for task, route in zip(a.pool[i].numpy(), a.routes[i]):
            assert abs(task[:2]).max() < 1 and task[4] > 2.7
            assert np.allclose(route[[0, -1]], np.stack([task[:2], task[4:6]]), atol=1.0e-6)
            assert t.route_clear(route)
            if level == 9:
                assert not t.route_clear(route, CLEARANCE)
            assert 1 <= np.linalg.norm(task[:2] - task[4:6]) <= 8 and task[8] >= 8
    cols = list(map(MIX.index, dict.fromkeys(MIX)))
    preview = Atlas(42, "cpu", families=MIX, levels=1, large_flat=True, preview_cols=cols)
    assert len(preview.offsets[cols].unique(dim=0)) == 9


def test_no_post_level_leak_on_resume():
    col = assign_columns(2048, "cpu")
    mask = col == COMPLEX.index("side_exit")
    assert mask.sum() == 26 and not mask[512:].any()
    saved = {"level": torch.full_like(col, 8), "complex_mix": True}
    for subsequent in [False, True]:
        if subsequent:
            saved["side_exit_mask"] = mask
        level = torch.zeros_like(col)
        restore_levels(level, saved, 10)
        reset_new_side_exits(level, mask, saved)
        assert (level[~mask] == 8).all()
        assert (level[mask] == (8 if subsequent else 0)).all()


def test_side_exit_needs_sideways_pose_through_whole_door():
    phase = torch.zeros(5, dtype=torch.long)
    for x in [1.0, 1.42, 1.61, 1.78, 1.9]:
        xy = torch.tensor([[x, 0.0]] * 5)
        xy[4, 1] = 0.25
        # Left, right, face-on, turned forward too soon, outside the aperture.
        yaw = torch.deg2rad(torch.tensor([90.0, -90.0, 0.0, 0.0 if x == 1.61 else 90.0, 90.0]))
        phase, passed = side_crossing(phase, xy, yaw, 9)
        if x < 1.9:
            assert not passed.any()
    assert passed.tolist() == [True, True, False, False, False]
    for x in [1.0, 1.6, 2.0]:
        phase, passed = side_crossing(phase, torch.tensor([[x, 0.0]] * 5), torch.full((5,), 1.57), 0)
    assert passed.all()
