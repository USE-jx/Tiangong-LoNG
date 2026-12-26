"""CPU-only tests for the LoNG map generator and route metadata."""

import unittest

import numpy as np

from tiangong_long.terrain import (
    COLUMNS,
    FAMILIES,
    LEVELS,
    make_tile,
    next_level,
    route_length,
    time_budget,
)


class TerrainTests(unittest.TestCase):
    def test_all_740_tiles(self):
        self.assertEqual(len(FAMILIES), 19)
        self.assertEqual(set(COLUMNS), set(FAMILIES))
        self.assertEqual((len(COLUMNS), LEVELS), (74, 10))
        self.assertEqual(COLUMNS.count("maze"), 10)
        self.assertEqual(sum(f.startswith("barrier_") for f in COLUMNS), 5)
        detours = 0
        for level in range(LEVELS):
            for col, family in enumerate(COLUMNS):
                tile = make_tile(family, level, 42 + level * 10000 + col)
                with self.subTest(level=level, col=col, family=family):
                    self.assertEqual(tile.height.shape, (160, 160))
                    self.assertTrue(np.isfinite(tile.height).all())
                    boxes = tile.boxes()
                    self.assertTrue(np.all(boxes[:, 3:6] > 0))
                    for s, g, r, b in [
                        (tile.start, tile.goal, tile.route, tile.budget_s),
                        tile.sample(20261214 + col),
                    ]:
                        self.assertTrue(tile.route_clear(r))
                        np.testing.assert_allclose(r[[0, -1]], np.stack((s[:2], g[:2])))
                        self.assertGreaterEqual(min(s[2], g[2]), -1e-6)
                        self.assertTrue(0.4999 <= np.linalg.norm(s[:2] - g[:2]) <= 10.0001)
                        self.assertTrue(8 <= b <= (60 if family == "maze" else 40))
                        if tile.kind == "barrier":
                            self.assertFalse(tile.route_clear(r[[0, -1]], margin=0.0))
                        if tile.kind == "ordinary" and len(r) > 2:
                            detours += 1
        self.assertGreater(detours, 0)

    def test_mesh_and_grid(self):
        tile = make_tile("barrier_v", 8, 41)
        verts, faces = tile.mesh()
        boxes = tile.boxes()
        self.assertEqual(verts.shape, (len(boxes) * 8, 3))
        self.assertEqual(faces.shape, (len(boxes) * 12, 3))
        self.assertEqual((verts.dtype, faces.dtype), (np.float32, np.int32))
        self.assertTrue(np.any(np.abs(boxes[:, 6]) > 0.1))
        # Check orientation and exact dimensions, including rotated walls.
        a, b, c = verts[faces].astype(np.float64).transpose((1, 0, 2))
        signed_vol = (np.cross(a, b) * c).sum(-1).reshape(-1, 12).sum(-1) / 6
        np.testing.assert_allclose(signed_vol, boxes[:, 3:6].prod(-1), rtol=2e-5)
        y, x = np.indices(tile.height.shape)
        xy = np.stack((x, y), -1) * 0.05 - 3.975
        np.testing.assert_allclose(tile.height, tile._surface(xy), atol=1e-6)

    def test_open_up_solid_entry_only(self):
        for level in range(10):
            up = make_tile("open_up", level, 41).boxes()[1:11]
            down = make_tile("open_down", level, 41).boxes()[1:11]
            rise = 0.035 + 0.165 * level / 9
            np.testing.assert_allclose(
                up[0], [-1.8, 0.0, (rise - 1) / 2, 0.4, 8.0, rise + 1, 0.0], atol=1e-6
            )
            np.testing.assert_allclose(up[1:], down[1:])
            np.testing.assert_allclose(down[:, 5], 0.03)
            np.testing.assert_allclose(up[:, 2] + up[:, 5] / 2, rise * np.arange(1, 11), atol=1e-6)

    def test_stairs_gaps_stones(self):
        for family, rise in [("pyramid", 0.3), ("ledge", 0.3), ("open", 0.2)]:
            up, down = [make_tile(f"{family}_{suffix}", 9, 81) for suffix in ("up", "down")]
            self.assertGreater(up.goal[2], up.start[2])
            self.assertLess(down.goal[2], down.start[2])
            z = up.height[80]
            np.testing.assert_allclose(np.abs(np.diff(z))[np.abs(np.diff(z)) > 0.01], rise, atol=1e-5)
        for level, gap in [(0, 0.14), (9, 0.30)]:
            gaps = make_tile("gaps", level, 3, resolution=0.01)
            self.assertFalse(gaps.blocked.any())
            self.assertEqual((gaps.height[400] < -0.2).sum(), round(6 * gap / 0.01))
        for level, width in enumerate(np.linspace(0.40, 0.30, LEVELS)):
            spacing = 0.05 + 0.01 * level
            stones = make_tile("stones", level, 3)
            self.assertFalse(stones.blocked.any())
            box = stones.boxes()
            tiles = box[6:]
            self.assertGreater(len(tiles), 0)
            np.testing.assert_allclose(tiles[:, 3:5], width, atol=1e-6)
            inner, outer = box[1, 3] / 2, 4 - box[2, 3]
            self.assertGreaterEqual(inner, 0.90 - 1e-6)
            self.assertLessEqual(outer, 3.14 + 1e-6)
            radius = np.abs(tiles[:, :2]).max(axis=1)
            self.assertAlmostEqual(radius.min() - width / 2 - inner, spacing, places=6)
            self.assertAlmostEqual(outer - radius.max() - width / 2, spacing, places=6)
            for axis in (0, 1):
                np.testing.assert_allclose(
                    np.diff(np.unique(tiles[:, axis])), width + spacing, atol=1e-6
                )

    def test_maze_curriculum(self):
        means, longest = [], 0.0
        for level in [0, 4, 9]:
            lengths = []
            for seed in range(10):
                maze = make_tile("maze", level, seed)
                for sample in range(20):
                    _, _, route, _ = maze.sample(1000 * seed + sample)
                    self.assertTrue(maze.route_clear(route))
                    np.testing.assert_allclose(np.abs(np.diff(route, axis=0)).sum(-1), 2.0)
                    lengths.append(route_length(route))
            means.append(np.mean(lengths))
            longest = max(longest, max(lengths))
        self.assertEqual(longest, 16.0)
        self.assertLess(abs(means[0] - 3.0), 0.5)
        self.assertLess(abs(means[1] - 9.0), 1.0)
        self.assertLess(abs(means[2] - 9.0), 1.0)

    def test_mujoco_static_rays(self):
        """Probe the actual box geometry without instantiating a robot."""
        try:
            import mujoco as mj
        except ImportError:
            self.skipTest("Optional MuJoCo package unavailable")
        rng = np.random.default_rng(141112)
        down, geom = np.array([0.0, 0.0, -1.0]), np.empty(1, np.int32)
        for family in FAMILIES:
            tile = make_tile(family, 9, 42)
            solids = "".join(
                f'<geom type="box" pos="{x} {y} {z}" size="{box_length / 2} {w / 2} {h / 2}" euler="0 0 {a}"/>'
                for x, y, z, box_length, w, h, a in tile.boxes().astype(float)
            )
            model = mj.MjModel.from_xml_string(
                f'<mujoco><compiler angle="radian"/><worldbody>{solids}</worldbody></mujoco>'
            )
            data = mj.MjData(model)
            mj.mj_forward(model, data)
            for i, j in rng.integers(160, size=(1000, 2)):
                origin = np.array([j * 0.05 - 3.975, i * 0.05 - 3.975, 8.0])
                dist = mj.mj_ray(model, data, origin, down, None, 1, -1, geom)
                self.assertAlmostEqual(
                    8.0 - dist, tile.height[i, j], places=5, msg=f"{family} at {i},{j}"
                )

    def test_api_and_curriculum(self):
        for args in [("level", 0, 0), ("flat", 10, 0), ("gaps", -1, 0), ("gaps", 0, 0, 0.03)]:
            with self.assertRaises(ValueError):
                make_tile(*args)
        a = make_tile("barrier_v", 6, 42)
        b = make_tile("barrier_v", 6, 42)
        for v, w in zip(
            (a.height, a.boxes(), a.start, a.goal, a.route, a.budget_s),
            (b.height, b.boxes(), *b.sample(42)),
        ):
            np.testing.assert_array_equal(v, w)
        self.assertFalse(np.array_equal(a.start, a.sample(43)[0]))
        route = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [1.0, 3.0], [1.0, 0.0], [4.0, 0.0]])
        start = np.zeros(4)
        goal = np.array([4.0, 0.0, 0.0, 0.0])
        self.assertEqual(time_budget(start, goal, route), 12.5)
        self.assertEqual(time_budget(start, goal, route, "barrier"), 31.0)
        self.assertEqual(time_budget(start, goal, route, "maze"), 51.0)
        np.testing.assert_array_equal(
            next_level([0, 9, 4, 4, 4], [1, 1, 1, 1, 0], [0, 1, 0, 1, 1], [1, 0, 1, 0, 0]),
            [0, 9, 3, 5, 4],
        )


if __name__ == "__main__":
    unittest.main()
