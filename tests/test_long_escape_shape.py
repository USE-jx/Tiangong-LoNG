"""Geometry and pool invariants of the opt-in U/V curriculum."""

import unittest

import numpy as np

from tiangong_long.escape import make_escape_tile
from tiangong_long.terrain import time_budget


class EscapeShapeTests(unittest.TestCase):
    def test_stage4_routes_and_support(self):
        for level in range(10):
            for family in ("barrier_u", "barrier_v"):
                for complex_floor in (False, True):
                    for col in (2, 17, 35, 36):
                        seed = 42 + level * 10000 + col
                        tile = make_escape_tile(family, level, seed, complex_floor=complex_floor)
                        self.assertEqual(tile.kind, "barrier")
                        self.assertEqual(tile.height.shape, (160, 160))
                        self.assertLessEqual(np.abs(tile.mesh()[0][:, :2]).max(), 4.0)
                        if not complex_floor:
                            np.testing.assert_array_equal(tile.boxes()[0, 3:5], [8.0, 8.0])
                        for original, regenerated in zip(
                            (tile.start, tile.goal, tile.route, tile.budget_s), tile.sample(seed * 1000)
                        ):
                            np.testing.assert_array_equal(original, regenerated)
                        inside = []
                        for k in range(12):
                            s, g, route, budget = tile.sample(seed * 1000 + k)
                            self.assertTrue(tile.route_clear(route))
                            self.assertEqual(tile.route_clear(route[[0, -1]], 0.0), level < 2)
                            if level == 4:
                                self.assertAlmostEqual(g[0], tile.mouth_x + 0.7 * tile.depth, places=6)
                            if level == 5:
                                self.assertAlmostEqual(g[0], tile.mouth_x + tile.depth + 0.18, places=6)
                            self.assertTrue(1.0 <= np.linalg.norm(g[:2] - s[:2]) <= 8.0)
                            self.assertAlmostEqual(budget, time_budget(s, g, route, "barrier"))
                            np.testing.assert_array_equal(route[[0, -1]], [s[:2], g[:2]])
                            offsets = np.array([[0, 0], [1, 1], [1, -1], [-1, 1], [-1, -1]]) * 0.23
                            support = tile._surface(route[[0, -1], None, :] + offsets)
                            self.assertLess(np.abs(support).max(), 1e-5)
                            # A conservative 50 cm turn envelope at the spawn.
                            self.assertTrue(tile.route_clear(route[[0, 0]], 0.5))
                            if s[0] > tile.mouth_x:
                                inside.append(s[0] - tile.mouth_x)
                                if level >= 6:
                                    self.assertGreater(g[0], tile.mouth_x + tile.depth)
                                    initial = np.linalg.norm(g[:2] - s[:2])
                                    at_exit = np.linalg.norm(g[:2] - route[1])
                                    self.assertGreater(at_exit, initial + 1.0)
                        self.assertEqual(len(inside), 12 if level < 6 else 7)
                        np.testing.assert_allclose(
                            inside, (0.3, 0.4, 0.5, 0.7, 0.9, 1.1, 1.2, 1.5, 1.8, 2.2)[level], atol=1e-6
                        )

    def test_heading_and_mirrors(self):
        limits = (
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
        for level, (lo, hi) in enumerate(limits):
            tile = make_escape_tile("barrier_v", level, 3)
            alpha = np.rad2deg(2 * np.arctan(tile.half_width / tile.depth))
            angles = (
                (100, 120)
                if level < 3
                else (75, 100)
                if level < 6
                else (60, 75)
                if level < 8
                else (45, 60)
            )
            self.assertTrue(angles[0] <= alpha <= angles[1])
            for k in range(0, 10, 2):
                s, g, route, _ = tile.sample(3000 + k)
                m, target, flipped, _ = tile.sample(3000 + k + 1)
                np.testing.assert_allclose(route * (1.0, -1.0), flipped)
                self.assertAlmostEqual(s[3], -m[3])
                self.assertAlmostEqual(g[3], -target[3])
            for k in range(12) if level < 6 else (0, 1, 6, 7, 10):
                s = tile.sample(3000 + k)[0]
                deviation = 180 - abs(np.rad2deg(s[3]))
                self.assertTrue(lo <= deviation <= hi)


if __name__ == "__main__":
    unittest.main()
