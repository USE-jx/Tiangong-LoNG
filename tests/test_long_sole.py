"""Foot coverage against the Tiangong asset and the actual terrain mesh."""

import math
import unittest
import xml.etree.ElementTree as ET

import torch

from tiangong_long.atlas import Atlas, sole_samples
from tiangong_long.robot import DEFAULT_XML, FEET, rot_y, rot_z


class TestSoleCoverage(unittest.TestCase):
    @unittest.skipUnless(DEFAULT_XML.with_suffix(".urdf").is_file(), "requires Tiangong 3")
    def test_points_on_both_urdf_soles(self):
        urdf = ET.parse(DEFAULT_XML.with_suffix(".urdf"))
        points = sole_samples("cpu")
        self.assertEqual(points.unique(dim=0).shape, (36, 3))
        for name in FEET:
            hits = []
            for c in urdf.findall(f'link[@name="{name}"]/collision'):
                origin = c.find("origin")
                cylinder = c.find("geometry/cylinder")
                center = torch.tensor([float(x) for x in origin.get("xyz").split()])
                pitch = float(origin.get("rpy").split()[1])
                local = (points - center) @ rot_y(torch.tensor([pitch]))[0]
                radial = local[:, :2].norm(dim=1)
                hits.append(
                    ((radial - float(cylinder.get("radius"))).abs() < 1e-6)
                    & (local[:, 2].abs() <= float(cylinder.get("length")) / 2)
                    & (points[:, 2] < center[2])
                )
            self.assertEqual(sorted(int(h.sum()) for h in hits), [4, 4, 14, 14])
            self.assertTrue(torch.stack(hits).any(0).all())

    def test_full_orientation_and_vertical_gap(self):
        a = Atlas(42, "cpu", families=["flat"], levels=1, pools=1, clear_flat=True)
        pos = torch.zeros(2, 2, 3)
        pos[:, :, 2] = torch.tensor([[0.058, 0.18], [0.12, 0.12]])
        rot = rot_y(torch.tensor([0.0, 0.0, -0.7, 0.7])).view(2, 2, 3, 3)
        expected = ((a.sole @ rot.transpose(-1, -2))[..., 2] + pos[..., 2:3] > 0.05).float().mean(-1)
        self.assertEqual(expected[0].tolist(), [0.0, 1.0])
        self.assertGreater(expected[1, 0], expected[1, 1])
        torch.testing.assert_close(a.uncovered_fraction(pos, rot), expected)

        # Isolate the strict >5 cm threshold on an exactly planar surface.
        a.sole = torch.zeros_like(a.sole)
        pos[:, :, 2] = torch.tensor([[0.05, 0.051], [0.049, 0.075]])
        torch.testing.assert_close(
            a.uncovered_fraction(pos, rot), torch.tensor([[0.0, 1.0], [0.0, 1.0]])
        )

    def test_stone_edge_rotates_with_foot(self):
        a = Atlas(42, "cpu", families=["stones"], levels=1, pools=1, first_level=9)
        x, y, z, width, _, height, _ = a.tiles[0].boxes()[6]
        # With 14 cm of empty space, only the long axis crosses this edge.
        pos = torch.tensor(
            [x + width / 2 - 0.09, y, z + height / 2 + 0.058], dtype=torch.float32
        ).expand(1, 2, 3)
        rot = rot_z(torch.tensor([0.0, math.pi / 2]))[None]
        frac = a.uncovered_fraction(pos, rot)
        torch.testing.assert_close(frac, torch.tensor([[12 / 36, 0.0]]))

    def test_downstairs_support_number(self):
        a = Atlas(
            42,
            "cpu",
            families=["pyramid_down", "ledge_down", "open_down", "open_up", "flat"],
            levels=1,
            first_level=6,
            pools=1,
        )
        points = torch.zeros(5, 2, 36, 3)
        points[0, :, :, 1] = torch.tensor([-1.5, 2.10])[:, None]
        points[1:, :, :, 0] = torch.tensor([2.3, 1.40])[:, None]
        points[:3, :, :, 2] = (torch.tensor([[5.0, 3.0], [11.0, 9.0], [11.0, 9.0]]) * a.stairs[:3, 1:2])[
            :, :, None
        ]
        points[3] = points[2]
        points += a.offsets[:, None, None]
        ids = torch.arange(5)
        number, _ = a.stair_support(ids, points)
        self.assertEqual(number.tolist(), [[1, 3], [0, 2], [0, 2], [-1, -1], [-1, -1]])
        points[2, 1, :, 2] -= 0.1
        self.assertEqual(a.stair_support(ids, points)[0][2, 1], -1)

    def test_under_tread_only_in_open_stairs(self):
        a = Atlas(
            42,
            "cpu",
            families=["open_up", "open_down", "ledge_up", "flat"],
            levels=1,
            first_level=4,
            pools=1,
        )
        tid = torch.arange(4)
        points = torch.zeros(4, 2, 36, 3)
        points[..., 0] = -1.8
        points[:, 0, 9:, 2] = 0.11  # above tread
        points[:, 1, :10, 0] = -2.01  # before tread
        points[:, 1, 10:20, 1] = 4.1  # beyond side
        points[:, 1, 20:, 0] = -1.4  # second tread
        points[:, 1, 20:, 2] = 0.12
        points += a.offsets[:, None, None]
        expected = torch.tensor([[0.0, 16.0], [9.0, 16.0], [0.0, 0.0], [0.0, 0.0]]) / 36
        torch.testing.assert_close(a.under_tread_fraction(tid, points), expected)
