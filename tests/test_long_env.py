"""Integration checks on real Tiangong MJCF and depth pipeline, no policy training."""

import math
import unittest

import torch

from tiangong_long.env import LongEnv, goal_features
from tiangong_long.robot import DEFAULT_XML, Robot
from tiangong_long.vision import project


class TestEnv(unittest.TestCase):
    def test_reprojection_and_goal(self):
        d = torch.tensor([[1.0, 1.0, 0.1, 6.0]])
        rays = torch.tensor([[[1.0, 0.0, -0.5], [1.0, 0.0, -0.3], [1.0, -0.3, 0.0], [0.2, 0.1, 0.0]]])
        image = project(d, rays, torch.zeros(1, 3), torch.eye(3)[None])
        self.assertEqual(image[:, 1].sum().item(), 1.0)
        self.assertAlmostEqual(image[0, 0].sum().item(), 0.7, places=5)
        encoded = goal_features(torch.tensor([[0.0, 0.0], [3.0, 4.0]]), torch.tensor([0.0, math.pi]))
        torch.testing.assert_close(encoded[0], torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0]))
        self.assertAlmostEqual(encoded[1, 2].item(), math.log(6.0), places=5)

    @unittest.skipUnless(DEFAULT_XML.is_file(), "requires xSIM")
    def test_mapping(self):
        r = Robot()
        self.assertEqual(r.names[15:17], ["head_yaw_joint", "head_pitch_joint"])
        self.assertEqual(len(r.names), 31)
        torch.testing.assert_close(r.q0[r.mirror_index] * torch.tensor(r.mirror_sign), r.q0)
        q = r.targets(torch.tensor([[-100.0] * 31, [100.0] * 31]))
        self.assertTrue((q >= r.limits[:, 0]).all() and (q <= r.limits[:, 1]).all())
        torch.testing.assert_close(q[:, 15:17], 0.95 * r.limits[15:17].T)

    @unittest.skipUnless(DEFAULT_XML.is_file(), "requires xSIM")
    def test_real_scene_and_partial_reset(self):
        torch.manual_seed(42)
        env = LongEnv(2, families=["flat", "maze"], levels=2, pools=3, randomize=False)
        from tiangong_long.motion_metrics import MotionMetrics

        env.motion_metrics = MotionMetrics(env.n, env.device, env.reward.dt)
        obs = env.reset()
        self.assertEqual(obs["policy"].shape, (2, 107))
        self.assertTrue((obs["depth"][:, 1].sum((1, 2)) > 0).all())
        torch.testing.assert_close(obs["policy"], obs["clean"])
        env.walking[:] = True
        env.goal[0, :2] = env.sim.read()["xy"][0]
        env.reward.budget_steps[0] = 1
        env.switch[1] = 0
        env.goal[1, 0] += 20.0
        obs, rewards, done, info = env.step(torch.zeros(2, 31))
        self.assertTrue(done.tolist() == [True, False] and info["truncated"][0])
        self.assertEqual(env.motion_metrics.flush()["motion/walk_1m_rate"], 0.0)
        self.assertEqual(env.level.tolist(), [1, 0])
        self.assertEqual(env.reward.ticks.tolist(), [0, 1])
        self.assertEqual(env.reward.goal_ticks.tolist(), [0, 0])
        self.assertEqual(info["final_obs"]["budget"].item(), 0.0)
        self.assertEqual(obs["budget"][0].item(), 1.0)
        self.assertTrue(torch.isfinite(rewards).all())
        for _ in range(12):
            obs, rewards, done, info = env.step(torch.zeros(2, 31))
        self.assertGreater(obs["forces"].sum().item(), 0.5)
        self.assertFalse(done.any())


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(DEFAULT_XML.is_file(), "requires xSIM")
def test_near_flat_goals():
    torch.manual_seed(42)
    env = LongEnv(12, families=["flat"], levels=1, flat_near=True)
    env.reset()
    t = env.atlas.tiles[0]
    assert not t.blocked.any() and not t.height.any() and len(t._solids) == 1
    chosen = env.walking.clone()
    assert chosen.any()

    def check():
        dist = (env.goal[:, :2] - env.sim.read()["xy"]).norm(dim=1)[chosen]
        assert ((dist >= 0.5) & (dist <= 1)).all()
        assert (env.reward.budget_steps[chosen] >= 400).all()

    check()
    env.switch[chosen] = 0
    old = env.goal.clone()
    env.step(torch.zeros(12, 31))
    assert (env.goal[chosen] != old[chosen]).any(dim=1).all()
    check()
