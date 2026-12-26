"""LoNG episode semantics, gaze delay, forces and Tiangong inertia regressions."""

import importlib.util
import math
import unittest

import torch

from tiangong_long.rewards import GoalAlignment, LongRewards, _Inertias
from tiangong_long.robot import DEFAULT_XML


class TestLongRewards(unittest.TestCase):
    def setUp(self):
        n, j = 2, 3
        self.ids = torch.arange(n)
        self.r = LongRewards(
            n,
            ["head_yaw_joint", "head_pitch_joint", "ankle_pitch_l_joint"],
            [0.0] * j,
            [[-1.0, 1.0]] * j,
            [10.0] * j,
            velocity_limits=[8.0] * j,
        )
        self.r.reset(self.ids, budget=8.0, hold=1.0)

        def z(*shape):
            return torch.zeros(n, *shape)

        self.s = dict(
            xy=z(2),
            yaw=z(),
            goal=z(3),
            q=z(j),
            dq=z(j),
            torque=z(j),
            action=z(j),
            lin_vel=z(3),
            ang_vel=z(3),
            gravity=z(3),
            momentum=z(3),
            angular_momentum=z(3),
            kinetic_energy=z(),
            foot_force=z(2, 3),
            foot_vel=z(2, 3),
            foot_pos=z(2, 3),
            foot_yaw_rate=z(2),
            clearance=z(2),
            uncovered=z(2),
            under_tread=z(2),
            forbidden=z().bool(),
            knee_contact=z().bool(),
            bad_contact=z().bool(),
            self_contact=z().bool(),
            depression=z() + math.pi / 3,
        )
        self.s["gravity"][:, 2] = -1.0
        self.s["goal"][:, 0] = 2.5
        self.s["foot_force"][:, :, 2] = self.r.mass * 9.81 / 2

    def test_stub_per_foot_substeps_and_fixed_weight(self):
        samples = self.s["foot_force"][:, None].repeat(1, 4, 1, 1)
        samples[0, 0, 0] = torch.tensor([0.0, 41.0, -10.0])
        samples[0, 1, 1] = torch.tensor([40.0, 0.0, 10.0])  # equality excluded
        samples[1, :, 0, 0] = 2000.0
        samples[1, 3, 1] = torch.tensor([-11.0, 0.0, 0.0])
        self.s.update(foot_force_substeps=samples, foot_force=samples.mean(1))
        for update in (0, 10000, 20000):
            self.r.step(self.s, update)
            self.assertEqual(self.r.last_terms["stub"].tolist(), [-2.0, -4.0])

    def test_fixed_landing_costs(self):
        bw = self.r.mass * 9.81
        for update in (0, 11133, 20000):
            self.r.reset(self.ids, budget=8.0, hold=1.0)
            self.s["foot_force"][:, :, 2] = bw
            self.s["peak_force"] = torch.full((2, 2), 2 * bw)
            self.r.step(self.s, update)
            self.s["foot_force"][0, 0, 2] = 2 * bw
            self.s["peak_force"][0, 0] = 3 * bw
            self.r.step(self.s, update)
            for key, cost in (("force", -1.25), ("peak", -0.5), ("loading", -0.2)):
                torch.testing.assert_close(self.r.last_terms[key], torch.tensor([cost, 0.0]))
            self.s["foot_force"][0, 0, 2] = bw
            self.r.step(self.s, update)
            self.assertFalse(self.r.last_terms["loading"].any())

    def test_kernel_gate_and_expiry(self):
        self.r.reset(self.ids, budget=0.08, hold=0.04)
        for _ in range(2):
            out = self.r.step(self.s, 0)
            self.assertEqual(out["navigation"].sum().item(), 0.0)
            self.assertEqual(out["stability"].sum().item(), 0.0)
        self.assertAlmostEqual(out["remaining"][0].item(), 0.5)
        for _ in range(2):
            out = self.r.step(self.s, 0)
            self.assertAlmostEqual(out["navigation"][0].item(), 0.02 * (0.5 / 2 + 10 / 101))
        self.assertTrue(out["truncated"].all())
        self.assertFalse(out["terminated"].any())
        self.assertFalse(out["success"].any())

    def test_position_is_not_pose_and_hold_is_not_success_criterion(self):
        self.r.reset(self.ids, budget=2.0, hold=0.04)
        self.s["goal"][:, 0] = 0.5
        self.s["goal"][0, 2] = 0.2
        self.s["goal"][1, 2] = 2 * math.pi + 0.099
        out = self.r.step(self.s, 0)
        self.assertTrue(out["arrived"].all())
        self.assertEqual(out["success"].tolist(), [False, True])
        self.assertFalse(out["done"].any())
        self.s["goal"][0, 2] = 0.1
        out = self.r.step(self.s, 0)
        self.assertTrue(out["success"].all())
        self.s["forbidden"][0] = True
        out = self.r.step(self.s, 0)
        self.assertEqual(out["terminated"].tolist(), [True, False])
        self.assertEqual(out["truncated"].tolist(), [False, True])
        self.assertTrue(out["success"].all())
        self.r.reset(torch.tensor([1]), budget=3.0, hold=0.5)
        self.assertTrue(out["success"].all())  # returned tensors survive reset
        self.assertEqual(self.r.success.tolist(), [True, False])

    def test_single_frame_after_resume(self):
        old = dict(start=9000, hold_s=0.5, progress_weight=2.0)
        self.r.alignment = GoalAlignment.current(old, 9500)
        self.assertEqual(self.r.alignment, GoalAlignment(start=9000))
        self.assertEqual(old["hold_s"], 0.5)
        self.r.reset(self.ids, budget=0.04, hold=1.0)
        self.s["goal"][:, 0] = 0.5
        self.s["goal"][:, 2] = 0.101
        self.assertFalse(self.r.step(self.s, 9500)["done"].any())
        self.s["goal"][:, 2] = 0.1
        self.s["forbidden"][1] = True
        out = self.r.step(self.s, 9500)
        self.assertEqual(out["success"].tolist(), [True, False])
        self.assertEqual(out["terminated"].tolist(), [False, True])

    def test_goal_alignment_streak_resets_and_includes_last_budget_step(self):
        self.r.alignment = GoalAlignment(start=9000, hold_s=0.5)
        self.r.reset(self.ids, budget=1.0, hold=0.2)
        self.s["goal"][:, 0] = 0.5
        self.s["goal"][:, 2] = 0.1
        for _ in range(24):
            out = self.r.step(self.s, 9000)
            self.assertFalse(out["done"].any() or out["success"].any())
        self.s["goal"][0, 0] = 0.501
        self.s["yaw"][1] = -0.001
        self.r.step(self.s, 9000)
        self.assertTrue(self.r.pose_seen.all())
        self.assertEqual(self.r.pose_ticks.tolist(), [0, 0])
        self.s["goal"][:, 0] = 0.5
        self.s["yaw"].zero_()
        for _ in range(24):
            self.assertFalse(self.r.step(self.s, 9000)["done"].any())
        self.s["forbidden"][1] = True
        out = self.r.step(self.s, 9000)
        self.assertEqual(out["success"].tolist(), [True, False])
        self.assertEqual(out["truncated"].tolist(), [True, False])
        self.assertEqual(out["terminated"].tolist(), [False, True])
        self.r.reset(self.ids, budget=0.48, hold=1.0)
        self.s["forbidden"].zero_()
        for _ in range(24):
            out = self.r.step(self.s, 9000)
        self.assertTrue(out["truncated"].all())
        self.assertFalse(out["success"].any())

    def test_goal_alignment_signed_progress_and_goal_change(self):
        self.r.alignment = GoalAlignment(start=9000)
        self.r.reset(self.ids, budget=8.0, hold=1.0)
        self.s["goal"][:, 0] = 0.2
        self.s["goal"][:, 2] = torch.tensor([math.pi, -math.pi])

        def progress(deg):
            self.s["yaw"] = torch.tensor([math.pi, -math.pi]) + torch.deg2rad(torch.tensor(deg).float())
            self.r.step(self.s, 9000)
            return self.r.last_terms["goal_yaw_progress"] * self.r.dt

        zero = torch.zeros(2)
        torch.testing.assert_close(progress([15, -10]), zero)
        change = progress([10, -15])
        torch.testing.assert_close(change, torch.tensor([1.0, -1.0]) * math.radians(10.0))
        torch.testing.assert_close(progress([15, -10]), -change)
        self.s["goal"][1, 0] = 0.6
        self.r.replace_goal(self.ids[:1], 3.0)
        torch.testing.assert_close(progress([5, -5]), zero)
        self.s["goal"][1, 0] = 0.2
        torch.testing.assert_close(progress([5, -2]), zero)
        self.r.replace_goal(self.ids[:1], 3.0)
        self.assertEqual(self.r.pose_ticks.tolist(), [0, 1])
        self.assertEqual(self.r.pose_seen.tolist(), [False, True])
        self.assertEqual(self.r.hold_steps.tolist(), [50, 50])

    def test_failure_penalty_takes_priority_over_timeout(self):
        self.r.reset(self.ids, budget=0.02, hold=1.0)
        self.s["forbidden"][0] = True
        self.s["foot_impulse"] = torch.tensor([[0.0, 0.0], [0.0, 300.0]])
        out = self.r.step(self.s, 0)
        self.assertTrue(out["terminated"].all())
        self.assertFalse(out["truncated"].any())
        torch.testing.assert_close(out["stability"], torch.tensor([-1.0, -1.0]))
        torch.testing.assert_close(self.r.last_terms["nav_failure"], torch.tensor([-100.0, -100.0]))
        self.r.reset(self.ids, budget=1.0, hold=0.5)
        self.s["forbidden"].zero_()
        self.s["foot_impulse"].zero_()
        self.s["gravity"][0, 2] = -0.2
        self.s["q"][1, -1] = -1.05
        self.assertTrue(self.r.step(self.s, 0)["terminated"].all())

    def test_only_yaw_centering_stops_at_3200(self):
        self.s["q"][:, 0] = torch.tensor([0.75, -0.2])
        self.r.step(self.s, 3199)
        self.assertLess(self.r.last_terms["gaze_yaw"][0].item(), 0.0)
        for _ in range(59):
            self.r.step(self.s, 3200)
            self.assertFalse(self.r.last_terms["gaze_yaw"].any())
        self.s["xy"][:, 1] = 1.0
        self.r.step(self.s, 3200)
        torch.testing.assert_close(self.r.last_terms["gaze_yaw"], torch.tensor([0.0, -2.75 * 0.85**2]))

    def test_gaze_is_delayed_and_scored_against_old_yaw(self):
        self.s["q"][:, 0] = torch.tensor([0.75, -0.2])
        self.r.step(self.s, 0)
        self.assertAlmostEqual(self.r.last_terms["gaze_yaw"][0].item(), -25 * 0.75**2)
        self.s["q"][:, 0] = 0
        for _ in range(59):
            self.r.step(self.s, 5000)
            self.assertFalse(self.r.last_terms["gaze_yaw"].any())
        self.s["xy"][:, 1] = 1.0  # +90 deg, target clipped to .8
        self.r.step(self.s, 5000)
        torch.testing.assert_close(self.r.last_terms["gaze_yaw"], torch.tensor([0.0, -5 * 0.85**2]))
        self.r.replace_goal(self.ids, budget=2.0)
        self.s["action"][:, 1] = 0.5
        out = self.r.step(self.s, 5000)
        self.assertFalse(self.r.last_terms["gaze_yaw"].any())
        self.assertAlmostEqual(out["elapsed"][0].item(), 1.24)
        self.assertAlmostEqual(out["remaining"][0].item(), 0.99)
        self.r.replace_goal(self.ids, budget=2.0)
        self.r.reset(torch.tensor([0]), budget=2.0, hold=0.5)
        self.s["action"].zero_()
        self.r.step(self.s, 5000)
        torch.testing.assert_close(self.r.last_terms["smooth"], torch.tensor([0.0, -0.01]))

    def test_swing_schedule_and_edge_in_contact_only(self):
        self.s["foot_force"][:, 0, 2] = 0
        self.s["uncovered"][:, 0] = 1.0
        for _ in range(10):
            self.r.step(self.s, 0)
            self.assertFalse(self.r.last_terms["edge"].any())
        self.s["foot_force"][:, 0, 2] = 310
        self.r.step(self.s, 0)
        torch.testing.assert_close(self.r.last_terms["swing"], torch.tensor([0.2, 0.2]))
        torch.testing.assert_close(self.r.last_terms["edge"], torch.tensor([-3.0, -3.0]))
        self.r.step(self.s, 20_000)
        torch.testing.assert_close(self.r.last_terms["edge"], torch.tensor([-3.0, -3.0]))

    def test_downstairs_step_length(self):
        def frame(number, progress, update=0):
            self.s["stair_number"] = torch.tensor(number)
            self.s["stair_progress"] = torch.tensor(progress)
            self.s["stair_run"] = torch.tensor([0.4, 0.35])
            self.r.step(self.s, update)
            return self.r.last_terms["downstairs_step_length"] * 0.02

        z = torch.zeros(2)
        for _ in range(3):
            torch.testing.assert_close(frame([[0, -1], [0, -1]], [[-0.1, 0.0], [-0.1, 0.0]]), z)
        # Both events precede the three-frame skip gate.
        nums = [[0, 2], [0, 1]]
        pos = [[-0.1, 0.7], [-0.1, 0.3375]]
        torch.testing.assert_close(frame(nums, pos, 11600), torch.tensor([-0.225, 0.0]))
        torch.testing.assert_close(self.r.last_terms["downstairs_skip"], z)
        torch.testing.assert_close(frame([[0, -1], [0, -1]], pos), z)
        for _ in range(3):
            torch.testing.assert_close(frame(nums, pos), z)
        # Same-foot adjustment cannot reuse an old opposite support.
        torch.testing.assert_close(frame([[0, 3], [0, 2]], [[-0.1, 1.0], [0.0, 0.8]]), z)
        self.r.reset(self.ids[:1], 8.0, 1.0)
        torch.testing.assert_close(
            frame([[4, -1], [3, 2]], [[1.3, 0.0], [1.3, 0.8]], 20000), torch.tensor([0.0, -0.4])
        )
        torch.testing.assert_close(frame([[-1, -1], [-1, -1]], pos), z)

    def test_downstairs_skip_once_per_confirmed_landing(self):
        def three(numbers, update):
            self.s["stair_number"] = torch.tensor(numbers)
            self.s["stair_progress"] = self.s["stair_number"].float() * 0.4
            for _ in range(2):
                self.r.step(self.s, update)
                self.assertFalse(self.r.last_terms["downstairs_skip"].any())
            self.r.step(self.s, update)
            return self.r.last_terms["downstairs_skip"] * self.r.dt

        zero = torch.zeros(2)
        torch.testing.assert_close(three([[0, -1], [0, -1]], 0), zero)
        torch.testing.assert_close(three([[0, 1], [0, 2]], 0), torch.tensor([0.0, -0.10]))
        torch.testing.assert_close(three([[0, 1], [0, 2]], 0), zero)
        self.r.reset(self.ids[:1], 8.0, 1.0)
        torch.testing.assert_close(three([[4, -1], [5, 5]], 9000), torch.tensor([0.0, -0.40]))
        torch.testing.assert_close(three([[4, 3], [4, 5]], 9000), zero)
        self.s["foot_force"][:, :, 2] = torch.tensor([[-300.0, 100.0], [0.0, 0.0]])
        torch.testing.assert_close(three([[6, 6], [9, 9]], 9000), zero)
        torch.testing.assert_close(self.r.stair_stats[:2], torch.tensor([3.0, 2.0]))

    def test_under_tread_in_swing_and_stance(self):
        self.s["under_tread"][:] = torch.tensor([[1.0, 18.0], [9.0, 36.0]]) / 36
        self.s["foot_force"][0, 0] = 0.0
        out = self.r.step(self.s, 7852)
        expected = -3.0 * torch.tensor([19.0, 45.0]) / 36
        torch.testing.assert_close(self.r.last_terms["under_tread"], expected)
        torch.testing.assert_close(out["stability"], expected * self.r.dt)
        self.assertFalse(self.r.last_terms["edge"].any())

    def test_edge_is_proportional_per_contact_foot(self):
        self.s["uncovered"][:] = torch.tensor([[1.0, 18.0], [9.0, 36.0]]) / 36
        self.s["foot_force"][1, 1, 2] = 5.0  # exactly at threshold, no contact
        out = self.r.step(self.s, 10_000)
        expected = -3.0 * torch.tensor([19.0, 9.0]) / 36
        torch.testing.assert_close(self.r.last_terms["edge"], expected)
        torch.testing.assert_close(out["stability"], expected * self.r.dt)

    @unittest.skipUnless(
        DEFAULT_XML.is_file() and importlib.util.find_spec("mujoco"),
        "requires the xSIM Tiangong MJCF and MuJoCo",
    )
    def test_centroidal_quantities_against_mujoco(self):
        import mujoco as mj
        import numpy as np

        from tiangong_long.mujoco_sim import build_model
        from tiangong_long.robot import Robot

        robot = Robot()
        model = build_model(robot, [])
        d = mj.MjData(model)
        d.qpos[7:] = robot.q0.numpy()
        d.qvel[:] = np.random.default_rng(17).standard_normal(model.nv)
        mj.mj_forward(model, d)
        mj.mj_subtreeVel(model, d)
        mj.mj_energyVel(model, d)

        def t(x):
            return torch.tensor(x, dtype=torch.float32).unsqueeze(0)

        vel = d.cvel[1:, 3:] + np.cross(d.cvel[1:, :3], d.xpos[1:] - d.subtree_com[1])
        s = dict(
            body_pos=t(d.xpos[1:]),
            body_rot=t(d.xmat[1:].reshape(-1, 3, 3)),
            body_vel=t(vel),
            body_omega=t(d.cvel[1:, :3]),
        )
        p, h, e = _Inertias(robot.xml, "cpu")(s)
        np.testing.assert_allclose(p[0], robot.mass * d.subtree_linvel[1], atol=1e-4)
        np.testing.assert_allclose(h[0], d.subtree_angmom[1], atol=1e-4)
        # Rigid links exclude the reflected rotor energy included by MuJoCo.
        expected = d.energy[1] - 0.5 * np.sum(model.dof_armature * d.qvel**2)
        np.testing.assert_allclose(e[0], expected, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
