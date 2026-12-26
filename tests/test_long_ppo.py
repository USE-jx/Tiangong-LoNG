"""CPU-only synthetic trajectory checks. No simulator, robot, or training run."""

import math
import unittest

import torch

from tiangong_long.model import SRU, LongModel, reconstruction_loss
from tiangong_long.ppo import LongPPO, PPOConfig, clipped_surrogates, gae


def observations(b=3, actions=4):
    p = 14 + 3 * actions
    return dict(
        policy=torch.randn(b, p),
        clean=torch.randn(b, p),
        depth=torch.randn(b, 2, 40, 30),
        clean_depth=torch.randn(b, 2, 40, 30),
        height=torch.randn(b, 40, 30),
        feet=torch.randn(b, 72),
        forces=torch.randn(b, 2),
        wide=torch.randn(b, 32, 32),
        budget=torch.rand(b, 1),
    )


def learner(**kwargs):
    cfg = PPOConfig(width=16, embedding=8, steps=3, minibatches=1, epochs=1, **kwargs)
    return LongPPO(observations(), 4, cfg, "cpu", [1, 0, 2, 3], [-1, -1, -1, 1], (2, 3))


class TestLongPPO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(29)

    def test_gae_time_and_reset(self):
        cfg = PPOConfig()
        rewards = torch.ones(3, 2, 2)
        rewards[2] *= 10
        done = torch.tensor([[0, 0], [1, 1], [0, 0]], dtype=torch.bool)
        boot = torch.zeros_like(rewards)
        boot[1, 1] = 5.0  # truncation for env 1, true terminal for env 0
        ga, returns = gae(rewards, torch.zeros_like(rewards), done, boot, torch.ones(2, 2), cfg)
        g, lam = torch.tensor(cfg.gamma), torch.tensor(cfg.gae_lambda)
        torch.testing.assert_close(ga[0, 0], 1 + g * lam)
        torch.testing.assert_close(ga[0, 1], 1 + g * lam * (1 + g * 5))
        torch.testing.assert_close(ga[2, 0], 10 + g)
        torch.testing.assert_close(ga, returns)

    def test_opposing_surrogates_clipped_before_sum(self):
        result = clipped_surrogates(torch.tensor([[1.5]]), torch.tensor([[[1.0, -1.0]]]), 0.2)
        torch.testing.assert_close(result, torch.tensor([-1.2, 1.5]))

    def test_sru_s2(self):
        cell = SRU(9, 16)
        x, s = torch.randn(2, 9), torch.randn(2, 2, 16)
        y, state = cell(x, s)
        i, f, o, g = cell.gates(torch.cat((x, s[0]), -1)).chunk(4, -1)
        f = f.sigmoid()
        alpha = f.square() + 2 * i.sigmoid() * f * (1 - f)
        c = alpha * s[1] + (1 - alpha) * (cell.transform(x) * g).tanh()
        torch.testing.assert_close(state[1], c)
        torch.testing.assert_close(state[0], o.sigmoid() * c.tanh())
        torch.testing.assert_close(y, cell.norm(state[0]) + cell.residual(x))

    def test_no_privileged_leak_and_mirror(self):
        p = learner()
        obs = observations()
        pred, _, _ = p.model.step(obs, p.state)
        m = p.model.mirror(obs["policy"])
        torch.testing.assert_close(p.model.mirror(m), obs["policy"])
        torch.testing.assert_close(m[:, 1], -obs["policy"][:, 1])
        torch.testing.assert_close(m[:, 5], -obs["policy"][:, 5])
        torch.testing.assert_close(m[:, 9], -obs["policy"][:, 10])
        torch.testing.assert_close(m[:, -1], -obs["policy"][:, -1])
        for k in obs.keys() - {"policy", "depth"}:
            obs[k].add_(100)
        pred2, _, _ = p.model.step(obs, p.state)
        deployed, _ = p.model.actor(obs["policy"], obs["depth"], p.state[0])
        torch.testing.assert_close(pred, pred2)
        torch.testing.assert_close(pred, deployed)
        torch.testing.assert_close(p.model.actor.log_std.exp(), torch.tensor([1.0, 1.0, 0.3, 0.3]))

    def test_reconstruction_crop_and_missing(self):
        h = torch.randn(3, 40, 30)
        pred = h[:, 3:27, 5:25].clone()
        self.assertEqual(reconstruction_loss(pred, h).item(), 0.0)
        h[:, 1] = 500.0
        h[:, 4] = float("nan")
        self.assertEqual(reconstruction_loss(pred, h).item(), 0.0)
        h[:, 7] += 0.25
        self.assertGreater(reconstruction_loss(pred, h).item(), 0.0)

    def test_rollout_replay_and_optimizer(self):
        p = learner(copy_memory=1.0, microbatch_envs=2)
        before = {k: v.clone() for k, v in p.model.named_parameters()}
        obs = observations()
        for t in range(3):
            action = p.act(obs)
            self.assertEqual(action.shape, (3, 4))
            done = torch.tensor([t == 1, t == 0, t == 1])
            trunc = torch.tensor([False, False, t == 1])
            final = observations()
            with torch.no_grad():
                final_v, _ = p.model.values(final, p.state)
            p.record(torch.randn(3, 2), done, truncated=trunc, final_obs=final)
            if t == 1:
                torch.testing.assert_close(p.rollout.bootstrap[1, 2], final_v[2])
                self.assertEqual(p.rollout.bootstrap[1, 0].abs().sum().item(), 0.0)
                self.assertEqual(p.state[2:, :, done].abs().sum().item(), 0.0)
                self.assertGreater(p.state[:2, :, done].abs().sum().item(), 0.0)
            obs = observations()
        r = p.rollout
        ids = torch.tensor([2, 0])
        with torch.no_grad():
            means, values, _, _ = p.model.replay(
                {k: v[:, ids] for k, v in r.obs.items()},
                r.initial[:, :, ids],
                r.done[:, ids],
                r.reset_seeds(ids),
            )
            logp = (
                torch.distributions.Normal(means, p.model.actor.log_std.exp())
                .log_prob(r.action[:, ids])
                .sum(-1)
            )
            torch.testing.assert_close(values, r.value[:, ids])
            torch.testing.assert_close(logp, r.logp[:, ids])
        state = p.state.clone()
        metrics = p.update(obs)
        self.assertTrue(all(math.isfinite(x) for x in metrics.values()))
        torch.testing.assert_close(p.state, state)
        for key in (
            "actor.head.0.weight",
            "stability.head.0.weight",
            "navigation.head.0.weight",
            "decoder.memory.weight",
            "actor.log_std",
        ):
            self.assertFalse(torch.equal(before[key], p.model.state_dict()[key]), key)
        q = learner()
        q.load_state_dict(p.state_dict())
        self.assertEqual(q.iteration, 1)
        self.assertTrue(q.optimizers[0].state)
        self.assertTrue(q.optimizers[1].state)
        torch.testing.assert_close(q.model.state_dict(), p.model.state_dict())

    def test_microbatch_preserves_full_trajectory_loss(self):
        p = learner(copy_memory=1.0, optimizer="adam")
        for step in range(3):
            p.act(observations())
            p.record(torch.randn(3, 2), torch.tensor([step == 0, step == 1, step == 0]))
        ids = torch.tensor([2, 0, 1])
        target, advantage = torch.randn(3, 3, 2), torch.randn(3, 3, 2)
        with torch.no_grad():
            full, stats = p._loss(ids, target, advantage)
            x, sx = p._loss(ids[:2], target[:, :2], advantage[:, :2])
            y, sy = p._loss(ids[2:], target[:, 2:], advantage[:, 2:])
        torch.testing.assert_close(full, (2 * x + y) / 3)
        torch.testing.assert_close(stats, (2 * sx + sy) / 3)

    def test_tiangong_width_and_deterministic_action(self):
        model = LongModel(31, 512, 256, list(range(31)), [1] * 31, (15, 16))
        obs = observations(b=1, actions=31)
        self.assertEqual(obs["policy"].shape, (1, 107))
        with torch.no_grad():
            mean, values, state = model.step(obs, torch.zeros(4, 2, 1, 512))
        self.assertEqual(mean.shape, (1, 31))
        self.assertEqual(values.shape, (1, 2))
        self.assertEqual(state.shape, (4, 2, 1, 512))

    def test_size_and_involution_guards(self):
        with self.assertRaises(ValueError):
            LongModel(2, 16, 8, [1, 0], [1, -1], None)
        with self.assertRaises(ValueError):
            LongPPO(observations(actions=5), 4, PPOConfig(width=16), "cpu", [1, 0, 2, 3], [1, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
