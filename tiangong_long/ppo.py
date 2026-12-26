"""Two-horizon recurrent PPO for arXiv:2612.15247, Eqs. (5)-(7), Table S1."""

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.distributions import Normal

from .model import LongModel


@dataclass(frozen=True)
class PPOConfig:
    steps: int = 64
    epochs: int = 5
    minibatches: int = 4
    microbatch_envs: int = 64
    updates: int = 20_000
    gamma: tuple[float, float] = (0.95, 0.997)
    gae_lambda: tuple[float, float] = (0.95, 0.97)
    width: int = 512
    embedding: int = 256
    clip: float = 0.2
    value_clip: float = 0.5
    entropy: float = 0.015
    rec: float = 2.0
    sym: float = 0.5
    grad_clip: float = 1.0
    lr: float = 1e-3
    final_lr: float = 1.7e-5
    optimizer: str = "muon"
    copy_memory: float = 0.9

    def __post_init__(self):
        if (
            min(
                self.steps,
                self.epochs,
                self.minibatches,
                self.microbatch_envs,
                self.updates,
                self.width,
                self.embedding,
                self.lr,
                self.final_lr,
            )
            <= 0
        ):
            raise ValueError("Batch, network and learning-rate settings must be positive")
        if self.optimizer not in ("muon", "adam"):
            raise ValueError("optimizer must be muon or adam")
        if not 0 <= self.copy_memory <= 1:
            raise ValueError("copy_memory must be a probability")


def gae(
    rewards: Tensor,
    values: Tensor,
    done: Tensor,
    boundary_bootstrap: Tensor,
    last_value: Tensor,
    cfg: PPOConfig,
) -> tuple[Tensor, Tensor]:
    """Eq. 5. Shapes [T,B,2], [T,B], [B,2]. Physical failures have zero bootstrap.

    At a time limit or goal completion the value at the *final* observation
    replaces the next, post-reset value. No GAE trace ever crosses any reset.
    """
    gamma = rewards.new_tensor(cfg.gamma)
    trace = gamma * rewards.new_tensor(cfg.gae_lambda)
    next_values = torch.cat((values[1:], last_value.unsqueeze(0)))
    next_values = torch.where(done[..., None], boundary_bootstrap, next_values)
    delta = rewards + gamma * next_values - values
    adv = torch.empty_like(delta)
    tail = torch.zeros_like(last_value)
    for t in range(len(delta) - 1, -1, -1):
        tail = delta[t] + trace * tail.masked_fill(done[t, :, None], 0.0)
        adv[t] = tail
    return adv, values + adv


def clipped_surrogates(ratio: Tensor, advantage: Tensor, clip: float) -> Tensor:
    """Two separate clips before summation, including for opposing advantages."""
    raw = -advantage * ratio.unsqueeze(-1)
    clipped = -advantage * ratio.clamp(1 - clip, 1 + clip).unsqueeze(-1)
    return torch.maximum(raw, clipped).mean((0, 1))


class Muon(torch.optim.Optimizer):
    """Nesterov Muon with five Newton-Schulz steps, including flattened conv filters."""

    def __init__(self, parameters, lr):
        super().__init__(parameters, {"lr": lr, "momentum": 0.95})

    @staticmethod
    def orthogonalize(matrix):
        # Orient the thin dimension as rows to keep the Gram matrix small.
        transpose = matrix.size(0) > matrix.size(1)
        x = matrix.T if transpose else matrix
        x = x / (x.norm() + 1e-7)
        if x.is_cuda and torch.cuda.is_bf16_supported():
            x = x.bfloat16()
        for _ in range(5):
            a = x @ x.T
            x = 3.4445 * x + (-4.7750 * a + 2.0315 * (a @ a)) @ x
        return x.T if transpose else x

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "velocity" not in state:
                    state["velocity"] = torch.zeros_like(p)
                momentum = group["momentum"]
                velocity = state["velocity"].lerp_(p.grad, 1 - momentum)
                grad = p.grad.lerp(velocity, momentum).flatten(1)
                scale = math.sqrt(max(1.0, grad.size(0) / grad.size(1)))
                direction = self.orthogonalize(grad).reshape_as(p)
                p.add_(direction, alpha=-group["lr"] * scale)


def make_optimizers(model: LongModel, cfg: PPOConfig):
    if cfg.optimizer == "adam":
        return [torch.optim.Adam(model.parameters(), lr=cfg.lr)]
    # Keep output layers, learned spatial channels, norm/bias and log-std in Adam.
    output = {
        module[-1].weight
        for module in (
            model.actor.head,
            model.stability.head,
            model.navigation.head,
            model.decoder.output,
        )
    }
    muon, adam = [], []
    for name, p in model.named_parameters():
        use_muon = p.ndim >= 2 and p not in output and not name.endswith(".position")
        (muon if use_muon else adam).append(p)
    return [Muon(muon, cfg.lr), torch.optim.Adam(adam, lr=cfg.lr)]


class Rollout:
    """Time-major storage. No copies of critic histories are needed for replay."""

    def __init__(self, obs, actions, cfg, device):
        b, h = obs["policy"].shape[0], cfg.steps
        p = 14 + 3 * actions
        shapes = {
            "policy": (p,),
            "clean": (p,),
            "depth": (2, 40, 30),
            "clean_depth": (2, 40, 30),
            "height": (40, 30),
            "feet": (72,),
            "forces": (2,),
            "wide": (32, 32),
            "budget": (1,),
        }
        for key, shape in shapes.items():
            if tuple(obs[key].shape) != (b, *shape):
                raise ValueError(f"{key}: expected {(b, *shape)}, got {tuple(obs[key].shape)}")
        self.obs = {k: torch.empty(h, b, *s, device=device) for k, s in shapes.items()}
        self.action = torch.empty(h, b, actions, device=device)
        self.logp = torch.empty(h, b, device=device)
        self.value = torch.empty(h, b, 2, device=device)
        self.reward = torch.empty_like(self.value)
        self.done = torch.empty(h, b, dtype=torch.bool, device=device)
        self.bootstrap = torch.empty_like(self.value)
        self.initial = torch.empty(4, 2, b, cfg.width, device=device)
        # Only actors receive nonzero reset states; store sparse reset seeds.
        self.seed_index = torch.zeros_like(self.done, dtype=torch.long)
        self.seeds = []
        self.seed_count = 0
        self.packed = None

    def add_seeds(self, step, ids, seed):
        # Index zero represents a reset to empty memory.
        start = self.seed_count + 1
        self.seed_index[step, ids] = torch.arange(start, start + len(ids), device=ids.device)
        self.seed_count += len(ids)
        self.seeds.append(seed)

    def clear_seeds(self):
        self.seed_count = 0
        self.seed_index.zero_()
        self.seeds.clear()
        self.packed = None

    def reset_seeds(self, env_ids):
        # Pack once for all epochs. Avoid a GPU/host sync for each reset and
        # each minibatch when gathering variable-length lists of reset rows.
        if self.packed is None:
            zero = self.initial.new_zeros(2, 2, 1, self.initial.size(-1))
            self.packed = torch.cat([zero, *self.seeds], dim=2)
            self.seeds.clear()
        return self.packed[:, :, self.seed_index[:, env_ids]].permute(2, 0, 1, 3, 4)


class LongPPO:
    """Collect H steps with act/record, then update on whole recurrent sequences."""

    def __init__(
        self, obs, num_actions: int, cfg: PPOConfig, device, mirror_index, mirror_sign, neck_indices=None
    ):
        self.cfg, self.device = cfg, torch.device(device)
        self.batch = len(obs["policy"])
        self.neck = neck_indices
        self.model = LongModel(
            num_actions, cfg.width, cfg.embedding, mirror_index, mirror_sign, neck_indices
        ).to(self.device)
        self.optimizers = make_optimizers(self.model, cfg)
        self.rollout = Rollout(obs, num_actions, cfg, self.device)
        self.state = torch.zeros_like(self.rollout.initial)
        self.iteration = 0
        self.t = 0
        self.pending = False

    @torch.no_grad()
    def act(self, obs: dict[str, Tensor]) -> Tensor:
        if self.pending or self.t >= self.cfg.steps:
            raise RuntimeError("Expected record() or update(), not another action")
        r, t = self.rollout, self.t
        if t == 0:
            r.initial.copy_(self.state)
        for k, buf in r.obs.items():
            buf[t].copy_(obs[k])
        mean, value, self.state = self.model.step(obs, self.state)
        dist = Normal(mean, self.model.actor.log_std.exp(), validate_args=False)
        action = dist.sample()
        r.action[t].copy_(action)
        r.logp[t].copy_(dist.log_prob(action).sum(-1))
        r.value[t].copy_(value)
        self.pending = True
        return action

    @torch.no_grad()
    def record(self, rewards: Tensor, done: Tensor, truncated=None, final_obs=None):
        if not self.pending:
            raise RuntimeError("Call act() before recording a transition")
        if rewards.shape != (self.batch, 2) or done.shape != (self.batch,):
            raise ValueError("Expected rewards [B,2] and done [B]")
        r, t = self.rollout, self.t
        done = done.bool()
        r.reward[t].copy_(rewards)
        r.done[t].copy_(done)
        r.bootstrap[t].zero_()
        if truncated is not None:
            ids = truncated.bool().nonzero().flatten()
            if len(ids):
                if final_obs is None or not done[ids].all():
                    raise ValueError("Truncation requires done and pre-reset observations")
                if len(final_obs["clean"]) == self.batch:
                    final_obs = {k: v[ids] for k, v in final_obs.items()}
                if len(final_obs["clean"]) != len(ids):
                    raise ValueError("final_obs should contain all rows or just truncated rows")
                v, _ = self.model.values(final_obs, self.state[:, :, ids])
                r.bootstrap[t, ids] = v
        ids = done.nonzero().flatten()
        if len(ids):
            if self.batch > 1 and self.cfg.copy_memory:
                # Choose a different environment; preserve matching mirrored history.
                source = (ids + torch.randint(1, self.batch, ids.shape, device=ids.device)) % self.batch
                copy = torch.rand(len(ids), device=ids.device) < self.cfg.copy_memory
                seed = self.state[:2, :, source] * copy[None, None, :, None]
                self.state[:2, :, ids] = seed
                r.add_seeds(t, ids, seed)
            else:
                self.state[:2, :, ids] = 0.0
            self.state[2:, :, ids] = 0.0
        self.t += 1
        self.pending = False

    def _loss(self, ids, target, norm_adv):
        r, c = self.rollout, self.cfg
        obs = {k: v.index_select(1, ids) for k, v in r.obs.items()}
        mean, values, rec, sym = self.model.replay(
            obs, r.initial[:, :, ids], r.done[:, ids], r.reset_seeds(ids)
        )
        dist = Normal(mean, self.model.actor.log_std.exp(), validate_args=False)
        delta_logp = dist.log_prob(r.action[:, ids]).sum(-1) - r.logp[:, ids]
        ratio = delta_logp.exp()
        policy = clipped_surrogates(ratio, norm_adv, c.clip)
        entropy = dist.entropy().sum(-1).mean()
        old = r.value[:, ids]
        clipped_v = old + (values - old).clamp(-c.value_clip, c.value_clip)
        value = torch.maximum((values - target).square(), (clipped_v - target).square()).mean((0, 1))
        loss = policy.sum() - c.entropy * entropy + c.rec * rec + c.sym * sym + value.sum()
        approx_kl = (ratio.detach() - 1 - delta_logp.detach()).mean()
        stats = torch.stack((*policy, *value, rec, sym, entropy, approx_kl)).detach()
        return loss, stats

    def _apply(self):
        for module in (
            self.model.actor,
            self.model.stability,
            self.model.navigation,
            self.model.decoder,
        ):
            nn.utils.clip_grad_norm_(module.parameters(), self.cfg.grad_clip, error_if_nonfinite=True)
        for opt in self.optimizers:
            opt.step()
        with torch.no_grad():
            log_std = self.model.actor.log_std
            log_std.clamp_(math.log(1e-4), math.log(10.0))
            if self.neck is not None:
                floor = 0.15 * min(1.0, (6000 - self.iteration) / 1000.0)
                if floor > 0:
                    log_std[self.neck[0]].clamp_min_(math.log(floor))

    def update(self, obs: dict[str, Tensor]) -> dict[str, float]:
        r, c = self.rollout, self.cfg
        if self.pending or self.t != c.steps:
            raise RuntimeError(f"update() requires {c.steps} completed transitions")
        with torch.no_grad():
            last, _ = self.model.values(obs, self.state)
            adv, returns = gae(r.reward, r.value, r.done, r.bootstrap, last, c)
        progress = min(1.0, self.iteration / max(c.updates - 1, 1))
        lr = c.lr * (c.final_lr / c.lr) ** progress
        for opt in self.optimizers:
            for group in opt.param_groups:
                group["lr"] = lr
        totals = torch.zeros(8, device=self.device)
        for _ in range(c.epochs):
            order = torch.randperm(self.batch, device=self.device)
            for group in order.tensor_split(min(c.minibatches, self.batch)):
                a = adv[:, group]
                # Normalization is per mini-batch AND per channel, before any
                # memory-saving split, so a micro-batch cannot change the loss.
                norm = (a - a.mean((0, 1))) / a.std((0, 1), unbiased=False).clamp_min(1e-8)
                for opt in self.optimizers:
                    opt.zero_grad(set_to_none=True)
                for i, ids in enumerate(group.split(c.microbatch_envs)):
                    start = i * c.microbatch_envs
                    loss, stats = self._loss(ids, returns[:, ids], norm[:, start : start + len(ids)])
                    (loss * (len(ids) / len(group))).backward()
                    totals += stats * len(ids)
                self._apply()
        self.iteration += 1
        self.t = 0
        r.clear_seeds()
        names = (
            "policy_stab",
            "policy_nav",
            "value_stab",
            "value_nav",
            "reconstruction",
            "symmetry",
            "entropy",
            "approx_kl",
        )
        metrics = dict(zip(names, (totals / (c.epochs * self.batch)).tolist()))
        metrics.update(
            lr=lr,
            mean_std=self.model.actor.log_std.detach().exp().mean().item(),
            reward_stab=r.reward[..., 0].mean().item(),
            reward_nav=r.reward[..., 1].mean().item(),
        )
        return metrics

    def state_dict(self):
        """Save at update boundaries. Restoring starts freshly reset environments."""
        if self.t or self.pending:
            raise RuntimeError("Save checkpoints between updates")
        return {
            "model": self.model.state_dict(),
            "optimizers": [o.state_dict() for o in self.optimizers],
            "iteration": self.iteration,
            "config": asdict(self.cfg),
            "neck_indices": self.neck,
        }

    def load_state_dict(self, data):
        if self.t or self.pending:
            raise RuntimeError("Load checkpoints before collection")
        if data["config"]["optimizer"] != self.cfg.optimizer or data["neck_indices"] != self.neck:
            raise ValueError("Optimizer or neck layout mismatch")
        for k in ("action_idx", "action_sign"):
            if not torch.equal(data["model"][k].cpu(), getattr(self.model, k).cpu()):
                raise ValueError("Joint mirror layout changed")
        self.model.load_state_dict(data["model"])
        for opt, saved in zip(self.optimizers, data["optimizers"], strict=True):
            opt.load_state_dict(saved)
        self.iteration = int(data["iteration"])
        self.state.zero_()
