"""Recurrent policy, asymmetric critics and auxiliary losses for LoNG.

See arXiv:2612.15247, Table II, Eq. (9), S1.2 and Table S1.
Grid axes are (forward x, left y), channels are (height, observed).
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def head(inputs: int, layers: tuple[int, ...], outputs: int) -> nn.Sequential:
    modules = []
    for width in layers:
        modules.extend((nn.Linear(inputs, width), nn.ELU()))
        inputs = width
    modules.append(nn.Linear(inputs, outputs))
    return nn.Sequential(*modules)


class GridEncoder(nn.Module):
    """Local grid encoder. Critic-specific channels never enter the actor."""

    def __init__(self, channels: int, embedding: int):
        super().__init__()
        self.position = nn.Parameter(torch.zeros(1, 4, 40, 30))
        self.early = nn.Sequential(
            nn.Conv2d(channels + 4, 32, 3, 2, 1),
            nn.ELU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ELU(),
        )
        self.late = nn.Sequential(
            nn.Conv2d(64, 96, 3, 2, 1),
            nn.ELU(),
            nn.Conv2d(96, 32, 1),
            nn.Flatten(),
            nn.Linear(32 * 5 * 4, embedding),
            nn.LayerNorm(embedding),
        )
        self.skip = nn.Linear(channels * 40 * 30, embedding, bias=False)

    def forward(self, grid: Tensor) -> tuple[Tensor, Tensor]:
        early = self.early(torch.cat((grid, self.position.expand(len(grid), -1, -1, -1)), 1))
        return self.late(early) + self.skip(grid.flatten(1)), early


class SRU(nn.Module):
    """Spatially-enhanced recurrent unit from Eq. S2, not a Simple Recurrent Unit."""

    def __init__(self, inputs: int, width: int):
        super().__init__()
        self.gates = nn.Linear(inputs + width, 4 * width)
        self.transform = nn.Linear(inputs, width)
        self.residual = nn.Linear(inputs, width, bias=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, x: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        h, c = state.unbind(0)
        i, f, o, g = self.gates(torch.cat((x, h), -1)).chunk(4, -1)
        i, f = i.sigmoid(), f.sigmoid()
        forget = i * (1 - (1 - f).square()) + (1 - i) * f.square()
        candidate = (self.transform(x) * g).tanh()
        c = forget * c + (1 - forget) * candidate
        h = o.sigmoid() * c.tanh()
        return self.norm(h) + self.residual(x), torch.stack((h, c))


class Actor(nn.Module):
    def __init__(self, inputs: int, actions: int, embedding: int, width: int, neck_indices):
        super().__init__()
        self.encoder = GridEncoder(2, embedding)
        self.cell = SRU(inputs + embedding, width)
        self.head = head(width, (512, 256, 128), actions)
        std = torch.ones(actions)
        if neck_indices is not None:
            std[list(neck_indices)] = 0.3
        self.log_std = nn.Parameter(std.log())

    def forward(self, policy: Tensor, depth: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        """Deployable deterministic policy. State is [2, B, width]."""
        grid, _ = self.encoder(depth)
        features, state = self.cell(torch.cat((policy, grid), -1), state)
        return self.head(features), state


class Critic(nn.Module):
    def __init__(self, inputs: int, embedding: int, width: int, navigation: bool):
        super().__init__()
        self.navigation = navigation
        self.encoder = GridEncoder(3 if navigation else 1, embedding)
        # The wide map covers +/-3.2 m at 20 cm resolution. Keep it separate
        # from the 5 cm grid instead of conflating positions at different scales.
        if navigation:
            self.wide = nn.Sequential(
                nn.Conv2d(1, 16, 3, 2, 1),
                nn.ELU(),
                nn.Conv2d(16, 32, 3, 2, 1),
                nn.ELU(),
                nn.Flatten(),
                nn.Linear(32 * 8 * 8, 128),
                nn.LayerNorm(128),
            )
            self.cell = SRU(inputs + embedding + 72 + 1 + 128, width)
        else:
            self.cell = nn.LSTMCell(inputs + embedding + 72 + 2, width)
        self.head = head(width, (256, 128, 64), 1)

    def encode(self, obs: dict[str, Tensor]) -> Tensor:
        height = obs["height"].unsqueeze(1).nan_to_num(posinf=0.0, neginf=0.0)
        if self.navigation:
            grid, _ = self.encoder(torch.cat((height, obs["clean_depth"]), 1))
            extras = (obs["budget"], self.wide(obs["wide"].unsqueeze(1)))
        else:
            grid, _ = self.encoder(height)
            extras = (obs["forces"],)
        return torch.cat((obs["clean"], grid, obs["feet"], *extras), -1)

    def advance(self, x: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        if self.navigation:
            return self.cell(x, state)
        h, c = self.cell(x, (state[0], state[1]))
        return h, torch.stack((h, c))

    def forward(self, obs: dict[str, Tensor], state: Tensor) -> tuple[Tensor, Tensor]:
        features, state = self.advance(self.encode(obs), state)
        return self.head(features), state


class TerrainDecoder(nn.Module):
    """One choice of decoder for the two feature sources specified in S1.2."""

    def __init__(self, width: int):
        super().__init__()
        self.memory = nn.Linear(width, 16 * 6 * 5)
        self.local = nn.Conv2d(64, 16, 1)
        self.output = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            nn.ELU(),
            nn.ConvTranspose2d(16, 1, 4, 2, 1),
        )

    def forward(self, features: Tensor, early: Tensor) -> Tensor:
        mem = self.memory(features).reshape(-1, 16, 6, 5)
        # Map the decoder crop (x=3:27, y=5:25) to the second conv, stride 4.
        local = self.local(early)[:, :, 1:7, 1:6]
        return self.output(torch.cat((mem, local), 1)).squeeze(1)


def reconstruction_loss(pred: Tensor, height: Tensor) -> Tensor:
    """Spatial SmoothL1 on true heights and adjacent differences, including occluded cells."""
    target = height[:, 3:27, 5:25]  # [-.25,.95] x [-.5,.5] metres
    valid = torch.isfinite(target)
    target = torch.where(valid, target, 0.0)
    edge = torch.zeros_like(target)
    num, den = 0.0, 0.0
    for dim in (1, 2):
        left, right = (
            valid.narrow(dim, 0, valid.size(dim) - 1),
            valid.narrow(dim, 1, valid.size(dim) - 1),
        )
        pair = left & right
        grad = target.diff(dim=dim)
        jump = grad.abs() * pair
        # Paper gives thresholds, but no multipliers. Add one unit at each.
        weight = pair.float() + (jump > 0.02).float() + (jump > 0.05).float()
        error = F.smooth_l1_loss(pred.diff(dim=dim), grad, beta=0.025, reduction="none")
        num = num + (weight * error).sum((1, 2))
        den = den + weight.sum((1, 2))
        pad = (0, 0, 0, 1) if dim == 1 else (0, 1, 0, 0)
        opposite = (0, 0, 1, 0) if dim == 1 else (1, 0, 0, 0)
        edge = torch.maximum(edge, torch.maximum(F.pad(jump, pad), F.pad(jump, opposite)))
    weight = valid.float() + (edge > 0.02).float() + (edge > 0.05).float()
    error = F.smooth_l1_loss(pred, target, beta=0.05, reduction="none")
    height_loss = (weight * error).sum((1, 2)) / weight.sum((1, 2)).clamp_min(1)
    return (height_loss + num / den.clamp_min(1)).mean()


class LongModel(nn.Module):
    """State layout [4,2,B,H] = (actor, mirror actor, stab critic, nav critic) x (h,c)."""

    def __init__(
        self, actions: int, width: int, embedding: int, mirror_index, mirror_sign, neck_indices
    ):
        super().__init__()
        self.width = width
        inputs = 9 + actions * 3 + 5
        self.actor = Actor(inputs, actions, embedding, width, neck_indices)
        self.stability = Critic(inputs, embedding, width, navigation=False)
        self.navigation = Critic(inputs, embedding, width, navigation=True)
        self.decoder = TerrainDecoder(width)
        # lin vel, angular vel (axial), gravity, q-q0, qdot, prev action, goal.
        idx = torch.as_tensor(mirror_index, dtype=torch.long, device="cpu")
        sign = torch.as_tensor(mirror_sign, dtype=torch.float32, device="cpu")
        if (
            idx.shape != (actions,)
            or sign.shape != (actions,)
            or not torch.equal(idx.sort().values, torch.arange(actions))
            or not torch.equal(idx[idx], torch.arange(actions))
            or not torch.equal(sign.abs(), torch.ones_like(sign))
            or not torch.equal(sign, sign[idx])
        ):
            raise ValueError("Joint mirror must be an involutive signed permutation")
        self.register_buffer("action_idx", idx)
        self.register_buffer("action_sign", sign)
        self.register_buffer(
            "policy_idx",
            torch.cat(
                (
                    torch.arange(9),
                    *[idx + 9 + k * actions for k in range(3)],
                    torch.arange(inputs - 5, inputs),
                )
            ),
        )
        self.register_buffer(
            "policy_sign",
            torch.cat(
                (
                    torch.tensor([1.0, -1, 1, -1, 1, -1, 1, -1, 1]),
                    sign.repeat(3),
                    torch.tensor([1.0, -1, 1, 1, -1]),
                )
            ),
        )

    def mirror(self, policy: Tensor) -> Tensor:
        return policy.index_select(-1, self.policy_idx) * self.policy_sign

    def pair(self, obs: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        p, d = obs["policy"], obs["depth"]
        return torch.cat((p, self.mirror(p))), torch.cat((d, d.flip(-1)))

    def values(self, obs: dict[str, Tensor], state: Tensor) -> tuple[Tensor, Tensor]:
        s, hs = self.stability(obs, state[2])
        n, hn = self.navigation(obs, state[3])
        return torch.cat((s, n), -1), torch.stack((hs, hn))

    def step(self, obs: dict[str, Tensor], state: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # Carry the mirrored recurrent history through rollout boundaries too.
        p, d = self.pair(obs)
        mean, ha = self.actor(p, d, torch.cat((state[0], state[1]), 1))
        v, hv = self.values(obs, state)
        return mean.chunk(2)[0], v, torch.cat((torch.stack(ha.chunk(2, 1)), hv))

    def replay(self, obs: dict[str, Tensor], initial: Tensor, done: Tensor, actor_reset: Tensor):
        """BPTT over complete [T,B,...] trajectories. Preserve detached seeds at resets."""
        t, b = done.shape
        flat = {k: v.flatten(0, 1) for k, v in obs.items()}
        p, d = self.pair(flat)
        grid, early = self.actor.encoder(d)
        ax = torch.cat((p, grid), 1).view(2, t, b, -1).transpose(0, 1).reshape(t, 2 * b, -1)
        sx = self.stability.encode(flat).view(t, b, -1)
        nx = self.navigation.encode(flat).view(t, b, -1)
        ha = torch.cat((initial[0], initial[1]), 1)
        hs, hn = initial[2], initial[3]
        a, s, n = [], [], []
        for j in range(t):
            if j:
                reset = done[j - 1].view(1, b, 1)
                seed = torch.cat(actor_reset[j - 1].unbind(0), 1)
                ha = torch.where(reset.repeat(1, 2, 1), seed, ha)
                hs, hn = hs.masked_fill(reset, 0), hn.masked_fill(reset, 0)
            af, ha = self.actor.cell(ax[j], ha)
            sf, hs = self.stability.advance(sx[j], hs)
            nf, hn = self.navigation.advance(nx[j], hn)
            a.append(af)
            s.append(sf)
            n.append(nf)
        features = torch.stack(a)
        mean, mirrored = self.actor.head(features).chunk(2, 1)
        value = torch.cat(
            (self.stability.head(torch.stack(s)), self.navigation.head(torch.stack(n))), -1
        )
        target = mean.detach().index_select(-1, self.action_idx) * self.action_sign
        sym = F.mse_loss(mirrored, target)
        recon = self.decoder(features[:, :b].flatten(0, 1), early[: t * b])
        rec = reconstruction_loss(recon, flat["height"])
        return mean, value, rec, sym
