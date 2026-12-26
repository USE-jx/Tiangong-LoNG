"""Read-only rollout diagnostics. Keep per-episode history across PPO updates."""

import torch


class MotionMetrics:
    def __init__(self, n, device, dt):
        self.dt = dt

        def zeros(*shape):
            return torch.zeros(n, *shape, device=device)

        self.start = zeros(2)
        self.support = zeros(2, 2)
        self.advance = zeros(2)
        self.air = zeros(2)
        self.ground = zeros(2)
        self.seen = zeros(2).bool()
        self.pending = zeros(2).bool()
        self.last = zeros()
        self.previous = zeros(2)
        self.steps = zeros()
        self.stable = zeros()
        self.reached = zeros().bool()
        self.prev_xy = zeros(2)
        self.forward_m = zeros()
        self.forward_reached = zeros().bool()
        self.totals = torch.zeros(11, device=device)

    def reset(self, ids, s):
        self.start[ids] = s["body_pos"][:, 0, :2]
        self.prev_xy[ids] = self.start[ids]
        for buf in (
            self.forward_m,
            self.forward_reached,
            self.support,
            self.advance,
            self.air,
            self.ground,
            self.seen,
            self.pending,
            self.last,
            self.previous,
            self.steps,
            self.stable,
            self.reached,
        ):
            buf[ids] = 0

    @torch.no_grad()
    def observe(self, s, info):
        walk = info["walking"]
        valid = walk & ~info["terminated"]
        xy = s["body_pos"][:, 0, :2]
        direction = torch.nn.functional.normalize(s["goal"][:, :2] - xy, dim=1)
        speed = (direction * s["body_vel"][:, 0, :2]).sum(1)

        feet = s["foot_pos"][:, :, :2]
        contact = s["foot_force"][:, :, 2].abs() > 5
        self.pending = contact & torch.where(self.ground == 0, self.air >= 3, self.pending)
        self.air = torch.where(contact, 0, self.air + 1)
        self.ground = torch.where(contact, self.ground + 1, 0)
        landed = (self.ground == 2) & self.pending & self.seen
        self.seen |= self.ground >= 2
        side = landed[:, 0].float() - landed[:, 1].float()
        single = (side != 0) & valid
        alternate = single & (side * self.last < 0)
        point = torch.where(landed[:, :1], feet[:, 0], feet[:, 1])
        forward = torch.stack((s["yaw"].cos(), s["yaw"].sin()), 1)
        length = ((point - self.previous) * forward).sum(1).abs()
        self.previous = torch.where(single[:, None], point, self.previous)
        self.last = torch.where(single, side, self.last)
        self.steps += alternate

        # Integrate only swing displacements, ignoring translation during stance.
        swing = ((feet - self.support) * landed[:, :, None]).sum(1)
        self.advance += 0.5 * swing * single[:, None]
        self.support = torch.where((self.ground >= 2)[:, :, None], feet, self.support)
        delta = xy - self.start
        along = (self.advance * torch.nn.functional.normalize(delta, dim=1)).sum(1)
        steady = (
            valid
            & (s["gravity"][:, 2] < -0.85)
            & (self.steps >= 2)
            & (delta.norm(dim=1) >= 1.0)
            & (along >= 0.8)
        )
        self.stable = torch.where(steady, self.stable + 1, 0)
        self.reached |= self.stable >= round(0.2 / self.dt)
        velocity = s["body_vel"][:, 0, :2]
        vx = (velocity * forward).sum(1)
        vy = velocity[:, 1] * forward[:, 0] - velocity[:, 0] * forward[:, 1]
        self.forward_m += ((xy - self.prev_xy) * forward).sum(1) * valid
        self.prev_xy.copy_(xy)
        self.forward_reached |= (self.stable >= round(0.2 / self.dt)) & (self.forward_m >= 1.0)
        ended = walk & info["done"]
        self.totals += torch.stack(
            (
                speed * valid,
                valid,
                alternate,
                length * alternate,
                ended,
                ended & self.reached,
                vx * valid,
                vy * valid,
                valid & (vx < 0),
                (direction * forward).sum(1) * valid,
                ended & self.forward_reached,
            )
        ).sum(1)

    def flush(self):
        velocity, frames, steps, length, ended, reached, vx, vy, back, align, passed = (
            self.totals.tolist()
        )
        self.totals.zero_()
        stats = {}
        if frames:
            stats["motion/body_forward_velocity"] = vx / frames
            stats["motion/body_lateral_velocity"] = vy / frames
            stats["motion/backward_ratio"] = back / frames
            stats["motion/goal_alignment"] = align / frames
            stats["motion/goal_velocity"] = velocity / frames
            stats["gait/step_frequency"] = steps / (frames * self.dt)
            stats["gait/step_length"] = length / max(1, steps)
        if ended:
            stats["motion/forward_walk_1m_rate"] = passed / ended
            stats["motion/walk_1m_rate"] = reached / ended
        return stats
