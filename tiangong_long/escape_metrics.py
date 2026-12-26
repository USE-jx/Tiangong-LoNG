"""Read-only U/V diagnostics, including episodes spanning multiple PPO rollouts."""

import torch


class EscapeMetrics:
    def __init__(self, env, families):
        self.groups = {}
        for name in dict.fromkeys(families):
            if name.removeprefix("terrain_") in ("barrier_u", "barrier_v"):
                self.groups[name] = torch.tensor([f == name for f in families], device=env.device)[
                    env.col
                ]
        self.active = torch.stack(list(self.groups.values())).any(0)
        self.geometry = torch.tensor(
            [
                [
                    getattr(t, "mouth_x", 0.0),
                    getattr(t, "half_width", 0.0),
                    getattr(t, "depth", 1.0),
                    float(t.family == "barrier_v"),
                ]
                for t in env.atlas.tiles
            ],
            device=env.device,
            dtype=torch.float32,
        )
        self.shape = self.geometry[env.col]
        self.totals = torch.zeros((env.n, 15), device=env.device)
        self.initial_distance, self.increase, self.time = self.totals.new_zeros(3, env.n)
        self.inside_start, self.forward, self.entered, self.escaped, self.flank = torch.zeros(
            (5, env.n), dtype=torch.bool, device=env.device
        )

    def reset(self, ids, tid, start, goal, heading):
        self.shape[ids] = self.geometry[tid]
        self.inside_start[ids] = start[:, 0] > self.shape[ids, 0]
        self.forward[ids] = self.inside_start[ids] & (heading.cos() >= 2**-0.5)
        self.entered[ids] = self.inside_start[ids]
        self.escaped[ids] = self.flank[ids] = False
        self.initial_distance[ids] = (start - goal).norm(dim=1)
        self.increase[ids] = self.time[ids] = 0.0

    def observe(self, local, contact, info):
        mouth, half, depth, taper = self.shape.unbind(1)
        x, y = local[:, 0] - mouth, local[:, 1].abs()
        inside = (x >= 0.0) & (x < depth) & (y < half * (1.0 - taper * x / depth))
        valid = ~info["terminated"]
        # An exterior spawn must first penetrate the mouth by at least 25 cm.
        self.entered |= inside & (x >= 0.25) & valid
        pending = self.entered & ~self.escaped & valid
        self.increase.copy_(
            torch.where(
                pending,
                torch.maximum(self.increase, info["distance"] - self.initial_distance),
                self.increase,
            )
        )
        crossing = pending & (x < -0.15) & (y < half)
        self.time.copy_(torch.where(crossing, info["elapsed"], self.time))
        self.escaped |= crossing
        self.flank |= (x >= -0.55) & (y > half) & valid & (~self.entered | self.escaped)
        ended = self.active & info["walking"] & info["done"]
        success = info["success"] & valid
        exterior = ~self.inside_start
        detour = info["level"] >= 2
        # Keep separate denominators for internal starts, external entries and bypasses.
        values = (
            self.inside_start,
            self.inside_start & self.escaped,
            self.time * self.inside_start,
            self.increase * self.inside_start,
            self.forward,
            self.forward & success,
            inside & contact,
            detour,
            detour & self.flank & info["arrived"] & valid,
            exterior,
            exterior & self.entered,
            exterior & self.entered & self.escaped,
            exterior & ~self.entered & success,
            self.inside_start & self.escaped & success,
            torch.ones_like(ended),
        )
        self.totals += torch.stack(values, 1) * ended[:, None]

    def flush(self):
        stats = {}
        for name, mask in self.groups.items():
            (
                inside,
                exits,
                seconds,
                increase,
                front,
                front_ok,
                collision,
                detours,
                around,
                outside,
                entered,
                recovered,
                bypass,
                solved,
                n,
            ) = self.totals[mask].sum(0).tolist()
            prefix = "escape/" + name + "/"
            stats.update(
                {
                    prefix + k: v
                    for k, v in dict(
                        ended=n,
                        inside=inside,
                        forward=front,
                        detour_episodes=detours,
                        exterior=outside,
                        entered_from_outside=entered,
                    ).items()
                }
            )
            for key, num, den in (
                ("escape_rate", exits, inside),
                ("escape_time", seconds, exits),
                ("max_goal_distance_increase", increase, inside),
                ("detour_rate", around, detours),
                ("forward_spawn_success", front_ok, front),
                ("collision_inside_rate", collision, n),
                ("entered_escape_rate", recovered, entered),
                ("bypass_success_rate", bypass, outside),
                ("escape_success_rate", solved, inside),
            ):
                if den:
                    stats[prefix + key] = num / den
        self.totals.zero_()
        return stats
