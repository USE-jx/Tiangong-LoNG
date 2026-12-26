"""Goal-conditioned Tiangong task with two reward channels and pre-reset final observations."""

import math

import torch

from .atlas import COLUMNS, Atlas
from .complex_mix import assign_columns
from .flat_mix import DOOR_X, WALL_DEPTH, door_width
from .rewards import LongRewards, wrap
from .robot import DEFAULT_XML, Robot, mv, rot_z
from .vision import Camera, tilt


def goal_features(delta, dyaw):
    d = delta.norm(dim=-1, keepdim=True)
    return torch.cat(
        (delta / (d.square() + 0.01).sqrt(), d.log1p(), dyaw[:, None].cos(), dyaw[:, None].sin()), 1
    )


def side_crossing(phase, local, yaw, level):
    """0 inside, 1 traversing sideways, -1 outside or missed. Re-enter to retry."""
    x, y = local.unbind(-1)
    before = x < DOOR_X - WALL_DEPTH / 2
    after = x > DOOR_X + WALL_DEPTH / 2
    crossed = after & (phase == 1)
    good = (phase >= 0) & (y.abs() <= door_width(level) / 2) & (yaw.cos().abs() <= 0.5)
    phase = torch.where(before, 0, torch.where(good & ~after, 1, -1))
    return phase, crossed


class LongEnv:
    def __init__(
        self,
        n,
        device="cpu",
        seed=42,
        backend="mujoco",
        xml=DEFAULT_XML,
        families=COLUMNS,
        levels=10,
        pools=12,
        first_level=0,
        randomize=True,
        flat_near=False,
        forward_stage=None,
        turn_weight=0.0,
        forward_weight=3.0,
        route_budget=False,
        preview_cols=None,
        phase_a=False,
    ):
        if backend == "mujoco":
            if torch.device(device).type != "cpu":
                raise ValueError("Use --backend isaac for GPU physics")
            from .mujoco_sim import MujocoSim as Physics
        elif backend == "isaac":
            from .isaac_sim import IsaacSim as Physics
        else:
            raise ValueError(backend)
        self.device = device
        self.randomize = randomize
        self.n = n
        self.motion_metrics = None
        self.update = 0
        self.robot = r = Robot(xml, device)
        self.pillar = set(families) == {"pillar"}
        self.pillar_course = self.pillar and forward_stage == 4
        self.forward_weight = forward_weight
        self.route_budget = route_budget
        self.uv_time_scale = 1.0
        self.turn_weight = turn_weight
        if turn_weight:
            self.prev_heading = torch.zeros(n, device=device)
        self.forward_stage = forward_stage
        if forward_stage:
            if not flat_near:
                raise ValueError("Forward curriculum requires clear flat terrain")
            self.forward_range, self.half_angle = {
                1: ((1.5, 3.0), 30),
                2: ((1.0, 4.0), 90),
                3: ((1.0, 4.0), 180),
                4: ((1.0, 8.0), 180),
            }[forward_stage]
        self.flat_near = flat_near
        self.atlas = Atlas(
            seed,
            device,
            families,
            levels,
            pools,
            first_level,
            clear_flat=flat_near and not self.pillar_course,
            large_flat=forward_stage == 4,
            preview_cols=preview_cols,
            phase_a=phase_a,
        )
        self.mixed = self.atlas.mixed
        if self.mixed:
            if not flat_near or forward_stage != 4:
                raise ValueError("Flat mix requires stage 4")
            self.clear_columns = torch.tensor([name == "clear" for name in families], device=device)
        self.sim = Physics(r, self.atlas, n, randomize, seed)
        self.cam = Camera(self.atlas, r, n, randomize)
        self.reward = LongRewards(
            n,
            r.names,
            r.q0,
            r.limits,
            r.max_t,
            velocity_limits=r.speed,
            xml=r.xml,
            mass=r.mass,
            device=device,
        )
        self.ids = torch.arange(n, device=device)
        self.col = (
            assign_columns(n, device, self.atlas.escape)
            if self.atlas.complex_mix and preview_cols is None
            else self.ids % len(families)
        )
        self.escape_metrics = None
        if self.atlas.escape:
            from .escape_metrics import EscapeMetrics

            self.escape_metrics = EscapeMetrics(self, families)
        self.level = torch.zeros_like(self.ids)
        self.has_side_exit = "side_exit" in families
        if self.has_side_exit:
            self.side_columns = torch.tensor([f == "side_exit" for f in families], device=device)
            self.side_phase = torch.zeros_like(self.ids)
            self.side_pass = torch.zeros(n, dtype=torch.bool, device=device)
        self.tid = self.col.clone()
        self.walking = self.ids < 0
        self.yaw_drill = torch.zeros_like(self.walking)

        def zeros(*shape):
            return torch.zeros(n, *shape, device=device)

        self.goal = zeros(3)
        self.switch = zeros()
        self.history = zeros(3, 31)
        self.delay = torch.zeros(n, 31, device=device, dtype=torch.long)
        self.gain = zeros(31) + 1.0
        self.strength = zeros(31) + 1.0
        self.bias = zeros(40)
        self.drift = zeros(3)
        self.prev = zeros(71)
        self.lag = zeros(71).bool()
        self.active, self.wind = zeros(), zeros()
        self.push_at, self.other_at = zeros(), zeros()
        self.push_end, self.other_end = zeros(), zeros()
        self.push = zeros(3)
        self.other = zeros(len(r.body), 6)
        self.phase = zeros(2)
        self.gust = zeros(2)
        self.link = torch.tensor([*range(1, 13), 23, 24, 30, 31], device=device)
        self.offset_scale = r.q0.new_tensor(
            [0.03] * 3 + [0.02] * 3 + [0.05] * 3 + [0.02] * 12 + [0.015] * 5 + [0.03] * 14
        )
        self.noise = r.q0.new_tensor([0.1] * 3 + [0.04] * 3 + [0.03] * 3 + [0.01] * 31 + [0.29] * 31)
        self.roll = torch.arange(4, device=device)[:, None, None]
        self.first_level = first_level

    def rand(self, *shape):
        return torch.rand(*shape, device=self.device)

    def _near_goal(self, ids, xy, yaw):
        if self.forward_stage:
            lo, hi = self.forward_range
            turn = (2 * self.rand(len(ids)) - 1) * math.radians(self.half_angle)
            bearing = yaw + turn
            unit = torch.stack((bearing.cos(), bearing.sin()), 1)
            local = xy - self.atlas.offsets[self.tid[ids], :2]
            room = (
                (self.atlas.half_extent - 0.15 - local * unit.sign()) / unit.abs().clamp_min(1e-6)
            ).amin(1)
            radius = lo + (room.clamp(lo, hi) - lo) * self.rand(len(ids))
            self.goal[ids, :2] = xy + unit * radius[:, None]
            self.goal[ids, 2] = wrap(bearing)
            return (2.5 * radius / 0.8).clamp_min(8.0) + turn.abs()
        # Reflect outward components near tile borders without shortening the radius.
        angle = self.rand(len(ids)) * 2 * math.pi
        direction = torch.stack((angle.cos(), angle.sin()), 1)
        local = xy - self.atlas.offsets[self.tid[ids], :2]
        direction = torch.where(local.abs() > 2.5, -local.sign() * direction.abs(), direction)
        self.goal[ids, :2] = xy + direction * (0.5 + 0.5 * self.rand(len(ids), 1))
        bearing = torch.atan2(direction[:, 1], direction[:, 0])
        return 8.0 + wrap(bearing - yaw).abs() + wrap(bearing - self.goal[ids, 2]).abs()

    def _mixed_goal(self, ids, xy, yaw, slot=None, switch=False):
        # Obstacles use endpoints from a geometrically feasible pair on this tile.
        # Clear columns keep the previous continuous bearing and radius sampler.
        delta = self.goal[ids, :2] - xy
        bearing = torch.atan2(delta[:, 1], delta[:, 0])
        self.goal[ids, 2] = bearing
        budget = (2.5 * delta.norm(dim=1) / 0.8).clamp_min(8.0) + wrap(bearing - yaw).abs()
        free = self.clear_columns[self.col[ids]]
        budget[free] = self._near_goal(ids[free], xy[free], yaw[free])
        if self.route_budget:
            from .route_budget import adjust_budget

            adjust_budget(self.atlas, self.tid[ids], slot, xy, yaw, self.goal[ids], budget, switch)
        return self._scale_uv_time(ids, budget)

    def _scale_uv_time(self, ids, seconds):
        if self.uv_time_scale == 1.0 or self.escape_metrics is None:
            return seconds
        # Preserve negative rejection sentinels when rejoining a route fails.
        return torch.where(
            self.escape_metrics.active[ids] & (seconds > 0), seconds * self.uv_time_scale, seconds
        )

    def _episode(self, ids):
        k = len(ids)
        a, r = self.atlas, self.robot
        tid = self.col[ids] + self.level[ids] * a.cols
        self.tid[ids] = tid
        task, slot = a.sample(tid, with_slot=True)
        xyz = task[:, :3] + a.offsets[tid]
        if self.flat_near and not self.pillar_course and not self.mixed:
            xyz[:, :2] = a.offsets[tid, :2]
        heading = task[:, 3]
        if self.mixed:
            heading = (2 * self.rand(k) - 1) * math.pi
            clear = self.clear_columns[self.col[ids]]
            xyz[clear, :2] = a.offsets[tid[clear], :2]
        # Jitter only where the footprint retains its support.
        candidate = xyz[:, :2] + (self.rand(k, 2) - 0.5) * 0.5
        if self.has_side_exit:
            fixed = self.side_columns[self.col[ids]]
            if self.escape_metrics is not None:
                fixed = fixed | self.escape_metrics.active[ids]
            # The tile already samples offset and heading as part of its curriculum.
            heading = torch.where(fixed, task[:, 3], heading)
            candidate = torch.where(fixed[:, None], xyz[:, :2], candidate)
            self.side_phase[ids] = 0
            self.side_pass[ids] = False
        h = a.lookup(tid, candidate[:, None] + a.spawn)
        valid = (h - xyz[:, 2:3]).abs().amax(1) < 0.025
        if a.complex_mix:
            radius = (candidate - a.offsets[tid, :2] - task[:, 4:6]).norm(dim=1)
            valid &= (a.extents[tid] > 4.0) | ((radius >= 1.0) & (radius <= 8.0))
        xyz[:, :2] = torch.where(valid[:, None], candidate, xyz[:, :2])
        xyz[:, 2] = torch.maximum(xyz[:, 2], a.lookup(tid, xyz[:, None, :2] + a.spawn).amax(1)) + 1.0
        mode = self.rand(k)
        if self.has_side_exit:
            mode = torch.where(fixed, 0.0, mode)
        walking = self.walking[ids] = mode < 0.8
        alignment = self.reward.alignment
        if alignment is not None:
            # Only repurpose part of the existing [.8, .9) in-place turn branch.
            # Forced obstacle courses use mode zero, so their sampling is unchanged.
            self.yaw_drill[ids] = (mode >= 0.8) & (mode < 0.8 + 0.1 * alignment.turn_share)
        self.goal[ids, :2] = torch.where(walking[:, None], task[:, 4:6] + a.offsets[tid, :2], xyz[:, :2])
        self.goal[ids, 2] = torch.where(mode >= 0.9, heading, task[:, 7])
        budget = torch.where(walking, task[:, 8], 8.0)
        if self.pillar_course:
            # Translate each sampled start/goal pair around the pillar. Short
            # approaches pass beside it so both endpoints have room to stand.
            chosen = ids[walking]
            origin = a.offsets[tid[walking], :2]
            budget[walking] = self._near_goal(chosen, origin, heading[walking])
            delta = self.goal[chosen, :2] - origin
            length = delta.norm(dim=1)
            side = torch.stack((-delta[:, 1], delta[:, 0]), 1) / length[:, None]
            offset = candidate[walking, 1] - task[walking, 1]
            offset = torch.where(
                length < 2.0, torch.where(offset < 0, offset - 1.0, offset + 1.0), offset
            )
            mid = origin + side * offset[:, None]
            xyz[walking, :2] = mid - 0.5 * delta
            self.goal[chosen, :2] = mid + 0.5 * delta
        if self.mixed:
            budget[walking] = self._mixed_goal(
                ids[walking], xyz[walking, :2], heading[walking], slot[walking]
            )
        self.reward.reset(ids, budget, 1 + 4 * self.rand(k))
        self.switch[ids] = torch.where(
            walking & (self.rand(k) < 0.25), budget * (0.15 + 0.35 * self.rand(k)), torch.inf
        )
        if self.has_side_exit:
            self.switch[ids] = torch.where(fixed, torch.inf, self.switch[ids])
        if self.escape_metrics is not None:
            self.escape_metrics.reset(ids, tid, task[:, :2], task[:, 4:6], heading)
        if self.pillar and not self.pillar_course:
            self.switch[ids] = torch.inf
        self.cam.reset(ids)
        self.history[ids] = r.q0
        self.drift[ids] = 0
        q = r.q0.expand(k, -1)
        if self.randomize:
            q = q * (0.8 + 0.4 * self.rand(k, 31))
            self.bias[ids] = (self.rand(k, 40) * 2 - 1) * self.offset_scale
            self.lag[ids] = self.rand(k, 71) < 0.5
            self.gain[ids] = 0.85 + 0.3 * self.rand(k, 31)
            self.strength[ids[:, None], r.ankle] = 0.85 + 0.2 * self.rand(k, 4)
            self.delay[ids] = torch.randint(3, (k, 1), device=self.device)
            self.delay[ids, 15:17] += torch.randint(1, 4, (k, 1), device=self.device)
            self.active[ids] = (self.rand(k) < 0.8).float()
            self.wind[ids] = self.active[ids] * (self.rand(k) < 0.5)
            self.phase[ids] = self.rand(k, 2) * 2 * math.pi
            self.gust[ids] = 0
            self.push_at[ids], self.other_at[ids] = 4 + self.rand(k) * 4, 3 + self.rand(k) * 7
            self.push_end[ids], self.other_end[ids] = 0, 0
        self.sim.reset(ids, tid, xyz, heading, q)

    def _loads(self):
        n, r = self.n, self.robot
        if not self.randomize:
            return self.other
        t = self.reward.elapsed
        push = t >= self.push_at
        angle = self.rand(n) * 2 * math.pi
        force = self.rand(n) * torch.where(self.rand(n) < 0.1, 75.0, 60.0)
        vec = torch.stack((angle.cos() * force, angle.sin() * force, angle * 0), 1)
        self.push = torch.where(push[:, None], vec, self.push)
        self.push_end = torch.where(push, t + 0.1 + self.rand(n) * 0.1, self.push_end)
        self.push_at += push * (4 + self.rand(n) * 4)
        event = t >= self.other_at
        self.other_end = torch.where(event, t + 0.1 + self.rand(n) * 0.1, self.other_end)
        self.other_at += event * (3 + self.rand(n) * 7)
        idx = self.link[torch.randint(len(self.link), (n, 3), device=self.device)]
        load = (self.rand(n, 3, 6) * 2 - 1) * self.goal.new_tensor([5.0, 5.0, 5.0, 1.0, 1.0, 1.0])
        load[:, :, 3:] *= torch.where(idx > 12, 0.5, 1.0)[:, :, None]
        load *= (torch.arange(3, device=self.device) < torch.randint(1, 4, (n, 1), device=self.device))[
            :, :, None
        ]
        pulses = torch.zeros_like(self.other).scatter_(1, idx[:, :, None].expand(-1, -1, 6), load)
        self.other = torch.where(event[:, None, None], pulses, self.other)
        ext = self.other * (t < self.other_end)[:, None, None]
        ext[:, r.torso, :3] += self.push * (t < self.push_end)[:, None]
        self.gust = torch.where(self.rand(n, 1) < 0.04, (self.rand(n, 2) * 2 - 1) * 3, self.gust)
        ext[:, r.torso, :2] += self.wind[:, None] * (2 * torch.sin(t[:, None] + self.phase) + self.gust)
        return ext * self.active[:, None, None]

    def _observe(self, s, ids, labels, fresh=False):
        k = len(ids)
        delta = mv(rot_z(-s["yaw"])[:, :2, :2], self.goal[ids, :2] - s["xy"])
        dyaw = self.goal[ids, 2] - s["yaw"]
        prop = torch.cat([s["lin_vel"], s["ang_vel"], s["gravity"], s["q"] - self.robot.q0, s["dq"]], 1)
        prev = self.reward.prev_action[ids]
        clean = torch.cat((prop, prev, goal_features(delta, dyaw)), 1)
        att = prop.new_zeros(k, 3)
        actor = clean
        enc_error = torch.zeros_like(s["q"])
        if self.randomize:
            self.drift[ids] = self.drift[ids] * 0.996 + torch.randn_like(att) * 0.000894
            att = self.drift[ids] + torch.randn_like(att) * 0.01 + self.bias[ids, 6:9]
            att[:, 2] = 0.0
            measured = prop + torch.randn_like(prop) * self.noise
            measured[:, :6] += self.bias[ids, :6]
            measured[:, 6:9] += mv(tilt(att), s["gravity"]) - s["gravity"]
            measured[:, 9:40] += self.bias[ids, 9:]
            if not fresh:
                delayed = torch.where(self.lag[ids], self.prev[ids], measured)
            else:
                delayed = measured
            self.prev[ids] = measured
            enc_error = delayed[:, 9:40] - prop[:, 9:40]
            perturb = (self.rand(k, 4) * 2 - 1) * (self.rand(k, 1) < 0.1)
            d = mv(rot_z(0.1 * perturb[:, 2])[:, :2, :2], delta) + 0.5 * perturb[:, :2]
            actor = torch.cat((delayed, prev, goal_features(d, dyaw + 0.1 * perturb[:, 3])), 1)
        depth, clean_depth = self.cam.observe(s, ids, labels["height"], att, enc_error, self.update)
        return dict(
            policy=actor,
            clean=clean,
            depth=depth,
            clean_depth=clean_depth,
            budget=self.reward.remaining[ids, None],
            **labels,
        )

    def _alignment_goals(self, ids, s):
        # Use torso FK after the randomized joint reset, in the same frame as the reward.
        cfg = self.reward.alignment
        chosen = self.yaw_drill[ids]
        u = 2.0 * self.rand(len(ids)) - 1.0
        angle = cfg.min_deg + u.abs() * (cfg.upper_deg(self.update) - cfg.min_deg)
        target = wrap(s["yaw"] + torch.where(u < 0, -angle, angle).deg2rad())
        self.goal[ids, :2] = torch.where(chosen[:, None], s["xy"], self.goal[ids, :2])
        self.goal[ids, 2] = torch.where(chosen, target, self.goal[ids, 2])

    def _reset(self, ids):
        self._episode(ids)
        raw = self.sim.read()
        s = {k: v[ids] for k, v in raw.items()}
        if self.reward.alignment is not None:
            self._alignment_goals(ids, s)
        if self.motion_metrics is not None:
            self.motion_metrics.reset(ids, s)
        if self.turn_weight:
            self.prev_heading[ids] = s["yaw"]
        if self.flat_near and not self.pillar_course and not self.mixed:
            walking = self.walking[ids]
            chosen = ids[walking]
            budget = self._near_goal(chosen, s["xy"][walking], s["yaw"][walking])
            self.switch[chosen] = torch.where(
                self.switch[chosen].isfinite(),
                budget * (0.15 + 0.35 * self.rand(len(chosen))),
                torch.inf,
            )
            self.reward.replace_goal(chosen, budget)
        labels = self.atlas.labels(self.tid[ids], s, self.robot)
        return self._observe(s, ids, labels, True)

    @torch.no_grad()
    def reset(self):
        return self._reset(self.ids)

    @torch.no_grad()
    def step(self, action):
        self.history = self.history.roll(1, 1)
        self.history[:, 0] = self.robot.targets(action)
        age = (self.delay[None] - self.roll + 3) // 4
        targets = self.history.gather(1, age.transpose(0, 1)).transpose(0, 1)
        gravity = min(1.0, 0.2 + 0.8 * self.update / 1000) if self.randomize else 1.0
        s = self.sim.step(targets, self.gain, self.strength, gravity, self._loads())
        labels = self.atlas.labels(self.tid, s, self.robot)
        local = s["xy"] - self.atlas.offsets[self.tid, :2]
        if self.escape_metrics is not None:
            contact = s["forbidden"].clone()
        s["forbidden"] |= (local.abs() >= self.atlas.extents[self.tid, None]).any(1) | (
            s["torso"][:, 2] - s["foot_pos"][:, :, 2].amin(1) < 0.55
        )
        s.update(goal=self.goal, action=action)
        if self.forward_stage or self.pillar:
            s["forward_walk"] = self.walking
            s["forward_weight"] = self.forward_weight
        if self.turn_weight:
            s.update(prev_heading=self.prev_heading, turn_weight=self.turn_weight)
        info = self.reward.step(s, self.update)
        if self.turn_weight:
            self.prev_heading.copy_(s["yaw"])
        info["walking"] = self.walking.clone()
        if self.reward.alignment is not None:
            # Snapshot before replacement/reset. Keep walking and drill denominators separate.
            info["yaw_drill"] = self.yaw_drill.clone()
            info["pose_seen"] = self.reward.pose_seen.clone()
            info["yaw_error"] = wrap(self.goal[:, 2] - s["yaw"]).abs()
        info["level"] = self.level + self.first_level
        info["distance"] = (s["xy"] - self.goal[:, :2]).norm(dim=1)
        if self.escape_metrics is not None:
            self.escape_metrics.observe(local, contact, info)
        if self.has_side_exit:
            # Monitor torso yaw through the throat. Never feed this flag to the policy.
            self.side_phase, crossed = side_crossing(self.side_phase, local, s["yaw"], info["level"])
            self.side_pass |= crossed & self.side_columns[self.col] & ~info["terminated"]
            info["side_pass"] = self.side_pass.clone()
        done = info["done"]
        if self.motion_metrics is not None:
            self.motion_metrics.observe(s, info)
        # Never change the goal of a truncated transition before computing its bootstrap.
        replace = (~done) & (~info["arrived"]) & (self.reward.elapsed >= self.switch)
        idx = replace.nonzero().flatten()
        if len(idx):
            if self.forward_stage:
                old_goal = self.goal[idx].clone()
            tid = self.tid[idx]
            task, slot = self.atlas.sample(tid, with_slot=True)
            self.goal[idx, :2] = task[:, 4:6] + self.atlas.offsets[tid, :2]
            self.goal[idx, 2] = task[:, 7]
            cap = self._scale_uv_time(idx, torch.where(self.atlas.maze[tid], 60.0, 40.0))
            delta = self.goal[idx, :2] - s["xy"][idx]
            bearing = torch.atan2(delta[:, 1], delta[:, 0])
            turns = wrap(bearing - s["yaw"][idx]).abs() + wrap(bearing - self.goal[idx, 2]).abs()
            straight = (2.5 * delta.norm(dim=1) / 0.8).clamp_min(8.0) + turns
            budget = torch.where(self.atlas.detour[tid], task[:, 8], straight)
            if self.mixed:
                budget = self._mixed_goal(idx, s["xy"][idx], s["yaw"][idx], slot, switch=True)
            elif self.flat_near:
                budget = self._near_goal(idx, s["xy"][idx], s["yaw"][idx])
            self.switch[idx] = torch.inf
            if self.forward_stage:
                ok = (self.goal[idx, :2] - self.atlas.offsets[tid, :2]).abs().amax(
                    1
                ) <= self.atlas.extents[tid] - 0.149
                if self.mixed:
                    radius = (self.goal[idx, :2] - s["xy"][idx]).norm(dim=1)
                    ok &= (radius >= 1.0) & (radius <= 8.0) & (budget > 0)
                if self.pillar_course:
                    ok &= (self.goal[idx, :2] - self.atlas.offsets[tid, :2]).norm(dim=1) >= 1.0
                self.goal[idx[~ok]] = old_goal[~ok]
                idx, budget, cap = idx[ok], budget[ok], cap[ok]
            self.reward.replace_goal(idx, torch.minimum(budget, cap - self.reward.elapsed[idx]))
        obs = self._observe(s, self.ids, labels)
        ids = done.nonzero().flatten()
        if len(ids):
            tr = info["truncated"]
            info["final_obs"] = {k: v[tr] for k, v in obs.items()}
            up = torch.where(info["arrived"][ids], 1, -1)
            self.level[ids] = (self.level[ids] + up * self.walking[ids]).clamp(0, self.atlas.levels - 1)
            initial = self._reset(ids)
            for k in obs:
                # Some no-noise tensors share storage, clone only when needed.
                obs[k][ids] = initial[k]
        return obs, torch.stack((info["stability"], info["navigation"]), 1), done, info
