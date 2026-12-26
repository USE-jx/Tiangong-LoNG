"""LoNG (arXiv 2612.15247), Eqs. 1, 3, 8 and Table S7, adapted to Tiangong 3.

The paper gives weights and names but not all penalty functions. See REWARDS.md
for the particular proxies, normalizations and thresholds used here.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor


def wrap(angle: Tensor) -> Tensor:
    return (angle + math.pi).remainder(2 * math.pi) - math.pi


def kernel(error: Tensor, scale: float) -> Tensor:
    return (1 + (error / scale).square()).reciprocal()


@dataclass(frozen=True)
class GoalAlignment:
    """Opt-in terminal yaw curriculum. The original position reward gate stays independent."""

    start: int
    ramp_updates: int = 250
    turn_share: float = 0.75
    min_deg: float = 10.0
    initial_max_deg: float = 20.0
    max_deg: float = 45.0
    hold_s: float = 0.02
    progress_weight: float = 2.0
    fine_deg: float = 20.0
    coarse_scale: float = 0.25

    @classmethod
    def current(cls, saved, update):
        """Keep the yaw curriculum when resuming, but use today's success duration."""
        config = dict(saved) if saved else {"start": update}
        config["hold_s"] = cls.hold_s
        return cls(**config)

    def upper_deg(self, update):
        fraction = min(1.0, max(0.0, (update - self.start) / self.ramp_updates))
        return self.initial_max_deg + fraction * (self.max_deg - self.initial_max_deg)

    def cost(self, error):
        # Signed differences telescope during continuous visits, including reversals.
        angle = error.abs().clamp_max(math.radians(self.max_deg))
        fine = angle.clamp_max(math.radians(self.fine_deg))
        return fine + self.coarse_scale * (angle - fine)


def turn_progress_rate(s, distance, dt):
    """Signed decrease in excess rear bearing error. Freeze line of sight
    across both headings so translation and goal switches earn no progress.
    """
    delta = s["goal"][:, :2] - s["xy"]
    bearing = torch.atan2(delta[:, 1], delta[:, 0])

    def excess(yaw):
        return (wrap(bearing - yaw).abs() - math.pi / 2).relu()

    return (excess(s["prev_heading"]) - excess(s["yaw"])) / dt * (distance > 0.5) * s["forward_walk"]


def forward_rate(s, distance):
    delta = s["goal"][:, :2] - s["xy"]
    axis = torch.stack((s["yaw"].cos(), s["yaw"].sin()), 1)
    alignment = ((axis * delta).sum(1) / distance.clamp_min(1e-6)).clamp(0, 1)
    ref = (distance - 0.5).clamp(0, 0.6)
    v = s["lin_vel"][:, 0]
    gain = torch.exp(-((v - ref) / 0.4).square()) - torch.exp(-(ref / 0.4).square())
    return s.get("forward_weight", 3.0) * gain.relu() * alignment * (distance > 0.5) * s["forward_walk"]


class _Inertias:
    """Compute whole-body quantities about the COM using nominal MJCF inertias."""

    def __init__(self, xml, device):
        links = ET.parse(xml).findall(".//worldbody//body/inertial")

        def read(key):
            values = [list(map(float, link.get(key).split())) for link in links]
            return torch.tensor(values, dtype=torch.float32, device=device)

        self.mass = read("mass")
        self.offset = read("pos")
        q = read("quat")  # MJCF w, x, y, z
        w, x, y, z = (q / q.norm(dim=-1, keepdim=True)).unbind(-1)
        r = torch.stack(
            [
                1 - 2 * (y * y + z * z),
                2 * (x * y - w * z),
                2 * (x * z + w * y),
                2 * (x * y + w * z),
                1 - 2 * (x * x + z * z),
                2 * (y * z - w * x),
                2 * (x * z - w * y),
                2 * (y * z + w * x),
                1 - 2 * (x * x + y * y),
            ],
            -1,
        ).reshape(-1, 3, 3)
        self.inertia = r @ torch.diag_embed(read("diaginertia")) @ r.transpose(-1, -2)

    def __call__(self, s):
        pos, rot, omega = s["body_pos"], s["body_rot"], s["body_omega"]
        offset = (rot @ self.offset.unsqueeze(-1)).squeeze(-1)
        vel = s["body_vel"] + torch.linalg.cross(omega, offset)
        # Subtract pelvis before reducing to retain precision on large atlases.
        centers = (pos - pos[:, :1]) + offset
        com = (centers * self.mass).sum(1, keepdim=True) / self.mass.sum()
        p = self.mass * vel
        spin = rot @ (self.inertia @ (rot.transpose(-1, -2) @ omega.unsqueeze(-1)))
        spin = spin.squeeze(-1)
        h = spin + torch.linalg.cross(centers - com, p)
        energy = 0.5 * (vel * p + omega * spin).sum((1, 2))
        return p.sum(1), h.sum(1), energy


class LongRewards:
    """Batched, stateful reward channels. Call reset before the first step.

    step consumes a *post-physics*, pre-reset state. Replacements keep episode
    dynamics and action histories. reset clears only the environments in ids.
    Time arguments are in seconds, in the same order as ids.
    """

    def __init__(
        self,
        n: int,
        joint_names: Sequence[str],
        nominal,
        limits,
        torque_limits,
        *,
        velocity_limits,
        xml=None,
        mass: float = 65.0,
        dt: float = 0.02,
        device="cpu",
    ):
        if not (0 < dt <= 0.6 and mass > 0):
            raise ValueError("Expected a positive mass and dt in (0, 0.6]")
        self.dt, self.mass = dt, mass
        self.yaw_center_until = 3200
        self.broad_weight = 0.5
        self.lag = round(1.2 / dt)
        self.cursor = 0
        self.neck_yaw = joint_names.index("head_yaw_joint")
        self.neck_pitch = joint_names.index("head_pitch_joint")
        j = len(joint_names)

        def const(values):
            return torch.as_tensor(values, device=device, dtype=torch.float32)

        self.nominal = const(nominal).reshape(j)
        self.lo, self.hi = const(limits).reshape(j, 2).unbind(-1)
        self.torque_limits = const(torque_limits).reshape(j).abs().clamp_min(0.1)
        self.velocity_limits = const(velocity_limits).reshape(j)
        self.inertias = _Inertias(xml, device) if xml is not None else None
        self.ankle = const([name.startswith("ankle") for name in joint_names])
        self.waist = const([name.startswith("waist") for name in joint_names])
        self.posture = const(
            [
                0.0
                if name.startswith("head")
                else 0.1
                if name.startswith(("hip", "knee", "ankle"))
                else 0.5
                if name.startswith("waist")
                else 0.25
                for name in joint_names
            ]
        )
        gated = {
            "hip_yaw": 0.25,
            "hip_roll": 0.5,
            "hip_pitch": 0.025,
            "knee": 0.025,
            "shoulder_pitch": 0.5,
        }
        self.posture_gate = const(
            [sum(v for k, v in gated.items() if name.startswith(k)) for name in joint_names]
        )

        def zeros(*shape):
            return torch.zeros(n, *shape, device=device)

        self.ticks = zeros().long()
        self.goal_ticks = zeros().long()
        self.budget_steps = zeros().long()
        self.hold_steps = zeros().long()
        self.captured_at = zeros().long()
        self.arrived = zeros().bool()
        self.success = zeros().bool()
        self.alignment = None
        self.pose_ticks = zeros().long()
        self.pose_seen = zeros().bool()
        self.prev_near = zeros().bool()
        self.prev_yaw_cost = zeros()
        self.prev_action, self.prev2_action = zeros(j), zeros(j)
        self.air_steps = zeros(2).long()
        self.stair_candidate = torch.full_like(self.air_steps, -1)
        self.stair_frames = torch.zeros_like(self.air_steps)
        self.last_tread = torch.full_like(self.ticks, -1)
        self.last_tread_pos = zeros()
        self.support_tread = torch.full_like(self.stair_candidate, -1)
        self.support_pos = zeros(2)
        self.scored_tread = torch.full_like(self.ticks, -1)
        self.stair_stats = torch.zeros(4, device=device)
        self.prev_force = zeros(2)
        self.prev_depression = zeros()
        self.prev_yaw_momentum = zeros()
        self.history = torch.zeros(self.lag, n, 4, device=device)
        self.last_terms: dict[str, Tensor] = {}

    @property
    def elapsed(self):
        return self.ticks * self.dt

    @property
    def remaining(self):
        return (1 - self.goal_ticks / self.budget_steps.clamp_min(1)).clamp(0, 1)

    def _steps(self, seconds):
        x = torch.as_tensor(seconds, device=self.ticks.device)
        return (x / self.dt).round().long().clamp_min(1)

    def replace_goal(self, ids, budget):
        self.goal_ticks[ids] = 0
        self.budget_steps[ids] = self._steps(budget)
        self.arrived[ids] = self.success[ids] = False
        self.captured_at[ids] = 0
        if self.alignment is not None:
            self.pose_ticks[ids] = 0
            self.pose_seen[ids] = self.prev_near[ids] = False
            self.prev_yaw_cost[ids] = 0.0
        # The old gaze buffer becomes valid only after all lag slots have
        # been overwritten, so no prior-goal sample can leak into Eq. 8.

    def reset(self, ids, budget, hold):
        self.replace_goal(ids, budget)
        self.support_tread[ids] = -1
        self.support_pos[ids] = 0
        self.scored_tread[ids] = -1
        self.stair_candidate[ids] = -1
        self.stair_frames[ids] = 0
        self.last_tread[ids] = -1
        self.last_tread_pos[ids] = 0
        self.hold_steps[ids] = self._steps(hold)
        for x in (
            self.ticks,
            self.prev_action,
            self.prev2_action,
            self.air_steps,
            self.prev_force,
            self.prev_depression,
            self.prev_yaw_momentum,
        ):
            x[ids] = 0

    def _gaze(self, s, update: int):
        xy, yaw, neck = s["xy"], s["yaw"], s["q"][:, self.neck_yaw]
        old = self.history[self.cursor]
        mid = self.history[(self.cursor + self.lag // 2) % self.lag]
        travel = xy - old[:, :2]
        # Eq. 8, with the turn-in-place and near-goal variants of S1.3.
        bearing = torch.atan2(travel[:, 1], travel[:, 0])
        turning = travel.square().sum(-1) < 0.10**2
        beta = wrap(torch.where(turning, mid[:, 2], bearing) - old[:, 2])
        dist = (s["goal"][:, :2] - old[:, :2]).norm(dim=-1)
        fade = (1 - dist / 0.5).clamp(0, 1)
        beta = wrap(beta + fade * wrap(s["goal"][:, 2] - old[:, 2] - beta))
        target = beta.clamp(-0.8, 0.8)
        error = ((old[:, 3] - target).abs() - 0.15).relu()
        hindsight = error.square() * (self.goal_ticks > self.lag)
        alpha = min(1.0, max(0.0, (update - 1000) / 4000))
        # Disable only the straight-ahead penalty. Keep the hindsight ramp unchanged.
        center = -25 * (1 - alpha) if update < self.yaw_center_until else 0.0
        penalty = center * neck.square() - 5 * alpha * hindsight
        old[:, :2] = xy
        old[:, 2] = yaw
        old[:, 3] = neck
        self.cursor = (self.cursor + 1) % self.lag
        return penalty

    def _downstairs_skip(self, s, com_vz):
        # Require three consecutive upward load samples on the same tread.
        # A swing, underside impact, or single edge tap cannot be the new support.
        tread = s["stair_number"].masked_fill(s["foot_force"][..., 2] <= 100.0, -1)
        consecutive = (tread >= 0) & (tread == self.stair_candidate)
        self.stair_frames = torch.where(consecutive, self.stair_frames + 1, (tread >= 0).long())
        self.stair_candidate = tread
        # If both feet settle together, count only the lower landing once.
        number, foot = tread.masked_fill(self.stair_frames < 3, -1).max(1)
        landed = (self.stair_frames == 3).any(1)
        pos = s["stair_progress"].gather(1, foot[:, None]).squeeze(1)
        drop = torch.where(landed & (self.last_tread >= 0), number - self.last_tread, 0)
        down = drop > 0
        self.stair_stats += torch.stack(
            (
                down.sum(),
                (drop > 1).sum(),
                ((pos - self.last_tread_pos).abs() * down).sum(),
                ((-com_vz).relu() * down).sum(),
            )
        )
        self.last_tread = torch.where(landed, number, self.last_tread)
        self.last_tread_pos = torch.where(landed, pos, self.last_tread_pos)
        return -5.0 * (drop - 1).clamp_min(0).float().square()

    def _downstairs_step_length(self, s):
        # Called after _downstairs_skip updates the per-foot contact counters.
        # Score the first loaded frame against the opposite stable support,
        # including landings that fail before three frames of support.
        tread = self.stair_candidate
        pos = s["stair_progress"]
        run = s["stair_run"][:, None]
        opposite = self.support_tread.flip(1)
        landing = (
            (self.stair_frames == 1)
            & (opposite >= 0)
            & (tread > opposite)
            & (opposite == self.last_tread[:, None])
            & (tread > self.scored_tread[:, None])
        )
        length = pos - self.support_pos.flip(1)
        excess = ((length - 1.25 * run) / (0.5 * run)).clamp(0.0, 2.0)
        cost = (excess.square() * landing).amax(1)
        # A toe bounce or brief unloading on this tread must not score again.
        self.scored_tread = torch.maximum(self.scored_tread, tread.masked_fill(~landing, -1).amax(1))
        stable = self.stair_frames == 3
        self.support_tread = torch.where(stable, tread, self.support_tread)
        self.support_pos = torch.where(stable, pos, self.support_pos)
        return -5.0 * cost

    def _contact_terms(self, s, force, peak, ramp):
        foot = s["foot_force"]
        contact = foot[..., 2].abs() > 5.0
        landing = contact & (self.air_steps > 0)
        swing = self.air_steps * self.dt
        self.air_steps = torch.where(contact, 0, self.air_steps + 1)
        vel2 = s["foot_vel"][..., :2].square().sum(-1)
        bw = self.mass * 9.81
        loading = (force - self.prev_force).relu() / bw * (self.ticks > 1)[:, None]
        self.prev_force.copy_(force)
        between = s["foot_pos"][:, 0] - s["foot_pos"][:, 1]
        lateral = between[:, 1] * s["yaw"].cos() - between[:, 0] * s["yaw"].sin()
        # Count each foot once per control step, even for a sustained impact.
        samples = s.get("foot_force_substeps", foot[:, None])
        stub = (samples[..., :2].norm(dim=-1) > 3 * samples[..., 2].abs() + 10).any(dim=1)
        return {
            "swing": 0.2 * (landing & (swing >= 0.20 - 1e-6) & (swing <= 0.30 + 1e-6)).sum(-1),
            "step_frequency": -0.1 * (landing & (swing < 0.20 - 1e-6)).sum(-1),
            "flight": -1.0 * ~contact.any(-1),
            "slip": -0.5 * (vel2 * contact).sum(-1),
            "torsion": -(0.04 + 0.16 * ramp) * (s["foot_yaw_rate"].square() * contact).sum(-1),
            "crossing": -3.0 * (lateral < 0),
            "clearance": -3.0 * ((0.08 - s["clearance"]).relu() * vel2.sqrt() * ~contact).sum(-1),
            "stub": -2.0 * stub.sum(-1),
            "force": -1.25 * (force / bw - 1.0).relu().square().sum(-1),
            "peak": -0.5 * (peak / bw - 2.0).relu().square().sum(-1),
            "loading": -0.2 * loading.square().sum(-1),
            "edge": -3.0 * (s["uncovered"] * contact).sum(-1),
            "under_tread": -3.0 * s["under_tread"].sum(-1),
            "self_contact": -2.0 * s["self_contact"],
            "knee_contact": -1.0 * s["knee_contact"],
            "bad_contact": -1.0 * s["bad_contact"],
        }

    backward_weight = -5.0

    def set_flat_uv_backward(self, columns, families, weight):
        mask = torch.tensor([f in ("barrier_u", "barrier_v") for f in families], device=columns.device)[
            columns
        ]
        self.backward_weight = torch.where(mask, float(weight), -5.0)
        return mask

    def _body_terms(self, s, ramp):
        v = s["lin_vel"]
        if self.inertias is None:
            p, h, energy = s["momentum"], s["angular_momentum"], s["kinetic_energy"]
        else:
            p, h, energy = self.inertias(s)
        p, h, energy = p / self.mass, h / self.mass, energy / self.mass
        rate = (h[:, 2] - self.prev_yaw_momentum) / self.dt * (self.ticks > 1)
        self.prev_yaw_momentum.copy_(h[:, 2])
        terms = {
            "tilt": -3.0 * s["gravity"][:, :2].square().sum(-1),
            "linear_momentum": -(0.01 + 0.09 * ramp) * p.square().sum(-1),
            "angular_momentum": -(0.25 + 2.25 * ramp) * h.square().sum(-1),
            "yaw_rate_change": -(0.5 + 4.5 * ramp) * rate.abs(),
            "kinetic": -0.25 * energy,
            "envelope": -0.25 * ramp * (v[:, :2].norm(dim=-1) - 1.6).relu().square(),
            "lateral": -1.0 * v[:, 1].square(),
            "backward": self.backward_weight * (-v[:, 0]).relu().square(),
        }
        if "stair_number" in s:
            terms["downstairs_skip"] = self._downstairs_skip(s, p[:, 2])
            if "stair_run" in s:
                terms["downstairs_step_length"] = self._downstairs_step_length(s)
        return terms

    def _joint_terms(self, s, ramp, pose, second, norm2, second2, excess):
        q, dq, tau = s["q"], s["dq"], s["torque"]
        deviation = (q - self.nominal).square()
        speed2 = dq.square()
        load = tau / self.torque_limits
        end_stop = (tau * (q - (self.lo + self.hi) * 0.5) > 0) & (excess > 0)
        depression_rate = (s["depression"] - self.prev_depression) / self.dt * (self.ticks > 1)
        self.prev_depression.copy_(s["depression"])
        return {
            "torque": -0.1 * load.square().sum(-1),
            "velocity": -1.25e-4 * speed2.sum(-1),
            "power": -0.025 * (tau * dq).abs().sum(-1) / self.mass,
            "motor_limit": -1.25e-4 * (dq.abs() - 0.9 * self.velocity_limits).relu().square().sum(-1),
            "ankle_torque": -0.25 * (load.square() * self.ankle).sum(-1),
            "position_limit": -5.0 * excess.sum(-1),
            "ankle_travel": -40.0 * (excess * self.ankle).sum(-1),
            "end_stop": -1.0 * (end_stop * self.ankle * load.abs()).sum(-1),
            "posture": -(deviation * self.posture).sum(-1),
            "posture_gate": -(deviation * self.posture_gate).sum(-1) * pose,
            "action": -0.005 * norm2,
            "smooth": -0.01 * second2,
            "waist": -0.002 * (speed2 * self.waist).sum(-1),
            "goal_motion": -(0.0025 + 0.0025 * ramp) * speed2.sum(-1) * pose,
            "goal_posture": -(0.05 + 0.45 * ramp) * deviation.sum(-1) * pose,
            "pitch": -2.0 * (s["depression"] - math.pi / 3).square(),
            "neck_rate": -0.05 * (dq[:, self.neck_yaw].square() + depression_rate.square()),
            "neck_smooth": -0.05
            * (second[:, self.neck_yaw].square() + second[:, self.neck_pitch].square()),
        }

    @torch.no_grad()
    def step(self, s: dict[str, Tensor], update: int) -> dict[str, Tensor]:
        self.ticks += 1
        self.goal_ticks += 1
        # S7 provides the endpoints but no dates for these ramps.
        ramp = min(1.0, max(0.0, update / 20_000))
        force = s["foot_force"].norm(dim=-1)
        peak = s.get("peak_force", force)
        impulse = s["foot_impulse"] if "foot_impulse" in s else force * self.dt
        excessive = (impulse > 8 * self.mass * 9.81 * self.dt).any(-1)
        raw_excess = torch.maximum(self.lo - s["q"], s["q"] - self.hi)
        ankle_invalid = ((raw_excess * self.ankle) > 0.03).any(-1)
        failure = s["forbidden"].bool() | excessive | ankle_invalid | (s["gravity"][:, 2] > -0.5)
        excess = (raw_excess + 0.025 * (self.hi - self.lo)).relu()

        distance = (s["goal"][:, :2] - s["xy"]).norm(dim=-1)
        error = wrap(s["goal"][:, 2] - s["yaw"])
        near = distance <= 0.5
        pose = near & (error.abs() <= 0.1 + 1e-6)
        valid = (self.goal_ticks <= self.budget_steps) & ~failure
        self.arrived |= near & valid
        if self.alignment is None:
            now = pose & valid & ~self.success
            self.captured_at = torch.where(now, self.goal_ticks, self.captured_at)
            self.success |= now
            held = self.success & (self.goal_ticks - self.captured_at >= self.hold_steps)
        else:
            # Count the first qualifying sample. No latched success after a single hit.
            self.pose_seen |= pose & valid
            self.pose_ticks = torch.where(pose & valid, self.pose_ticks + 1, 0)
            held = self.pose_ticks >= max(1, math.ceil(self.alignment.hold_s / self.dt))
            self.success = held
        expired = self.goal_ticks >= self.budget_steps
        truncated = (expired | held) & ~failure

        action = s["action"]
        second = action - 2 * self.prev_action + self.prev2_action
        norm2, second2 = action.square().sum(-1), second.square().sum(-1)
        self.prev2_action.copy_(self.prev_action)
        self.prev_action.copy_(action)
        gate = self.arrived | (self.budget_steps - self.goal_ticks < self.hold_steps)
        yaw_speed = s["ang_vel"][:, 2]
        still = kernel(s["lin_vel"].norm(dim=-1), 0.2) * kernel(yaw_speed, 0.3)
        nav = {
            "position": gate * (self.broad_weight * kernel(distance, 2.5) + 10 * kernel(distance, 0.25)),
            "heading": near * (0.25 * kernel(error, 1.5) + 15.0 * kernel(error, 0.1)),
            "turn": 2.0 * near * (error.abs() > 0.1) * (yaw_speed * error.sign()).clamp(0, 1),
            "still": 2.0 * pose * still,
            "gaze_yaw": self._gaze(s, update),
            "nav_smooth": -0.05 * second2,
            "nav_action": -0.005 * norm2,
            "nav_failure": -100.0 * failure,
        }
        if "forward_walk" in s and s.get("forward_weight", 3.0):
            nav["forward"] = forward_rate(s, distance)
        if "prev_heading" in s:
            nav["turn_progress"] = s["turn_weight"] * turn_progress_rate(s, distance, self.dt)
        if self.alignment is not None:
            cost = self.alignment.cost(error)
            current = near & valid
            nav["goal_yaw_progress"] = torch.where(
                current & self.prev_near,
                (self.prev_yaw_cost - cost) * (self.alignment.progress_weight / self.dt),
                0.0,
            )
            self.prev_yaw_cost = cost
            self.prev_near = current
        stab = self._contact_terms(s, force, peak, ramp)
        stab.update(self._body_terms(s, ramp))
        stab.update(self._joint_terms(s, ramp, pose, second, norm2, second2, excess))
        stab["stab_failure"] = -50.0 * failure
        self.last_terms = {**nav, **stab}  # weighted rates, before multiplying by dt
        return {
            "stability": sum(stab.values()) * self.dt,
            "navigation": sum(nav.values()) * self.dt,
            "terminated": failure,
            "truncated": truncated,
            "done": failure | truncated,
            "success": self.success.clone(),
            "arrived": self.arrived.clone(),
            "remaining": self.remaining,
            "elapsed": self.elapsed,
        }
