"""Matched deterministic Isaac flat-ground evaluation for the forward curriculum."""

import argparse
import json
from pathlib import Path


def passes(summary):
    return (
        summary["forward_rate"] >= 0.75
        and summary["arrival_rate"] >= 0.60
        and summary["failure_rate"] <= 0.10
        and min(summary["by_angle"].values()) >= 0.50
    )


def evaluate(checkpoint, stage, trace=None, rear=False):
    import math

    import torch

    from .env import LongEnv
    from .model import Actor
    from .motion_metrics import MotionMetrics

    torch.set_grad_enabled(False)
    torch.manual_seed(91)
    device = "cuda:0"
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    actor = Actor(107, 31, 256, 512, (15, 16))
    actor.load_state_dict({k[6:]: v for k, v in ck["model"].items() if k.startswith("actor.")})
    actor.to(device).eval()
    angles = [-30, 0, 30] if stage == 1 else [-90, -45, 0, 45, 90]
    if stage >= 3:
        angles = list(range(-180, 180, 45))
    distances = [1.5, 2.25, 3.0] if stage == 1 else [1.5, 2.5, 3.5]
    if stage == 4:
        distances = [1.5, 3.5, 5.0, 6.5, 8.0]
    pillar = stage == 5
    if pillar:
        distances = [4.0, 5.0, 6.0]
    if rear:
        assert stage == 4 and trace
        angles = [-180, -179, -175, -170, -160, -150, -135, 135, 150, 160, 170, 175, 179, 180]
        distances = [8.0]
    cases = [(a, r) for a in angles for r in distances]
    count = 32
    n = len(cases) * count
    e = LongEnv(
        n,
        device,
        91,
        "isaac",
        families=["pillar" if pillar else "flat"],
        levels=1,
        pools=1,
        randomize=False,
        flat_near=not pillar,
        forward_stage=None if pillar else stage,
    )
    assert ck["joints"] == e.robot.names
    e.update = ck["iteration"]
    e.reset()
    ids = e.ids
    q = e.robot.q0 * (0.8 + 0.4 * torch.rand(count, 31, device=device))
    q[0] = e.robot.q0
    xyz = torch.zeros(n, 3, device=device)
    xyz[:, 2] = 1.0
    e.sim.mult.fill_(1.0)
    angle, radius = torch.tensor(cases, device=device)[ids // count].unbind(1)
    yaw = angle * (math.pi / 180)
    heading = torch.zeros_like(yaw)
    if pillar:
        # Vary relative bearing by rotating the robot on the negative X side.
        heading = -yaw
        xyz[:, 0] = -radius / 2
        yaw = torch.zeros_like(yaw)
    e.sim.reset(ids, e.tid, xyz, heading, q.repeat(len(cases), 1))
    unit = torch.stack((yaw.cos(), yaw.sin()), 1)
    e.goal[:, :2] = xyz[:, :2] + unit * radius[:, None]
    e.goal[:, 2] = yaw
    budget = (2.5 * radius / 0.8).clamp_min(8.0) + (yaw - heading).abs()
    if rear:
        # Continue the same trajectory past the standard deadline for diagnosis.
        nominal_steps = e.reward._steps(budget)
        budget = budget + 12.0
    e.reward.reset(ids, budget, 2.0)
    s = e.sim.read()
    m = MotionMetrics(n, device, 0.02)
    m.reset(ids, s)
    obs = e._observe(s, ids, e.atlas.labels(e.tid, s, e.robot), True)
    hidden = torch.zeros(2, n, 512, device=device)
    alive = torch.ones(n, dtype=torch.bool, device=device)
    failed = torch.zeros_like(alive)
    arrived = torch.zeros_like(alive)
    captured = torch.zeros_like(alive)
    progressed = torch.zeros_like(alive)
    hit = torch.zeros_like(alive)
    frames = []
    for _ in range(int(e.reward.budget_steps.max().item())):
        action, hidden = actor(obs["policy"], obs["depth"], hidden)
        s = e.sim.step(e.robot.targets(action).expand(4, -1, -1), e.gain, e.strength, 1.0, e._loads())
        if pillar:
            hit |= alive & (s["forbidden"] | s["bad_contact"] | s["knee_contact"])
        s["forbidden"] |= (s["xy"].abs() >= e.atlas.half_extent).any(1) | (
            s["torso"][:, 2] - s["foot_pos"][:, :, 2].amin(1) < 0.55
        )
        s.update(goal=e.goal, action=action)
        labels = e.atlas.labels(e.tid, s, e.robot)
        info = e.reward.step(s, e.update)
        info["walking"] = alive
        m.observe(s, info)
        if trace:
            # Sample zero in each case starts at the nominal joint configuration.
            landed = (m.ground == 2) & m.pending & m.seen
            frames.append(
                torch.cat(
                    [
                        s["xy"],
                        s["yaw"][:, None],
                        s["foot_pos"][:, :, :2].flatten(1),
                        landed,
                        alive[:, None],
                        s["foot_pos"][:, :, 2],
                    ],
                    1,
                )[:: 1 if rear else count].clone()
            )
        # Require both positive body-frame travel and displacement toward the assigned target.
        along = ((s["body_pos"][:, 0, :2] - m.start) * unit).sum(1)
        progressed |= alive & (m.stable >= 10) & (m.forward_m >= 1.0) & (along >= 1.0)
        arrived |= alive & info["arrived"]
        captured |= alive & info["success"]
        failed |= alive & info["terminated"]
        alive = alive & ~info["done"]
        obs = e._observe(s, ids, labels)
        if not alive.any():
            break
    if trace:
        import numpy as np

        extra = {}
        if rear:
            extra = dict(
                nominal_steps=nominal_steps.cpu().numpy(),
                q=q.cpu().numpy(),
                goals=e.goal.cpu().numpy(),
                failed=failed.cpu().numpy(),
                arrived=arrived.cpu().numpy(),
                iteration=ck["iteration"],
            )
        np.savez_compressed(trace, cases=cases, frames=torch.stack(frames).cpu().numpy(), **extra)
    forward = progressed & ~failed & (m.forward_m > 0)

    def rate(mask):
        return float(mask.float().mean().item())

    def report(mask):
        return dict(
            nonfoot_contact_rate=rate(hit[mask]) if pillar else None,
            clean_arrival_rate=rate((arrived & ~failed & ~hit)[mask]),
            forward_rate=rate(forward[mask]),
            arrival_rate=rate(arrived[mask]),
            failure_rate=rate(failed[mask]),
            pose_rate=rate(captured[mask]),
            mean_body_m=m.forward_m[mask].mean().item(),
            mean_steps=m.steps[mask].mean().item(),
        )

    result = report(ids)
    result.update(
        iteration=int(ck["iteration"]),
        stage=stage,
        n=n,
        by_angle={str(a): rate(forward[angle == a]) for a in angles},
        cases={f"{a}/{r}": report((angle == a) & (radius == r)) for a, r in cases},
    )
    if rear:
        result["extra_seconds"] = 12
    else:
        result["passed"] = passes(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("stage", type=int, choices=[1, 2, 3, 4, 5])
    parser.add_argument("output", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--rear", action="store_true")
    args = parser.parse_args()
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, device="cuda:0").app
    try:
        result = evaluate(args.checkpoint, args.stage, args.trace, args.rear)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
        print("EVALUATION", result, flush=True)
    finally:
        app.close(skip_cleanup=True)
