"""Single-checkpoint Isaac Lab evaluation on the 2,190 primary tasks."""

import argparse
import csv
from pathlib import Path

from .complex_mix import ESCAPE_COMPLEX as fs


def tasks():
    rows = [
        (c, level, k)
        for level in range(10)
        for c in (4, 7, 24, 25, 26, 27, 28, 29, 33, 34)
        for k in range(12)
    ]

    core = {c for c, _, _ in rows}
    rows.extend(
        (c, level, (level + c + 4 * j) % 12)
        for level in range(10)
        for c in range(len(fs))
        if c not in core
        for j in range(3)
    )
    return rows


def run(args):
    import torch

    from .env import LongEnv
    from .model import Actor
    from .rewards import GoalAlignment
    from .robot import NECK

    torch.set_grad_enabled(False)
    torch.manual_seed(91)
    dev = "cuda:0"
    rows = tasks()[args.start :][: args.count]
    n = len(rows)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    e = LongEnv(
        n,
        dev,
        42,
        "isaac",
        families=fs,
        levels=10,
        pools=12,
        randomize=False,
        flat_near=True,
        forward_stage=4,
        forward_weight=0.0,
        route_budget=True,
    )

    r = e.robot
    e.update = int(ck["iteration"])
    if ck["joints"] != r.names:
        raise ValueError("Checkpoint joint order mismatch")
    e.reward.alignment = GoalAlignment(start=0, hold_s=0.02)
    actor = Actor(107, 31, 256, 512, NECK)
    actor.load_state_dict({k[6:]: v for k, v in ck["model"].items() if k.startswith("actor.")})
    actor.to(dev).eval()
    e.col, e.level, slot = torch.tensor(rows, device=dev).T.contiguous()
    tid = e.tid = e.col + e.level * len(fs)
    ids = e.ids
    task = e.atlas.pool[tid, slot]
    off = e.atlas.offsets[tid]
    xyz = off + task[:, :3]
    xyz[:, 2] = (
        torch.maximum(xyz[:, 2], e.atlas.lookup(tid, xyz[:, None, :2] + e.atlas.spawn).amax(1)) + 1.0
    )
    e.goal[:, :2] = off[:, :2] + task[:, 4:6]
    diff = e.goal[:, :2] - xyz[:, :2]
    course = torch.tensor(
        [
            fs[c] in ("barrier_u", "barrier_v", "side_exit", "terrain_barrier_u", "terrain_barrier_v")
            for c, level, k in rows
        ],
        device=dev,
    )
    yaw = torch.where(course, task[:, 3], torch.atan2(diff[:, 1], diff[:, 0]))
    e.clear_columns.fill_(False)
    budget = e._mixed_goal(ids, xyz[:, :2], yaw, slot)
    uv_budget = torch.tensor(
        [fs[c].removeprefix("terrain_") in ("barrier_u", "barrier_v") for c, level, k in rows],
        device=dev,
    )
    budget[uv_budget] *= 2
    init = (
        torch.cat((task[:, :3], yaw[:, None], task[:, 4:6], e.goal[:, 2:], budget[:, None]), 1)
        .cpu()
        .tolist()
    )
    e.walking.fill_(True)
    q0 = r.q0.expand(n, -1)
    e.cam.reset(ids)
    e.sim.reset(ids, tid, xyz, yaw, q0)
    e.reward.reset(ids, budget, 2.0)
    s = e.sim.read()
    h = torch.zeros(2, n, 512, device=dev)
    live = torch.ones(n, dtype=torch.bool, device=dev)
    labels = e.atlas.labels(tid, s, r)

    result = torch.zeros(n, 4, device=dev)
    for step in range(int(e.reward.budget_steps.max()) + 2):
        active = ids[live]
        obs = e._observe(
            {k: v[active] for k, v in s.items()},
            active,
            {k: v[active] for k, v in labels.items()},
            step == 0,
        )
        a = torch.zeros(n, 31, device=dev)

        a[active], h[:, active] = actor(obs["policy"], obs["depth"], h[:, active])
        if step % 10 == 0:
            ix = ids[~live]
            if len(ix):
                e.sim.reset(ix, tid[ix], xyz[ix], yaw[ix], q0[ix])
        s = e.sim.step(r.targets(a).expand(4, -1, -1), e.gain, e.strength, 1.0, e._loads())
        labels = e.atlas.labels(tid, s, r)
        xy = s["xy"] - off[:, :2]
        s["forbidden"] |= (xy.abs() >= e.atlas.extents[tid, None]).any(1) | (
            s["torso"][:, 2] - s["foot_pos"][:, :, 2].amin(1) < 0.55
        )
        s.update(goal=e.goal, action=a)
        info = e.reward.step(s, e.update)
        if not (
            torch.isfinite(a).all() & torch.isfinite(xy).all() & torch.isfinite(info["stability"]).all()
        ):
            raise FloatingPointError(step)

        ended = live & info["done"]
        result[ended] = torch.stack(
            [
                info["success"] & ~info["terminated"],
                info["terminated"],
                info["arrived"],
                info["elapsed"],
            ],
            1,
        )[ended]
        live &= ~ended
        if not live.any():
            break
    if live.any():
        raise RuntimeError("Unfinished episodes")
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            "model family col level slot x y z yaw gx gy gyaw budget success failed arrived seconds".split()
        )
        for (c, level, k), initial, outcome in zip(rows, init, result.cpu().tolist()):
            writer.writerow([e.update, fs[c], c, level, k, *initial, *map(int, outcome[:3]), outcome[3]])
    print(f"Success {int(result[:, 0].sum())}/{n}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    if not 0 <= args.start < len(tasks()) or (
        args.count is not None and not 1 <= args.count <= len(tasks()) - args.start
    ):
        parser.error("invalid task range")
    if not args.checkpoint.is_file() or args.output.exists():
        parser.error("provide a checkpoint and a new output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, device="cuda:0").app
    try:
        run(args)
    finally:
        app.close(skip_cleanup=True)


if __name__ == "__main__":
    main()
