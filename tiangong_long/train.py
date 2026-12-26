"""Bounded probe or training. All model/optimizer checkpoints are written at PPO boundaries."""

import argparse
import hashlib
import json
import math
import random
import resource
import time
from dataclasses import asdict
from pathlib import Path

from .complex_mix import (
    COMPLEX,
    ESCAPE_COMPLEX,
    reset_new_escape_tasks,
    reset_new_side_exits,
    restore_levels,
)
from .flat_mix import MIX
from .terrain import COLUMNS, FAMILIES


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("isaac", "mujoco"), required=True)
    p.add_argument("--run", type=Path, required=True, help="new TensorBoard and checkpoint directory")
    p.add_argument("--resume", type=Path)
    p.add_argument("--rebalance-escape", action="store_true")
    p.add_argument("--xml", type=Path, help="xSIM tiangong3.xml with adjacent .urdf")
    p.add_argument("--device")
    p.add_argument("--num-envs", type=int)
    p.add_argument("--complex-mix", action="store_true")
    p.add_argument(
        "--escape-curriculum",
        action="store_true",
        help="Use the staged U/V tasks and extra flat U/V and side-exit slots",
    )
    p.add_argument("--flat-mix", action="store_true")
    p.add_argument("--families", nargs="+", choices=(*FAMILIES, "pillar", "side_exit"))
    p.add_argument("--forward-weight", type=float, default=3.0)
    p.add_argument("--broad-weight", type=float, default=0.5, help="Weight of the 2.5 m goal kernel")
    p.add_argument("--route-budget", action="store_true")
    p.add_argument(
        "--yaw-center-until",
        type=int,
        default=3200,
        help="First update without the neck yaw centering cost (5000 restores paper schedule)",
    )
    p.add_argument("--turn-weight", type=float, default=0.0)
    p.add_argument(
        "--goal-alignment",
        action="store_true",
        help="Practice near-goal turns, reward terminal yaw progress and accept one aligned frame",
    )
    p.add_argument("--forward-stage", type=int, choices=[1, 2, 3, 4], default=None)
    p.add_argument(
        "--flat-near",
        action="store_true",
        help="Clear flat ground, walking distances uniform in [0.5, 1] m",
    )
    p.add_argument("--levels", type=int)
    p.add_argument("--first-level", type=int, default=0)
    p.add_argument("--pools", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--microbatch-envs", type=int, default=32)
    p.add_argument("--updates", type=int, default=20000, help="absolute LR and run horizon")
    p.add_argument(
        "--limit", type=int, required=True, help="maximum updates to actually run in this process"
    )
    p.add_argument(
        "--train-seconds",
        type=float,
        help="Optional training time budget, save and stop at a complete PPO update",
    )
    p.add_argument("--optimizer", choices=["muon", "adam"], default="muon")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument(
        "--keep", type=int, default=2, help="number of rotating intermediate checkpoints (0 keeps all)"
    )
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument(
        "--no-randomization",
        action="store_true",
        help="no sensor/dynamics curriculum, full gravity, clean depth",
    )
    p.add_argument("--phase-a", action="store_true")
    p.add_argument("--flat-uv-backward", type=float, default=None)
    p.add_argument("--uv-time-scale", type=float, default=None)
    a = p.parse_args()
    if a.uv_time_scale is not None and not (a.phase_a and 0 < a.uv_time_scale < math.inf):
        p.error("UV time scale requires phase A and a finite positive value")
    if a.flat_uv_backward is not None and not a.phase_a:
        p.error("--flat-uv-backward requires phase A")
    if a.phase_a and not a.rebalance_escape:
        p.error("phase A requires --rebalance-escape")
    if a.rebalance_escape and not (a.resume and a.escape_curriculum and a.num_envs == 2048):
        p.error("--rebalance-escape needs --resume --escape-curriculum --num-envs 2048")
    if a.escape_curriculum and not (a.complex_mix and a.route_budget and a.pools == 12):
        p.error("--escape-curriculum requires --complex-mix --route-budget and 12 task slots")
    if a.train_seconds is not None and not (0 < a.train_seconds < math.inf):
        p.error("--train-seconds must be finite and positive")
    if a.complex_mix and not a.flat_mix:
        p.error("--complex-mix requires --flat-mix")
    if a.route_budget and not a.flat_mix:
        p.error("--route-budget requires --flat-mix")
    if a.forward_stage:
        a.flat_near = True
    if a.turn_weight and not a.forward_stage:
        p.error("--turn-weight requires a forward stage")
    if a.flat_mix:
        if a.forward_stage != 4 or a.families or a.levels not in (None, 10) or a.first_level:
            p.error("--flat-mix needs --forward-stage 4, ten levels and no family override")
        families = ESCAPE_COMPLEX if a.escape_curriculum else COMPLEX if a.complex_mix else MIX
        a.families, a.levels = list(families), 10
    elif a.forward_stage == 4 and a.families == ["pillar"]:
        if a.levels not in (None, 1) or a.first_level:
            p.error("Single pillar requires level zero")
        a.levels = 1
    elif a.flat_near:
        if a.families not in (None, ["flat"]) or a.levels not in (None, 1) or a.first_level:
            p.error("--flat-near requires a single level-0 flat tile")
        a.families, a.levels = ["flat"], 1
    gpu = a.backend == "isaac"
    if a.num_envs is None:
        a.num_envs = 2048 if gpu else 4
    if a.device is None:
        a.device = "cuda:0" if gpu else "cpu"
    if a.families is None:
        a.families = COLUMNS if gpu else ("flat", "ledge_up", "barrier_u", "maze")
    if a.levels is None:
        a.levels = 10 - a.first_level if gpu else min(2, 10 - a.first_level)
    if min(a.limit, a.num_envs, a.threads, a.save_every) < 1:
        p.error("counts must be positive")
    if a.run.exists():
        p.error("choose a new --run directory to avoid mixing results")
    return a


def run(a):
    import numpy as np
    import torch
    from torch.utils.tensorboard import SummaryWriter

    from .env import LongEnv
    from .motion_metrics import MotionMetrics
    from .ppo import LongPPO, PPOConfig
    from .robot import DEFAULT_XML, NECK

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    cuda = torch.device(a.device).type == "cuda"
    if cuda:
        torch.cuda.set_device(a.device)
        torch.cuda.reset_peak_memory_stats()

    def sync():
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    start = sync()
    cfg = PPOConfig(
        steps=a.steps,
        epochs=a.epochs,
        minibatches=a.minibatches,
        microbatch_envs=a.microbatch_envs,
        updates=a.updates,
        optimizer=a.optimizer,
    )
    env = LongEnv(
        a.num_envs,
        a.device,
        a.seed,
        a.backend,
        a.xml or DEFAULT_XML,
        a.families,
        a.levels,
        a.pools,
        a.first_level,
        not a.no_randomization,
        flat_near=a.flat_near,
        forward_stage=a.forward_stage,
        turn_weight=a.turn_weight,
        forward_weight=a.forward_weight,
        route_budget=a.route_budget,
        phase_a=a.phase_a,
    )
    env.reward.yaw_center_until = a.yaw_center_until
    env.reward.broad_weight = a.broad_weight
    r = env.robot
    saved = None
    if a.resume:
        saved = torch.load(a.resume, map_location=a.device, weights_only=True)
        if saved["joints"] != r.names:
            raise ValueError("Checkpoint joint order mismatch")
        if saved.get("phase_a") and not a.phase_a:
            raise ValueError("Phase A checkpoint requires explicit curriculum selection")
        env.update = saved["iteration"]
        if a.complex_mix:
            restore_levels(env.level, saved, a.levels)
        elif saved["level"].shape == env.level.shape:
            env.level.copy_(saved["level"].clamp(0, a.levels - 1))
        if saved.get("terrain_columns") is not None and not a.rebalance_escape:
            raise ValueError("Resume this allocation with --rebalance-escape")
        if a.rebalance_escape:
            from .complex_mix import rebalance_escape
            from .escape_metrics import EscapeMetrics

            if a.phase_a:
                from .phase_a import migrate

                columns, level_source, reset = migrate(saved)
            else:
                columns, level_source = rebalance_escape(saved)
            env.col.copy_(columns)
            env.tid.copy_(env.col)
            env.level.copy_(env.level[level_source.to(env.device)])
            if a.phase_a:
                env.level[reset.to(env.device)] = 0
                expected = saved["level"].clone()
                expected[reset.to(env.device)] = 0
                assert torch.equal(env.level, expected)
                print("Phase A reset / inherited", int(reset.sum()), int((~reset).sum()), flush=True)
            env.escape_metrics = EscapeMetrics(env, a.families)
        if env.has_side_exit:
            # Old checkpoints assigned this column to posts. Never inherit its level.
            reset_new_side_exits(env.level, env.side_columns[env.col], saved)
        if env.escape_metrics is not None:
            reset_new_escape_tasks(env.level, env.escape_metrics.active, saved)
    if a.phase_a:
        if a.uv_time_scale is None:
            a.uv_time_scale = saved.get("uv_time_scale", 1.0)
        env.uv_time_scale = a.uv_time_scale
        assert int(env.escape_metrics.active.sum()) == 496
        print(
            "UV time scale", env.uv_time_scale, "count", int(env.escape_metrics.active.sum()), flush=True
        )
        if a.flat_uv_backward is None:
            a.flat_uv_backward = saved.get("flat_uv_backward", -5.0)
        uv = env.reward.set_flat_uv_backward(env.col, a.families, a.flat_uv_backward)
        assert int(uv.sum()) == 352
        print(
            "Flat UV backward",
            a.flat_uv_backward,
            "count",
            int(uv.sum()),
            "other -5",
            int((~uv).sum()),
            flush=True,
        )
    if a.goal_alignment:
        from .rewards import GoalAlignment

        previous = saved.get("goal_alignment") if saved is not None else None
        alignment = GoalAlignment.current(previous, env.update)
        env.reward.alignment = alignment
    env.motion_metrics = MotionMetrics(env.n, env.device, env.reward.dt)
    obs = env.reset()
    if a.goal_alignment:
        ids = env.yaw_drill
        # Check the clean (pre-noise) observation and initial task assignment on the live simulator.
        error = torch.atan2(obs["clean"][ids, -1], obs["clean"][ids, -2]).abs().rad2deg()
        assert not (env.walking[ids] | env.switch[ids].isfinite()).any()
        assert (obs["clean"][ids, -3].abs() < 1e-5).all()
        assert (
            (error >= alignment.min_deg - 1e-3) & (error <= alignment.upper_deg(env.update) + 1e-3)
        ).all()
        print(
            "Goal alignment",
            asdict(alignment),
            "initial drills",
            len(error),
            "min/max deg",
            (error.min().item(), error.max().item()) if len(error) else None,
            flush=True,
        )
    if a.flat_near:
        delta = obs["clean"][env.walking, -3].expm1()
        if delta.numel():
            print(
                "Flat walking targets n/min/mean/max (m):",
                delta.numel(),
                delta.min().item(),
                delta.mean().item(),
                delta.max().item(),
                flush=True,
            )
    ppo = LongPPO(obs, len(r.names), cfg, a.device, r.mirror_index, r.mirror_sign, NECK)
    if saved is not None:
        ppo.load_state_dict(saved)
        del saved
    end = min(a.updates, ppo.iteration + a.limit)
    if end <= ppo.iteration:
        raise ValueError("Already at --updates horizon")
    a.run.mkdir(parents=True)
    meta = dict(
        args=vars(a),
        ppo=asdict(cfg),
        robot=str(r.xml),
        joints=r.names,
        asset_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (r.xml, r.urdf)},
        tiles=len(env.atlas.tiles),
        torch=str(torch.__version__),
        hardware=torch.cuda.get_device_name() if cuda else "CPU",
        parameters=sum(p.numel() for p in ppo.model.parameters()),
        buffers_mib=sum(v.numel() * v.element_size() for v in ppo.rollout.obs.values()) / 2**20,
    )
    if a.goal_alignment:
        meta["goal_alignment"] = asdict(alignment)
    if a.flat_mix:
        masks = {
            name: env.col.new_tensor([v == name for v in a.families], dtype=torch.bool)[env.col]
            for name in dict.fromkeys(a.families)
        }
        meta["env_counts"] = {name: int(mask.sum()) for name, mask in masks.items()}
        if env.escape_metrics is not None:
            meta["starting_levels_by_family"] = {
                name: torch.bincount(env.level[mask], minlength=a.levels).tolist()
                for name, mask in masks.items()
            }
        if a.rebalance_escape:
            meta["level_source"] = level_source.tolist()
            meta["terrain_columns"] = columns.tolist()
            if a.phase_a:
                assert torch.equal(env.level, expected)
                meta["reset_slots"] = reset.nonzero().flatten().tolist()
                meta["starting_levels"] = env.level.tolist()
        if a.complex_mix:
            meta["initial_levels"] = {
                name: torch.bincount(group, minlength=a.levels).tolist()
                for name, group in zip(
                    ("flat", "new"), (env.level[env.col < 20], env.level[env.col >= 20])
                )
            }
            print("Initial level histograms", meta["initial_levels"], flush=True)
        print("Mix environments", meta["env_counts"], flush=True)
        if a.route_budget:
            print(
                "Restored iteration / mean level",
                ppo.iteration,
                env.level.float().mean().item(),
                flush=True,
            )
            seconds = env.reward.budget_steps.float() * env.reward.dt
            print(
                "Initial walking time budgets (s)",
                {
                    name: round(seconds[mask & env.walking].mean().item(), 2)
                    for name, mask in masks.items()
                    if (mask & env.walking).any()
                },
                flush=True,
            )
    if a.forward_stage:
        meta["forward"] = dict(
            range_m=env.forward_range, half_angle_deg=env.half_angle, weight=a.forward_weight, std=0.4
        )
    if a.forward_stage or "pillar" in a.families or env.has_side_exit:
        for source in (
            "env",
            "rewards",
            "motion_metrics",
            "atlas",
            "terrain",
            "flat_mix",
            "complex_mix",
            "train",
            "route_budget",
            "escape",
            "escape_metrics",
            "ppo",
            "model",
            "vision",
            "robot",
            "isaac_sim",
            "phase_a",
        ):
            (a.run / (source + "_snapshot.py")).write_bytes(
                Path(__file__).with_name(source + ".py").read_bytes()
            )
    (a.run / "config.json").write_text(json.dumps(meta, default=str, indent=2, ensure_ascii=False))
    print(
        f"TensorBoard: {a.run.resolve()} | {meta['tiles']} tiles, {a.num_envs} envs, {meta['parameters']} parameters",
        flush=True,
    )
    init = sync() - start
    with SummaryWriter(str(a.run)) as tb, (a.run / "updates.jsonl").open("w") as log:
        for iteration in range(ppo.iteration, end):
            env.update = iteration
            t = sync()
            sums = torch.zeros(8, device=a.device)
            if a.goal_alignment:
                yaw_counts = torch.zeros(9, device=a.device)
            terms = {}
            if a.flat_mix:
                per_env = torch.zeros((env.n, 3), device=a.device)
            if env.has_side_exit:
                side_counts = torch.zeros(3, device=a.device)
            for rollout_step in range(cfg.steps):
                action = ppo.act(obs)
                obs, rewards, done, info = env.step(action)
                if a.route_budget and iteration == end - a.limit and rollout_step == 0:
                    if not a.forward_weight:
                        assert "forward" not in env.reward.last_terms
                    if not a.turn_weight:
                        assert "turn_progress" not in env.reward.last_terms
                    print("Active reward terms", sorted(env.reward.last_terms), flush=True)
                ppo.record(rewards, done, info["truncated"], info.get("final_obs"))
                walk = info["walking"] & done
                if a.goal_alignment:
                    drill = info["yaw_drill"] & done
                    near = info["walking"] & (info["distance"] <= 0.5) & ~info["terminated"]
                    timeout = walk & info["truncated"] & info["arrived"] & ~info["success"]
                    yaw_counts += torch.stack(
                        (
                            drill.sum(),
                            (drill & info["success"]).sum(),
                            info["yaw_drill"].sum(),
                            (walk & info["pose_seen"] & ~info["terminated"]).sum(),
                            (timeout & ~info["pose_seen"]).sum(),
                            (timeout & info["pose_seen"]).sum(),
                            near.sum(),
                            (info["yaw_error"] * near).sum(),
                            (near & (info["yaw_error"] <= 0.1 + 1e-6)).sum(),
                        )
                    )
                if env.has_side_exit:
                    ended = walk & env.side_columns[env.col]
                    passed = ended & info["side_pass"]
                    side_counts += torch.stack(
                        (
                            ended.sum(),
                            passed.sum(),
                            (passed & info["success"] & ~info["terminated"]).sum(),
                        )
                    )
                if a.flat_mix:
                    per_env += torch.stack((walk, walk & info["arrived"], walk & info["terminated"]), 1)
                sums += torch.stack(
                    (
                        done.sum(),
                        info["terminated"].sum(),
                        walk.sum(),
                        (walk & info["success"]).sum(),
                        (walk & info["arrived"]).sum(),
                        (done * info["elapsed"]).sum(),
                        info["distance"].mean(),
                        obs["clean_depth"][:, 1].mean(),
                    )
                )
                for key, value in env.reward.last_terms.items():
                    terms[key] = terms.get(key, 0.0) + value.mean()
            collect = sync() - t
            for field in (ppo.rollout.reward, ppo.rollout.action, ppo.rollout.value):
                if not torch.isfinite(field).all():
                    raise FloatingPointError("Nonfinite rollout")
            t = sync()
            stats = ppo.update(obs)
            learn = sync() - t
            stats = {"ppo/" + k: v for k, v in stats.items()}
            stats.update(env.motion_metrics.flush())
            if env.atlas.stairs is not None:
                down, skipped, length, descent = env.reward.stair_stats.tolist()
                env.reward.stair_stats.zero_()
                stats["stairs/down_landings"] = down
                if down:
                    stats["stairs/down_skip_rate"] = skipped / down
                    stats["stairs/down_step_length"] = length / down
                    stats["stairs/down_com_velocity"] = descent / down
            if env.escape_metrics is not None:
                stats.update(env.escape_metrics.flush())
            counts, fail, walk, success, arrived, duration, dist, seen = sums.tolist()
            if a.goal_alignment:
                drills, solved, active, hit, miss, lost, near, angle, aligned = yaw_counts.tolist()
                stats.update(
                    {
                        "alignment/drill_ended": drills,
                        "alignment/drill_active_mean": active / cfg.steps,
                        "alignment/drill_max_deg": alignment.upper_deg(iteration),
                        "alignment/walk_yaw_timeouts": miss,
                        "alignment/walk_hold_timeouts": lost,
                    }
                )
                if drills:
                    stats["alignment/drill_success_rate"] = solved / drills
                if walk:
                    stats["alignment/walk_pose_hit_rate"] = hit / walk
                    stats["alignment/walk_hold_success_rate"] = success / walk
                if near:
                    stats["alignment/walk_near_error_deg"] = math.degrees(angle / near)
                    stats["alignment/walk_near_aligned_fraction"] = aligned / near
            stats.update(
                {
                    "episode/ended": counts,
                    "episode/physical_failures": fail,
                    "walk/ended": walk,
                    "walk/successes": success,
                    "walk/arrivals": arrived,
                    "task/distance": dist / cfg.steps,
                    "task/mean_level": info["level"].float().mean().item(),
                    "vision/observed": seen / cfg.steps,
                    "time/init_s": init,
                    "time/collect_s": collect,
                    "time/learn_s": learn,
                    "time/steps_per_s": a.num_envs * cfg.steps / (learn + collect),
                    "time/process_s": sync() - start,
                    "memory/peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                }
            )
            if a.flat_mix:
                for name, mask in masks.items():
                    total, reached, failed = per_env[mask].sum(0).tolist()
                    stats[f"curriculum/{name}_level"] = env.level[mask].float().mean().item()
                    stats[f"mix/{name}_ended"] = total
                    if total:
                        stats[f"mix/{name}_arrival"] = reached / total
                        stats[f"mix/{name}_failure"] = failed / total
            if env.has_side_exit:
                num, passed, successes = side_counts.tolist()
                stats["side_exit/ended"] = num
                if num:
                    stats["side_exit/side_pass_rate"] = passed / num
                    stats["side_exit/side_success_rate"] = successes / num
            if counts:
                stats["episode/mean_duration_s"] = duration / counts
            if walk:
                stats["walk/success_rate"] = success / walk
            stats.update(
                zip(
                    ("reward/" + k for k in terms),
                    (torch.stack(list(terms.values())) * 0.02 / cfg.steps).tolist(),
                )
            )
            if cuda:
                stats.update(
                    {
                        "memory/peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                        "memory/peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                        "memory/device_used_mib": (
                            torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]
                        )
                        / 2**20,
                    }
                )
            if (
                not all(map(math.isfinite, stats.values()))
                or not torch.stack([p.detach().isfinite().all() for p in ppo.model.parameters()]).all()
            ):
                raise FloatingPointError("Nonfinite PPO metrics or parameters")
            step = ppo.iteration
            for key, value in stats.items():
                tb.add_scalar(key, value, step)
            tb.flush()
            print(json.dumps(dict(iteration=step, **stats)), file=log, flush=True)
            print(
                f"update {step}/{end} | {collect:.3f}s rollout, {learn:.3f}s optimizer | "
                f"{stats['time/steps_per_s']:.1f} steps/s | {int(fail)} failures, "
                f"{int(success)}/{int(walk)} walking goals | peak RSS {stats['memory/peak_rss_mib']:.0f} MiB",
                flush=True,
            )
            timed_out = a.train_seconds is not None and stats["time/process_s"] - init >= a.train_seconds
            if step % a.save_every == 0 or step == end or timed_out:
                tmp = a.run / "checkpoint.tmp"
                state = dict(
                    ppo.state_dict(), joints=r.names, level=env.level.cpu(), complex_mix=a.complex_mix
                )
                if a.goal_alignment:
                    state["goal_alignment"] = asdict(alignment)
                if env.has_side_exit:
                    state["side_exit_mask"] = env.side_columns[env.col].cpu()
                if env.escape_metrics is not None:
                    state["escape_curriculum"] = True
                if a.rebalance_escape:
                    state["terrain_columns"] = env.col.cpu()
                if a.phase_a:
                    state.update(
                        phase_a=True, flat_uv_backward=a.flat_uv_backward, uv_time_scale=a.uv_time_scale
                    )
                torch.save(state, tmp)
                tmp.replace(a.run / f"model_{step}.pt")
                if a.keep > 0 and step % a.save_every == 0 and step > a.keep * a.save_every:
                    old = a.run / f"model_{step - a.keep * a.save_every}.pt"
                    if old.exists():
                        old.unlink()
            if timed_out:
                print(f"Reached training time budget, saved at update {step}", flush=True)
                break


def main():
    a = parse()
    app = None
    if a.backend == "isaac":
        from isaaclab.app import AppLauncher

        app = AppLauncher(headless=True, device=a.device).app
    try:
        run(a)
    except BaseException:
        if app is not None:
            import sys
            import traceback

            traceback.print_exc()
            sys.stderr.flush()
            # Kit fast shutdown may replace a nonzero exit status.
            import os

            os._exit(1)
        raise
    finally:
        if app is not None:
            app.close(skip_cleanup=True)


if __name__ == "__main__":
    main()
