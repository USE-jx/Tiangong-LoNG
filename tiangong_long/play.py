"""Play a deterministic LoNG policy on clear ground, mixed terrains or a numbered U, V or side-exit course."""

import argparse
import time
from pathlib import Path


def play(app, args):
    import isaaclab.sim as sim
    import torch

    from .env import LongEnv
    from .model import Actor

    torch.set_grad_enabled(False)
    torch.manual_seed(91)
    dev = "cuda:0"
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    actor = Actor(107, 31, 256, 512, (15, 16))
    actor.load_state_dict({k[6:]: v for k, v in ck["model"].items() if k.startswith("actor.")})
    actor.to(dev).eval()
    from .complex_mix import ESCAPE_MIX
    from .flat_mix import MIX

    escape = (
        ck.get("escape_curriculum", False) if args.escape_curriculum is None else args.escape_curriculum
    )
    families = ESCAPE_MIX if escape else MIX
    if args.mix or args.grid:
        from .play_mix import run

        return run(app, args, actor, ck, families)
    case = next((i for i in (args.side_case, args.u_case, args.v_case) if i is not None), None)
    if case is None:
        env = LongEnv(
            1, dev, 91, "isaac", families=["flat"], levels=1, pools=1, randomize=False, flat_near=True
        )
        x, y = args.goal
        offset = (0.0, 0.0)
    else:
        family = (
            "side_exit"
            if args.side_case is not None
            else "barrier_v"
            if args.v_case is not None
            else "barrier_u"
        )
        # Retain the original case numbering for the two old U/V columns and first door.
        cols = [i for i, f in enumerate(MIX) if f == family]
        cols.extend(i for i, f in enumerate(families) if f == family and i not in cols)
        if not 0 <= case < len(cols) * 120:
            raise ValueError(f"{family} replay requires case 0..{len(cols) * 120 - 1}")
        col = cols[case // 120]
        level, slot = divmod(case % 120, 12)
        env = LongEnv(
            1,
            dev,
            42,
            "isaac",
            families=families,
            levels=10,
            pools=12,
            randomize=False,
            flat_near=True,
            forward_stage=4,
            route_budget=True,
        )
        env.col.fill_(col)
        if env.escape_metrics is not None:
            env.escape_metrics.active.fill_(family != "side_exit")
        tile = level * len(families) + col
        task = env.atlas.pool[tile, slot]
        origin = env.atlas.offsets[tile]
        offset = origin[:2].tolist()
        x, y = (task[4:6] + origin[:2]).tolist()
        print(
            f"{family} case {case}, level {level}, slot {slot}, col {col}, escape={escape}", flush=True
        )
    assert ck["joints"] == env.robot.names
    env.update = ck["iteration"]
    sim.DomeLightCfg(intensity=1800.0).func("/World/PlayLight", sim.DomeLightCfg(intensity=1800.0))
    marker = sim.SphereCfg(
        radius=0.075, visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.1, 1.0, 0.15))
    )
    marker.func("/World/PlayGoal", marker, translation=(x, y, 0.08))
    if case is None:
        env.sim.sim.set_camera_view(eye=(-3.6, -2.6, 3.4), target=(0.0, 0.0, 0.5))
    else:
        ox, oy = offset
        if args.side_case is not None:
            env.sim.sim.set_camera_view(eye=(ox + 1.5, oy - 3.0, 8.0), target=(ox + 0.75, oy, 0.4))
        else:
            env.sim.sim.set_camera_view(eye=(ox - 3.0, oy - 5.0, 9.0), target=(ox, oy, 0.4))
    print(f"Playing {env.update} | goal ({x}, {y}) m", flush=True)
    episodes = 0
    while app.is_running():
        if case is not None:
            env.level.fill_(level)
        env.reset()
        ids = env.ids
        xyz = torch.tensor([[0.0, 0.0, 1.0]], device=dev)
        heading = xyz[:, 0]
        budget = 10.0
        if case is not None:
            xyz[0, :2] = origin[:2] + task[:2]
            heading = task[3:4]
        env.sim.reset(ids, env.tid, xyz, heading, env.robot.q0[None])
        env.goal[0] = xyz.new_tensor([x, y, 0.0])
        if case is not None:
            budget = env._mixed_goal(ids, xyz[:, :2], heading, ids + slot)
        env.switch.fill_(torch.inf)
        env.walking.fill_(True)
        env.reward.reset(ids, budget, 2.0)
        s = env.sim.read()
        obs = env._observe(s, ids, env.atlas.labels(env.tid, s, env.robot), True)
        h = torch.zeros(2, 1, 512, device=dev)
        for _ in range(int(env.reward.budget_steps[0])):
            if not app.is_running():
                return
            start = time.perf_counter()
            action, h = actor(obs["policy"], obs["depth"], h)
            obs, _, done, info = env.step(action)
            if not args.headless:
                env.sim.sim.render()
                time.sleep(max(0.0, 0.02 - (time.perf_counter() - start)))
            if done.item():
                break
        episodes += 1
        print(
            f"Episode {episodes} finished: arrived={info['arrived'].item()} failed={info['terminated'].item()}",
            flush=True,
        )
        if args.side_case is not None:
            print("Sideways crossing:", info["side_pass"].item(), flush=True)
        if args.once:
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--goal", type=float, nargs=2, default=[0.75, 0.0], metavar=("X", "Y"))
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument("--mix", action="store_true")
    scene.add_argument(
        "--grid", choices=("stairs", "rough"), help="Nine complex terrains at a fixed level"
    )
    parser.add_argument("--level", type=int, choices=range(10), default=4)
    parser.add_argument("--steps", type=int, default=0, help="optional mixed-view step limit")
    parser.add_argument(
        "--escape-curriculum",
        action=argparse.BooleanOptionalAction,
        help="Override U/V curriculum selection from the checkpoint",
    )
    scene.add_argument("--side-case", type=int, help="side exit index 0..119, escape curriculum 0..239")
    scene.add_argument("--u-case", type=int, help="U course index 0..239, escape curriculum 0..479")
    scene.add_argument("--v-case", type=int, help="V course index 0..239, escape curriculum 0..479")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=args.headless, device="cuda:0").app
    try:
        play(app, args)
    finally:
        app.close(skip_cleanup=True)
