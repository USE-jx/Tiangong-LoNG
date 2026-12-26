"""Nine synchronized terrain views, with independent episode resets."""

import time

import isaaclab.sim as sim
import torch
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

from .env import LongEnv
from .flat_mix import MIX
from .rewards import wrap
from .route_budget import adjust_budget


class Preview(LongEnv):
    def _episode(self, ids):
        self.tid[ids] = self.col[ids]
        tid = self.tid[ids]
        slot = self.rounds[ids] % 12
        task = self.atlas.pool[tid, slot]
        origin = self.atlas.offsets[tid]
        xyz = origin + task[:, :3]
        xyz[:, 2] = (
            torch.maximum(xyz[:, 2], self.atlas.lookup(tid, xyz[:, None, :2] + self.atlas.spawn).amax(1))
            + 1.0
        )
        self.goal_z[ids] = task[:, 6] + origin[:, 2] + 0.17
        heading = task[:, 3]
        self.goal[ids, :2] = origin[:, :2] + task[:, 4:6]
        delta = self.goal[ids, :2] - xyz[:, :2]
        self.goal[ids, 2] = torch.atan2(delta[:, 1], delta[:, 0])
        if self.atlas.complex_mix:
            heading = torch.where(self.course_heading[ids], heading, self.goal[ids, 2])
        self.side_phase[ids] = 0
        self.side_pass[ids] = False
        budget = (2.5 * delta.norm(dim=1) / 0.8).clamp_min(8.0) + wrap(self.goal[ids, 2] - heading).abs()
        adjust_budget(self.atlas, tid, slot, xyz[:, :2], heading, self.goal[ids], budget, False)
        self.reward.reset(ids, budget, 2.0)
        self.walking[ids] = True
        self.switch[ids] = torch.inf
        self.history[ids] = self.robot.q0
        self.cam.reset(ids)
        self.sim.reset(ids, tid, xyz, heading, self.robot.q0.expand(len(ids), -1))
        self.rounds[ids] += 1


def run(app, args, actor, ck, families=MIX):
    cols = [families.index(f) for f in dict.fromkeys(MIX)]
    if args.grid:
        from .complex_mix import COMPLEX, ESCAPE_COMPLEX, ESCAPE_MIX

        families = ESCAPE_COMPLEX if families == ESCAPE_MIX else COMPLEX
        cols = (
            [33, 34, 39, 25, 27, 29, 24, 26, 28]
            if args.grid == "stairs"
            else [35, 36, 37, 31, 32, 38, 20, 21, 30]
        )
    env = Preview(
        len(cols),
        "cuda:0",
        42,
        "isaac",
        families=families,
        levels=1,
        pools=12,
        first_level=args.level,
        randomize=False,
        flat_near=True,
        forward_stage=4,
        preview_cols=cols,
    )
    assert ck["joints"] == env.robot.names
    env.update = ck["iteration"]
    env.col = env.ids.new_tensor(cols)
    env.escape_metrics = None  # Preview supplies its own fixed sequence instead of training samples.
    env.rounds = torch.zeros_like(env.ids)
    env.goal_z = torch.zeros_like(env.ids, dtype=torch.float)
    env.course_heading = torch.tensor(
        [families[c] in ("terrain_barrier_u", "terrain_barrier_v") for c in cols], device=env.device
    )
    light = sim.DomeLightCfg(intensity=1800.0)
    light.func("/World/PlayLight", light)
    markers = VisualizationMarkers(
        VisualizationMarkersCfg(
            prim_path="/Visuals/Goals",
            markers={
                "goal": sim.SphereCfg(
                    radius=0.16, visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.1, 1.0, 0.15))
                )
            },
        )
    )
    env.sim.sim.set_camera_view(eye=(0.0, -10.0, 51.0), target=(0.0, 0.0, 0.2))

    def goals():
        markers.visualize(torch.cat([env.goal[:, :2], env.goal_z[:, None]], 1))

    obs = env.reset()
    goals()
    h = torch.zeros(2, env.n, 512, device=env.device)
    print("Mixed play", env.update, args.level, [families[c] for c in cols], flush=True)
    step = 0
    while app.is_running():
        start = time.perf_counter()
        a, h = actor(obs["policy"], obs["depth"], h)
        obs, _, done, info = env.step(a)
        if done.any():
            h[:, done] = 0
            goals()
            print("Reset", [families[cols[j]] for j in env.ids[done].tolist()], flush=True)
        if not args.headless:
            env.sim.sim.render()
            time.sleep(max(0.0, 0.02 - (time.perf_counter() - start)))
        step += 1
        if (args.steps and step >= args.steps) or (args.once and (env.rounds >= 2).all()):
            print("Finished", step, flush=True)
            return
