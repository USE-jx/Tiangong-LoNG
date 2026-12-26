"""The physics mesh, sensor BVH, privileged labels and goals use the same tile ids."""

from functools import cached_property

import numpy as np
import torch
import warp as wp

from .complex_mix import COMPLEX, ESCAPE_COMPLEX, ESCAPE_MIX, UV_NAMES
from .escape import make_escape_tile
from .flat_mix import MIX, mixed_tile
from .robot import rot_z, yaw
from .terrain import COLUMNS, make_tile


def lattice(x0, y0, nx, ny, dx, dy, device):
    return torch.stack(
        torch.meshgrid(
            x0 + (torch.arange(nx, device=device) + 0.5) * dx,
            y0 + (torch.arange(ny, device=device) + 0.5) * dy,
            indexing="ij",
        ),
        -1,
    ).reshape(-1, 2)


def sole_samples(device):
    """Equal-area cell centres on Tiangong 3's four horizontal foot cylinders."""
    # Both feet have two 22 cm strips and two 6 cm forefoot cylinders.
    # Use their lower surfaces, excluding the empty parts of the bounding box.
    xy = lattice(-0.065, -0.052, 7, 8, 0.22 / 7, 0.104 / 8, "cpu")
    x, y = xy.unbind(1)
    strip = (y.abs() - 0.015).abs()
    front = (y.abs() - 0.040).abs().masked_fill((x - 0.085).abs() > 0.030, torch.inf)
    radial = torch.minimum(strip, front)
    inside = radial <= 0.012
    z = -0.046 - (0.012**2 - radial[inside].square()).sqrt()
    points = torch.cat((xy[inside], z[:, None]), dim=1)
    assert points.shape == (36, 3)
    return points.to(device)


@wp.kernel
def _uncovered(
    mesh: wp.uint64, points: wp.array(dtype=wp.vec3), epsilon: float, result: wp.array(dtype=float)
):
    i = wp.tid()
    p = points[i]
    # Query the actual terrain, independent of camera occlusion and 5 cm labels.
    hit = wp.mesh_query_ray(mesh, wp.vec3(p[0], p[1], 20.0), wp.vec3(0.0, 0.0, -1.0), 100.0)
    result[i] = 1.0
    if hit.result:
        if p[2] - (20.0 - hit.t) <= epsilon:
            result[i] = 0.0


class Atlas:
    def __init__(
        self,
        seed,
        device,
        families=COLUMNS,
        levels=10,
        pools=12,
        first_level=0,
        clear_flat=False,
        large_flat=False,
        preview_cols=None,
        phase_a=False,
    ):
        if preview_cols is not None and (levels != 1 or len(preview_cols) != 9):
            raise ValueError("Preview requires nine columns at a single level")
        self.escape = tuple(families) in (ESCAPE_MIX, ESCAPE_COMPLEX)
        self.complex_mix = tuple(families) in (COMPLEX, ESCAPE_COMPLEX)
        self.mixed = self.complex_mix or tuple(families) in (MIX, ESCAPE_MIX)
        if (
            large_flat
            and not self.mixed
            and not (
                levels == 1
                and ((clear_flat and list(families) == ["flat"]) or list(families) == ["pillar"])
            )
        ):
            raise ValueError("Large flat requires a single flat or pillar tile")
        self.half_extent = 10.0 if large_flat else 4.0
        if not families or not 0 <= first_level < first_level + levels <= 10 or pools < 1:
            raise ValueError("Empty family list, invalid difficulty range or episode pool")
        self.cols, self.levels = len(families), levels
        self.tiles = []
        self.routes = []
        offsets, vertices, faces, tasks = [], [], [], []
        base = 0
        for row in range(levels):
            for col, family in enumerate(families):
                uid = seed + (row + first_level) * 10000 + col
                new = self.complex_mix and col >= len(MIX)
                base_family = family.removeprefix("terrain_")
                if phase_a and not new and base_family in UV_NAMES:
                    from .phase_a import recovery_tile

                    t = recovery_tile(base_family, row + first_level, uid, col)
                elif self.escape and base_family in UV_NAMES:
                    t = make_escape_tile(base_family, row + first_level, uid, complex_floor=new)
                elif new:
                    t = make_tile(family.removeprefix("terrain_"), row + first_level, uid)
                elif self.mixed or family == "side_exit":
                    t = mixed_tile(family, row + first_level, uid)
                else:
                    t = make_tile(family, row + first_level, uid, clear_flat=clear_flat)
                if large_flat and not new:
                    # Expand only the floor. Keep obstacle labels at 5 cm resolution.
                    assert np.all(t._solids[0, 3:5] == 8)
                    t._solids[0, 3:5] = 2 * self.half_extent
                    t.height = np.pad(t.height, 120)
                    t.blocked = np.pad(t.blocked, 120)
                self.tiles.append(t)
                off = np.array([row, col, 0], np.float32) * (24 if large_flat else 10)
                if preview_cols is not None:
                    if col in preview_cols:
                        i = preview_cols.index(col)
                        off = np.array([(i % 3 - 1) * 10.5, (1 - i // 3) * 10.5, 0], np.float32)
                        if not new:
                            t._solids[0, 3:5] = 10.0
                    else:
                        off[0] += 80.0
                offsets.append(off)
                v, f = t.mesh()
                vertices.append(v + off)
                faces.append(f + base)
                base += len(v)
                episodes = [(t.start, t.goal, t.route, t.budget_s)]
                episodes.extend(t.sample(uid * 1000 + k) for k in range(1, pools))
                if new:
                    # The generic sampler allows 0.5-10 m. Retain stage 4's 1-8 m.
                    for k, episode in enumerate(episodes):
                        for retry in range(64):
                            start, goal = episode[:2]
                            if 1.0 <= np.linalg.norm(goal[:2] - start[:2]) <= 8.0:
                                episodes[k] = episode
                                break
                            episode = t.sample(uid * 1000 + pools * (retry + 1) + k)
                        else:
                            raise ValueError(f"No stage 4 goals on {family} level {row}")
                self.routes.append([np.array(r, copy=True) for _, _, r, _ in episodes])
                tasks.append([np.r_[s, g, b] for s, g, _, b in episodes])
        self.grid_half_extent = self.half_extent
        if preview_cols is not None:
            self.half_extent = 5.0
        self.mesh = np.concatenate(vertices), np.concatenate(faces)
        self.offsets = torch.tensor(np.array(offsets), device=device)
        self.pool = torch.tensor(np.array(tasks), device=device, dtype=torch.float32)
        self.detour = torch.tensor([t.kind != "ordinary" for t in self.tiles], device=device)
        self.maze = torch.tensor([t.kind == "maze" for t in self.tiles], device=device)
        self.extents = torch.full((len(self.tiles),), self.half_extent, device=device)
        if self.complex_mix:
            self.extents.view(levels, self.cols)[:, len(MIX) :] = 4.0
        # Centre the smaller tiles in the common lookup grid without adding physics floor.
        size = int(self.grid_half_extent * 40)
        heights = np.full((len(self.tiles), size, size), -1.0, np.float32)
        for i, t in enumerate(self.tiles):
            width = t.height.shape[0]
            pad = (size - width) // 2
            heights[i, pad : pad + width, pad : pad + width] = t.height
        self.h = torch.as_tensor(heights, device=device)
        self.grid = lattice(-0.4, -0.75, 40, 30, 0.05, 0.05, device)
        self.wide = lattice(-3.2, -3.2, 32, 32, 0.2, 0.2, device)
        self.feet = lattice(-0.08, -0.06, 6, 6, 0.04, 0.02, device)
        self.sole = sole_samples(device)
        # Open stairs have ten contiguous, axis-aligned treads (terrain.py).
        # Use actual undersides, independent of the height grid and obstacles.
        bottoms = np.full((len(self.tiles), 10), -np.inf, np.float32)
        for i, tile in enumerate(self.tiles):
            if tile.family in ("open_up", "open_down"):
                slabs = tile.boxes()[1:11]
                assert np.allclose(slabs[:, 0], -1.8 + 0.4 * np.arange(10))
                assert np.allclose(slabs[:, [1, 3, 4, 6]], [0.0, 0.4, 8.0, 0.0])
                # A closed riser has no under-tread void. Leave its threshold at -inf.
                first_open = 1 if tile.family == "open_up" else 0
                thin = slabs[first_open:]
                assert np.allclose(thin[:, 5], 0.03)
                bottoms[i, first_open:] = thin[:, 2] - thin[:, 5] / 2
        self.tread_bottom = (
            torch.as_tensor(bottoms, device=device) if np.isfinite(bottoms).any() else None
        )
        # Only the three downhill families have a positive number of risers.
        # Index the upper platform as 0 and the bottom platform as 6 or 11.
        stairs = np.zeros((len(self.tiles), 2), np.float32)
        for i, tile in enumerate(self.tiles):
            if tile.family in ("pyramid_down", "ledge_down", "open_down"):
                pyramid = tile.family == "pyramid_down"
                count = 6 if pyramid else 11
                top = tile.boxes()[24 if pyramid else 11]
                stairs[i] = count, (top[2] + top[5] / 2) / count
        self.stairs = torch.as_tensor(stairs, device=device) if stairs.any() else None
        self.maps = torch.cat((self.grid, self.wide))
        self.spawn = lattice(-0.18, -0.18, 5, 5, 0.072, 0.072, device)

    @cached_property
    def ray_mesh(self):
        """Share the terrain acceleration structure with the depth camera."""
        wp.init()
        dev = wp.device_from_torch(self.h.device)
        v, f = self.mesh
        return wp.Mesh(
            wp.array(v, dtype=wp.vec3, device=dev), wp.array(f.ravel(), dtype=wp.int32, device=dev)
        )

    def uncovered_fraction(self, foot_pos, foot_rot):
        points = self.sole @ foot_rot.transpose(-1, -2) + foot_pos.unsqueeze(-2)
        return self._coverage_gap(points)

    def _coverage_gap(self, points):
        missing = points.new_empty(points.shape[:-1])
        dev = points.device
        wp.launch(
            _uncovered,
            missing.numel(),
            inputs=[
                self.ray_mesh.id,
                wp.from_torch(points.reshape(-1, 3), dtype=wp.vec3),
                0.05,
                wp.from_torch(missing.view(-1)),
            ],
            device=wp.device_from_torch(dev),
            stream=wp.stream_from_torch(dev) if dev.type == "cuda" else None,
        )
        return missing.mean(-1)

    def under_tread_fraction(self, tid, points):
        """Fraction of each sole under an open tread, even during swing."""
        if self.tread_bottom is None:
            return points.new_zeros(points.shape[:2])
        x, y, z = (points - self.offsets[tid, None, None]).unbind(-1)
        index = ((x + 2.0) / 0.4).floor().long().clamp_(0, 9)
        bottom = self.tread_bottom[tid[:, None, None], index]
        inside = (x >= -2.0) & (x < 2.0) & (y.abs() < 4.0)
        return (inside & (z < bottom)).float().mean(-1)

    def stair_support(self, tid, points):
        """Infer the supporting tread from the sole sample nearest its local top."""
        count, rise = self.stairs[tid].unbind(-1)
        x, y, z = (points - self.offsets[tid, None, None]).unbind(-1)
        radius = torch.maximum(x.abs(), y.abs())
        pyramid = (count == 6)[:, None, None]
        progress = torch.where(pyramid, radius - 1.30, 2.0 - x)
        run = torch.where(pyramid, 0.35, 0.40)
        tread = ((progress / run).floor() + 1).clamp_min(0).minimum(count[:, None, None])
        dz = (z - (count[:, None, None] - tread) * rise[:, None, None]).abs()
        gap, ix = dz.masked_fill(radius > 4.0, torch.inf).min(-1)
        number = tread.gather(-1, ix.unsqueeze(-1)).squeeze(-1).long()
        valid = (count[:, None] > 0) & (gap < 0.045)
        return number.masked_fill(~valid, -1), progress.mean(-1)

    def sample(self, tid, with_slot=False):
        slot = torch.randint(self.pool.size(1), tid.shape, device=tid.device)
        tasks = self.pool[tid, slot]
        return (tasks, slot) if with_slot else tasks

    def lookup(self, tid, world_xy):
        local = world_xy - self.offsets[tid, None, :2]
        ij = ((local + self.grid_half_extent) * 20).floor().long()
        h = self.h[
            tid[:, None],
            ij[:, :, 1].clamp(0, self.h.shape[-1] - 1),
            ij[:, :, 0].clamp(0, self.h.shape[-1] - 1),
        ]
        return torch.where((local.abs() >= self.extents[tid, None, None]).any(-1), -1.0, h)

    def labels(self, tid, s, robot):
        rot = rot_z(s["yaw"])[:, :2, :2]
        xy = s["xy"][:, None] + self.maps @ rot.transpose(1, 2)
        foot_rot = s["body_rot"][:, robot.feet]
        fr = rot_z(yaw(foot_rot).flatten())[:, :2, :2]
        foot = (self.feet @ fr.transpose(1, 2)).reshape(-1, 2, 36, 2) + s["foot_pos"][:, :, None, :2]
        h = self.lookup(tid, torch.cat((xy, foot.flatten(1, 2)), 1))
        heights = h - s["torso"][:, 2:3] + 1.0
        below = h[:, -72:].reshape(-1, 2, 36)
        s["clearance"] = s["foot_pos"][:, :, 2] - 0.058 - below.amax(2)
        s["edge"] = below.amax(2) - below.amin(2) > 0.05  # legacy diagnostic only
        points = self.sole @ foot_rot.transpose(-1, -2) + s["foot_pos"].unsqueeze(-2)
        s["uncovered"] = self._coverage_gap(points)
        s["under_tread"] = self.under_tread_fraction(tid, points)
        if self.stairs is not None:
            s["stair_run"] = torch.where(self.stairs[tid, 0] == 6, 0.35, 0.40)
            s["stair_number"], s["stair_progress"] = self.stair_support(tid, points)
        return dict(
            height=heights[:, :1200].reshape(-1, 40, 30),
            wide=heights[:, 1200:2224].reshape(-1, 32, 32),
            feet=heights[:, -72:],
            forces=s["foot_force"].norm(dim=-1) / (robot.mass * 9.81),
        )
