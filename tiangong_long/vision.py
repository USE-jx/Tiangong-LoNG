"""Section IV-C: one 64 x 40 stereo frame -> max-height and validity channels."""

import math

import torch
import torch.nn.functional as F
import warp as wp

from .robot import mv, rot_y, rot_z


@wp.kernel
def _trace(
    mesh: wp.uint64,
    origins: wp.array(dtype=wp.vec3),
    rays: wp.array(dtype=wp.vec3),
    centers: wp.array(dtype=wp.vec3),
    radii: wp.array(dtype=float),
    nballs: int,
    depth: wp.array(dtype=float),
):
    i = wp.tid()
    env = i // 2560
    o = origins[env]
    r = rays[i]
    u = wp.normalize(r)
    hit = wp.mesh_query_ray(mesh, o, u, 8.0)
    d = float(9.0)
    if hit.result:
        d = hit.t
    # Sphere proxies for limbs occluding the terrain. Closer than 0.3 m occludes but is invalid.
    for k in range(nballs):
        v = centers[env * nballs + k] - o
        t = wp.dot(v, u)
        disc = t * t - wp.dot(v, v) + radii[k] * radii[k]
        if t > 0.0 and disc > 0.0:
            d = wp.min(d, t - wp.sqrt(disc))
    depth[i] = d / wp.length(r)


def project(depth, rays, origin, rotation):
    p = (rays * depth[..., None]) @ rotation.transpose(1, 2) + origin[:, None]
    ij = ((p[:, :, :2] + p.new_tensor([0.4, 0.75])) * 20).floor().long()
    x, y = ij.unbind(-1)
    valid = (depth >= 0.3) & (depth <= 5.0) & (x >= 0) & (x < 40) & (y >= 0) & (y < 30)
    cells = (30 * x + y).masked_fill(~valid, 1200)
    out = depth.new_full((len(depth), 1201), -torch.inf)
    out.scatter_reduce_(1, cells, p[:, :, 2] + 1.0, reduce="amax")
    z = out[:, :1200].view(-1, 40, 30)
    mask = z.isfinite()
    return torch.stack((z.masked_fill(~mask, 0), mask.float()), 1)


def tilt(a):
    # Local attitude perturbation, roll then pitch and yaw.
    rx = rot_z(a[:, 0] * 0 + math.pi / 2) @ rot_y(-a[:, 0]) @ rot_z(a[:, 0] * 0 - math.pi / 2)
    return rot_z(a[:, 2]) @ rot_y(a[:, 1]) @ rx


class Camera:
    def __init__(self, atlas, robot, n, randomize):
        wp.init()
        self.dev = dev = robot.q0.device
        self.wp_device = wp.device_from_torch(dev)
        self.robot, self.randomize = robot, randomize
        self.mesh = atlas.ray_mesh
        y, x = torch.meshgrid(torch.arange(40, device=dev), torch.arange(64, device=dev), indexing="ij")
        self.focal = 32 / math.tan(math.radians(53))
        self.pixel = torch.stack((31.5 - x, 19.5 - y), -1).view(1, 2560, 2)
        self.nominal = self.rays(torch.zeros(n, 1, 3, device=dev))
        self.actual = self.rays(torch.rand(n, 1, 3, device=dev) * 2 - 1) if randomize else self.nominal
        self.mount = robot.q0.new_tensor([0.01555, 0.011078, 0])
        self.pitch = rot_y(torch.full((1,), math.pi / 3, device=dev))
        self.bodies = robot.body_ids(
            [
                f"{b}_{side}_link"
                for side in ("l", "r")
                for b in (
                    "shoulder_yaw",
                    "elbow_pitch",
                    "wrist_pitch",
                    "wrist_roll",
                    "hip_yaw",
                    "knee_pitch",
                    "ankle_roll",
                )
            ]
        )
        self.radii = robot.q0.new_tensor([0.075, 0.075, 0.055, 0.08, 0.09, 0.08, 0.09] * 2)
        self.mount_error = torch.zeros(n, 2, 6, device=dev)
        self.bias = torch.zeros(n, 1, device=dev)
        self.field = torch.zeros(n, 1, 5, 8, device=dev)
        self.patches = torch.zeros_like(self.field)
        self.history = torch.zeros(n, 4, 2, 40, 30, device=dev)
        self.prev = torch.zeros(n, 3, 4, device=dev)
        self.share = torch.rand(n, device=dev)
        self.delay = torch.zeros(n, dtype=torch.long, device=dev)
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)

    def rays(self, rand):
        uv = (self.pixel + rand[:, :, :2]) / (self.focal * (1 + 0.05 * rand[:, :, 2:]))
        return torch.cat((torch.ones_like(uv[:, :, :1]), uv), 2)

    def reset(self, ids):
        self.fresh[ids] = True
        if self.randomize:
            self.mount_error[ids] = (
                torch.rand(len(ids), 2, 6, device=self.dev) * 2 - 1
            ) * self.mount.new_tensor([0.01] * 3 + [math.radians(1.5)] * 3)
            self.bias[ids] = torch.empty(len(ids), 1, device=self.dev).uniform_(-0.02, 0.02)
            self.field[ids] = 0
            self.patches[ids] = 0
            self.delay[ids] = torch.randint(4, (len(ids),), device=self.dev)

    def noise(self, d, ids):
        b = len(ids)
        k = self.focal * 0.12
        img = d.view(b, 1, 40, 64)
        fg = -F.max_pool2d(-img, 3, 1, 1)
        d = torch.where((img - fg > 0.15) & (torch.rand_like(img) < 0.2), fg, img).flatten(1)
        self.bias[ids] = (self.bias[ids] + torch.randn_like(d[:, :1]) * 0.0001).clamp(-0.02, 0.02)
        field = 0.95 * self.field[ids] + 0.0156 * torch.randn_like(self.field[ids])
        self.field[ids] = field
        patches = torch.where(torch.rand_like(field) < 0.012, torch.rand_like(field), self.patches[ids])
        self.patches[ids] = patches
        patch = F.interpolate(patches, (40, 64), mode="nearest").flatten(1)
        delta = F.interpolate(field, (40, 64), mode="bilinear", align_corners=False).flatten(1)
        delta += torch.where(patch > 0.93, (patch - 0.965) * 4.28, 0.0)
        disparity = (32 * (k / d.clamp_min(0.01) + self.bias[ids] + delta)).round() / 32
        invalid = (patch > 0.985) | (torch.rand_like(d) < 0.02) | (d < 0.3) | (d > 5.0)
        return (k / disparity.clamp_min(0.01)).masked_fill(invalid, 0)

    def observe(self, s, ids, height, attitude, enc_error, update):
        r = self.robot
        head = s["body_rot"][:, r.head]
        e = self.mount_error[ids]
        origin = s["body_pos"][:, r.head] + mv(head, self.mount + e[:, 0, :3])
        rot = head @ self.pitch @ tilt(e[:, 0, 3:])
        rays = self.actual[ids]
        direction = rays @ rot.transpose(1, 2)
        depth = torch.empty(len(ids), 2560, device=self.dev)

        def vec(a):
            return wp.from_torch(a.contiguous().view(-1, 3), dtype=wp.vec3)

        args = [
            self.mesh.id,
            vec(origin),
            vec(direction),
            vec(s["body_pos"][:, self.bodies]),
            wp.from_torch(self.radii),
            len(self.bodies),
            wp.from_torch(depth.view(-1)),
        ]
        wp.launch(
            _trace,
            depth.numel(),
            inputs=args,
            device=self.wp_device,
            stream=wp.stream_from_torch(self.dev) if self.dev.type == "cuda" else None,
        )
        level = rot_z(-s["yaw"])
        rel = mv(level, origin - s["torso"])
        actual = level @ rot
        clean = project(depth, rays, rel, actual)
        self.last_raw = depth
        if not self.randomize:
            return clean, clean
        # Reconstruct with the presumed extrinsics and the previous head transform.
        cal = e[:, 1, 3:].clone()
        cal[:, 1] += enc_error[:, 16]
        cal[:, 2] += enc_error[:, 15]
        estimate = tilt(attitude) @ actual @ tilt(cal)
        pose = torch.cat((estimate, (rel + e[:, 1, :3]).unsqueeze(2)), 2)
        previous = torch.where(self.fresh[ids, None, None], pose, self.prev[ids])
        self.prev[ids] = pose
        noisy = project(self.noise(depth, ids), self.nominal[ids], previous[:, :, 3], previous[:, :, :3])
        hist = self.history[ids].roll(1, 1)
        hist[:, 0] = noisy
        hist = torch.where(self.fresh[ids, None, None, None, None], noisy[:, None], hist)
        self.history[ids] = hist
        self.fresh[ids] = False
        noisy = self.history[ids, self.delay[ids]]
        a = min(1.0, update / 5000.0)
        share = self.share[ids, None, None, None]
        obs = torch.where(share < 0.8 - 0.55 * a, clean, noisy)
        gt = torch.stack((height, torch.ones_like(height)), 1)
        return torch.where(share < 0.8 - 0.74 * a, gt, obs), clean
