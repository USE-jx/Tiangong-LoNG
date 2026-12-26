"""Headless CPU physics check using the original xSIM MJCF plus the selected tile."""

import math
import xml.etree.ElementTree as ET
from functools import lru_cache

import mujoco as mj
import numpy as np
import torch

from .robot import contacts, states


def build_model(robot, boxes):
    tree = ET.parse(robot.xml)
    c = tree.find("compiler")
    c.set("meshdir", str((robot.xml.parent / c.get("meshdir")).resolve()))
    tree.find("option").set("timestep", "0.005")
    tree.find("option").set("iterations", "20")
    # Exclude render-only geometry to keep copies of CPU scenes small.
    world = tree.find("worldbody")
    for body in world.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("contype") == geom.get("conaffinity") == "0":
                body.remove(geom)
    used = {g.get("mesh") for g in world.iter("geom")}
    for mesh in tree.findall("asset/mesh"):
        if mesh.get("name") not in used:
            tree.find("asset").remove(mesh)
    for x, y, z, box_length, w, h, a in boxes:
        ET.SubElement(
            world,
            "geom",
            type="box",
            pos=f"{x} {y} {z}",
            size=f"{box_length / 2} {w / 2} {h / 2}",
            euler=f"0 0 {a}",
            friction="0.3 0.005 0.0001",
        )
    m = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    if [m.joint(i + 1).name for i in range(31)] != robot.names or [
        m.body(i).name for i in range(1, m.nbody)
    ] != robot.body:
        raise ValueError("Unexpected joint or body order")
    return m


class MujocoSim:
    def __init__(self, robot, atlas, n, randomize, seed):
        self.robot, self.atlas, self.n = robot, atlas, n
        self.rng = np.random.default_rng(seed)
        self.randomize = randomize
        self.models = [None] * n
        self.data = [None] * n
        self.tiles = [-1] * n
        self.offsets = np.zeros((n, 3), np.float32)
        self.mult = np.ones(n)
        self.f = np.zeros((n, 4, len(robot.body), 3), np.float32)
        self.collision = torch.zeros(n, dtype=torch.bool)
        self.torque = torch.zeros(n, 31)
        self.base = lru_cache(maxsize=8)(lambda tid: build_model(robot, atlas.tiles[tid].boxes()))

    def reset(self, ids, tile, xyz, yaw, q):
        import copy

        r = self.robot
        for k, i in enumerate(ids.tolist()):
            tid = tile[k].item()
            if self.tiles[i] != tid:
                self.tiles[i] = tid
                m = self.models[i] = copy.copy(self.base(tid))
                self.data[i] = mj.MjData(m)
                self.motor = [m.actuator("motor_" + name).id for name in r.names]
                self.offsets[i] = self.atlas.offsets[tid].numpy()
                if self.randomize:
                    u = self.rng.uniform
                    self.mult[i] = u(0.9, 1.1)
                    m.body_mass[2:14] *= u(0.9, 1.1, 12)
                    m.body_mass[r.torso + 1] *= u(0.85, 1.2)
                    m.body_ipos[r.torso + 1] += u(-1, 1, 3) * [0.05, 0.04, 0.03]
                    m.dof_armature[6:] *= u(0.9, 1.1, 31)
                    m.dof_armature[21:23] = r.armature[15:17].numpy() * u(0.9, 1.2, 2)
                    m.dof_damping[6:] *= u(0.8, 1.2, 31)
                    m.dof_frictionloss[6:] *= u(0.8, 1.2, 31)
                    m.geom_friction[np.isin(m.geom_bodyid, np.array(r.feet) + 1), 0] = u(0.4, 1.2)
                    mj.mj_setConst(m, self.data[i])
            m, d = self.models[i], self.data[i]
            mj.mj_resetData(m, d)
            d.qpos[:3] = xyz[k].numpy() - self.offsets[i]
            a = float(yaw[k]) * 0.5
            d.qpos[3:7] = [math.cos(a), 0, 0, math.sin(a)]
            d.qpos[7:] = q[k].numpy()
            mj.mj_forward(m, d)
            self.f[i] = 0
        self.collision[ids] = False
        self.torque[ids] = 0

    def step(self, targets, gain, strength, gravity, loads):
        self.f.fill(0)
        self.collision.zero_()
        ft = np.zeros(6)
        for sub in range(4):
            q, dq = self.joints()
            self.torque = self.robot.torque(q, dq, targets[sub], gain, strength)
            for i, (m, d) in enumerate(zip(self.models, self.data)):
                m.opt.gravity[2] = -9.81 * gravity * self.mult[i]
                d.ctrl[self.motor] = self.torque[i].numpy()
                d.xfrc_applied[1:] = loads[i].numpy()
                mj.mj_step(m, d)
                for j, c in enumerate(d.contact):
                    a, b = m.geom_bodyid[c.geom]
                    if a and b:
                        if a - 1 in self.robot.feet and b - 1 in self.robot.feet:
                            self.collision[i] = True
                        continue
                    mj.mj_contactForce(m, d, j, ft)
                    self.f[i, sub, max(a, b) - 1] += (1 if b else -1) * (ft[:3] @ c.frame.reshape(3, 3))
        for m, d in zip(self.models, self.data):
            mj.mj_forward(m, d)
        return self.read()

    def joints(self):
        return tuple(
            torch.tensor(np.stack([getattr(d, key)[idx:] for d in self.data]), dtype=torch.float32)
            for key, idx in (("qpos", 7), ("qvel", 6))
        )

    def read(self):
        pos = np.stack([d.xpos[1:] for d in self.data]) + self.offsets[:, None, :]
        rot = np.stack([d.xmat[1:] for d in self.data]).reshape(self.n, -1, 3, 3)
        # cvel uses the subtree COM origin. Shift linear velocities to each link.
        cv = np.stack([d.cvel[1:] for d in self.data])
        delta = np.stack([d.xpos[1:] - d.subtree_com[1] for d in self.data])
        vel = cv[:, :, 3:] + np.cross(cv[:, :, :3], delta)
        s = states(
            self.robot,
            *self.joints(),
            *(torch.tensor(v, dtype=torch.float32) for v in (pos, rot, vel, cv[:, :, :3])),
        )
        s.update(
            contacts(self.robot, torch.from_numpy(self.f), self.collision.clone()), torque=self.torque
        )
        return s
