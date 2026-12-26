"""Named Tiangong action, torque and symmetry contract shared by both simulators."""

import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

DEFAULT_XML = Path(os.environ.get("TIANGONG3_XML", "assets/tiangong3/urdf/tiangong3.xml")).expanduser()
TORSO = "waist_pitch_link"
HEAD = "head_pitch_link"
FEET = ["ankle_roll_l_link", "ankle_roll_r_link"]
NECK = (15, 16)
# AME body gains; additional 2 head and 6 forearm gains are simulation choices.
GAINS = {
    "hip_pitch": (300, 10, -0.15),
    "hip_roll": (300, 10, 0),
    "hip_yaw": (150, 5, 0),
    "knee_pitch": (330, 10, 0.3),
    "ankle_pitch": (30, 2.5, -0.15),
    "ankle_roll": (16.8, 1.4, 0),
    "waist_yaw": (400, 5, 0),
    "waist_pitch": (400, 10, 0),
    "waist_roll": (400, 10, 0),
    "head_yaw": (28, 3, 0),
    "head_pitch": (28, 3, 0),
    "shoulder_pitch": (150, 5, 0),
    "shoulder_roll": (50, 2.5, 0.1),
    "shoulder_yaw": (50, 2.5, 0),
    "elbow_pitch": (150, 5, -0.5),
    "elbow_yaw": (50, 2.5, 0),
    "wrist_pitch": (20, 2, 0),
    "wrist_roll": (20, 2, 0),
}


class Robot:
    def __init__(self, xml=DEFAULT_XML, device="cpu"):
        self.xml = Path(xml).expanduser().resolve()
        self.urdf = self.xml.with_suffix(".urdf")
        for required in (self.xml, self.urdf):
            if not required.is_file():
                raise FileNotFoundError(
                    f"Missing {required}. Set TIANGONG3_XML to xSIM tiangong3.xml with adjacent .urdf. See README.md."
                )
        tree = ET.parse(self.xml)
        motors = {
            e.get("joint"): float(e.get("ctrlrange").split()[1]) for e in tree.findall("actuator/motor")
        }
        limits = {
            e.get("name"): float(e.find("limit").get("velocity"))
            for e in ET.parse(self.urdf).findall('joint[@type="revolute"]')
        }
        joints = [e for e in tree.findall(".//worldbody//joint") if e.get("type") != "free"]
        self.names = [e.get("name") for e in joints]
        if (
            len(joints) != 31
            or set(self.names) != motors.keys()
            or self.names[15:17] != ["head_yaw_joint", "head_pitch_joint"]
        ):
            raise ValueError("Expected the xSIM Tiangong 3 MJCF with 31 named motors")
        self.body = ["pelvis"] + [j.replace("_joint", "_link") for j in self.names]
        classes = {
            e.get("class"): float(e.find("joint").get("armature", "0"))
            for e in tree.findall("default/default")
            if e.find("joint") is not None
        }
        self.mirror_index, self.mirror_sign = [], []
        gains = []
        for j in joints:
            name = j.get("name")
            other = (
                name.replace("_l_joint", "_r_joint")
                if "_l_joint" in name
                else name.replace("_r_joint", "_l_joint")
            )
            self.mirror_index.append(self.names.index(other))
            self.mirror_sign.append(1 if j.get("axis") == "0 1 0" else -1)
            key = name.replace("_l_joint", "").replace("_r_joint", "").removesuffix("_joint")
            kp, kd, q = GAINS[key]
            gains.append(
                [
                    kp,
                    kd,
                    -q if name == "shoulder_roll_r_joint" else q,
                    motors[name],
                    limits[name],
                    classes[j.get("class")],
                    *map(float, j.get("range").split()),
                ]
            )
        g = torch.tensor(gains, device=device, dtype=torch.float32)
        self.kp, self.kd, self.q0, self.max_t, self.speed, self.armature = g[:, :6].T
        self.limits = g[:, 6:]
        self.mass = sum(float(e.get("mass")) for e in tree.findall(".//worldbody//inertial"))
        self.neck_scale = self.limits[15:17].abs() * 0.95
        self.eta = g.new_tensor([0.5, 1.0])
        self.ankle = [4, 5, 10, 11]
        self.body_ids = lambda names: [self.body.index(b) for b in names]
        self.feet = self.body_ids(FEET)
        self.torso, self.head = self.body_ids([TORSO, HEAD])

    def targets(self, action):
        q = self.q0 + 0.5 * action
        a = (action[:, 15:17] * self.eta).tanh()
        q[:, 15:17] = a * torch.where(a < 0, self.neck_scale[:, 0], self.neck_scale[:, 1])
        return q.clamp(self.limits[:, 0], self.limits[:, 1])

    def torque(self, q, dq, target, gain, strength):
        desired = gain * (self.kp * (target - q) - self.kd * dq)
        # DC motor envelope restricts accelerating torque but allows braking.
        ratio = (dq / (self.speed * strength)).clamp(-1, 1)
        cap = self.max_t * strength
        return desired.clamp(-cap * (1 + ratio).clamp_max(1), cap * (1 - ratio).clamp_max(1))


def rot_y(angle):
    c, s = angle.cos(), angle.sin()
    z = torch.zeros_like(c)
    return torch.stack((c, z, s, z, z + 1, z, -s, z, c), -1).reshape(-1, 3, 3)


def rot_z(angle):
    c, s = angle.cos(), angle.sin()
    z = torch.zeros_like(c)
    return torch.stack((c, -s, z, s, c, z, z, z, z + 1), -1).reshape(-1, 3, 3)


def mv(matrix, vector):
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


def yaw(rotation):
    return torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])


def states(robot, q, dq, pos, rotation, vel, omega):
    """All positions in world coordinates; torso velocities and gravity in torso axes."""
    t = robot.torso
    feet = robot.feet
    rt = rotation[:, t].transpose(1, 2)
    camera = rotation[:, robot.head] @ rot_y(q.new_full((len(q),), math.pi / 3))
    return dict(
        q=q,
        dq=dq,
        body_pos=pos,
        body_rot=rotation,
        body_vel=vel,
        body_omega=omega,
        torso=pos[:, t],
        xy=pos[:, t, :2],
        yaw=yaw(rotation[:, t]),
        gravity=-rt[:, :, 2],
        lin_vel=mv(rt, vel[:, t]),
        ang_vel=mv(rt, omega[:, t]),
        foot_pos=pos[:, feet],
        foot_vel=vel[:, feet],
        foot_yaw_rate=omega[:, feet, 2],
        depression=(-camera[:, 2, 0]).clamp(-1, 1).asin(),
    )


def contacts(robot, forces, self_contact):
    """forces: [N,4,body,xyz], sampled at all four physics steps."""
    hit = forces.square().sum(-1).amax(1) > 1.0

    def any_hit(parts):
        return hit[:, [i for i, b in enumerate(robot.body) if b.startswith(parts)]].any(-1)

    foot = forces[:, :, robot.feet]
    return dict(
        foot_force=foot.mean(1),
        foot_force_substeps=foot,
        peak_force=foot.norm(dim=-1).amax(1),
        foot_impulse=foot[:, :, :, 2].abs().sum(1) * 0.005,
        forbidden=any_hit(("pelvis", "waist", "hip", "shoulder", "wrist", "head")),
        knee_contact=any_hit("knee"),
        bad_contact=any_hit(("elbow", "ankle_pitch")),
        self_contact=self_contact,
    )
