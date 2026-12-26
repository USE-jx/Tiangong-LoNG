"""Isaac Lab 2.x backend. Import only after AppLauncher has started."""

import isaaclab.sim as sim
import torch
import trimesh
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains.utils import create_prim_from_mesh
from isaaclab.utils.math import matrix_from_quat

from .robot import contacts, states


class IsaacSim:
    def __init__(self, robot, atlas, n, randomize, seed):
        self.robot = r = robot
        self.device = dev = str(r.q0.device)
        self.sim = sim.SimulationContext(sim.SimulationCfg(device=dev, dt=0.005, render_interval=4))
        # Static global geometry, collision filtering between replicas is managed by InteractiveScene.
        v, f = atlas.mesh
        create_prim_from_mesh(
            "/World/LoNGGround",
            trimesh.Trimesh(v, f, process=False),
            physics_material=sim.RigidBodyMaterialCfg(
                static_friction=1.0, dynamic_friction=1.0, friction_combine_mode="multiply"
            ),
        )
        cfg = InteractiveSceneCfg(
            num_envs=n, env_spacing=2.5, filter_collisions=True, replicate_physics=True
        )

        def joint_dict(x):
            return dict(zip(r.names, x.tolist()))

        cfg.ground = AssetBaseCfg(prim_path="/World/LoNGGround", spawn=None, collision_group=-1)
        cfg.robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=sim.UrdfFileCfg(
                asset_path=str(r.urdf),
                fix_base=False,
                merge_fixed_joints=True,
                replace_cylinders_with_capsules=False,
                activate_contact_sensors=True,
                articulation_props=sim.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=True,
                    solver_position_iteration_count=8,
                    solver_velocity_iteration_count=4,
                ),
                rigid_props=sim.RigidBodyPropertiesCfg(
                    max_depenetration_velocity=1.0, linear_damping=0.0, angular_damping=0.0
                ),
                joint_drive=sim.UrdfConverterCfg.JointDriveCfg(
                    gains=sim.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0), joint_pos=joint_dict(r.q0)),
            actuators={
                "pd": ImplicitActuatorCfg(
                    joint_names_expr=[".*"],
                    stiffness=0.0,
                    damping=0.0,
                    effort_limit_sim=joint_dict(r.max_t),
                    velocity_limit_sim=joint_dict(r.speed),
                    armature=joint_dict(r.armature),
                    friction=0.1,
                    viscous_friction=1.0,
                )
            },
        )
        cfg.contact = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*",
            update_period=0.0,
            filter_prim_paths_expr=["/World/LoNGGround/mesh"],
        )
        cfg.feet_touch = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/ankle_roll_l_link",
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/ankle_roll_r_link"],
        )
        self.scene = InteractiveScene(cfg)
        self.sim.reset()
        self.art = a = self.scene["robot"]
        self.sensor = self.scene["contact"]
        if set(r.names) != set(a.joint_names) or set(r.body) != set(a.body_names):
            raise ValueError(f"URDF/MJCF mismatch: {a.joint_names}, {a.body_names}")
        self.j = torch.tensor([a.joint_names.index(k) for k in r.names], device=dev)
        self.b = torch.tensor([a.body_names.index(k) for k in r.body], device=dev)
        self.j_inv, self.b_inv = self.j.argsort(), self.b.argsort()
        self.sensed = torch.tensor([r.body.index(k) for k in self.sensor.body_names], device=dev)
        if not set(r.feet).issubset(self.sensed.tolist()):
            raise RuntimeError("Both soles require physical contact reporting")
        self.f = torch.zeros(n, 4, len(r.body), 3, device=dev)
        self.hit = torch.zeros(n, dtype=torch.bool, device=dev)
        self.torque = torch.zeros(n, 31, device=dev)
        self.mult = torch.ones(n, 1, device=dev)
        view = a.root_physx_view
        masses = view.get_masses()
        if randomize:
            ids = torch.arange(n, dtype=torch.int32)
            self.mult.uniform_(0.9, 1.1)
            t = int(self.b[r.torso])
            original = masses.clone()
            masses[:, t] *= torch.empty(n).uniform_(0.85, 1.2)
            masses[:, self.b[1:13].cpu()] *= torch.empty(n, 12).uniform_(0.9, 1.1)
            view.set_masses(masses, ids)
            view.set_inertias(
                view.get_inertias() * (masses / original.clamp_min(1e-8)).unsqueeze(-1), ids
            )
            com = view.get_coms()
            com[:, t, :3] += torch.empty(n, 3).uniform_(-1, 1) * torch.tensor([0.05, 0.04, 0.03])
            view.set_coms(com, ids)
            mat = view.get_material_properties()
            buckets = torch.empty(128, 2)
            buckets[:, 0].uniform_(0.4, 1.2)
            buckets[:, 1] = torch.minimum(buckets[:, 0], torch.empty(128).uniform_(0.35, 1.0))
            mat[:, :, :2] = buckets[torch.randint(128, mat.shape[:2])]
            view.set_material_properties(mat, ids)
            arm = torch.empty(n, 31, device=dev).uniform_(0.9, 1.1)
            arm[:, 15:17].uniform_(0.9, 1.2)
            a.write_joint_armature_to_sim((arm * r.armature)[:, self.j_inv])
            a.write_joint_friction_coefficient_to_sim(torch.empty_like(arm).uniform_(0.08, 0.12))
            a.write_joint_viscous_friction_coefficient_to_sim(torch.empty_like(arm).uniform_(0.8, 1.2))
        self.mass = masses.to(dev)

    def reset(self, ids, tile, xyz, yaw, q):
        root = torch.zeros(len(ids), 13, device=self.device)
        root[:, :3] = xyz
        root[:, 3], root[:, 6] = (yaw * 0.5).cos(), (yaw * 0.5).sin()
        self.scene.reset(ids)
        self.art.write_root_state_to_sim(root, env_ids=ids)
        self.art.write_joint_state_to_sim(q[:, self.j_inv], torch.zeros_like(q), env_ids=ids)
        self.f[ids] = 0
        self.hit[ids] = False
        self.torque[ids] = 0
        self.sim.forward()
        # Writing the root state invalidates old link transforms. Refresh FK before observing.
        self.scene.update(0.0)

    def step(self, targets, gain, strength, gravity, loads):
        a = self.art
        ext = loads[:, self.b_inv]
        ext[:, :, 2] += self.mass * (9.81 * (1.0 - gravity * self.mult))
        self.hit.zero_()
        for sub in range(4):
            self.torque = self.robot.torque(
                a.data.joint_pos[:, self.j], a.data.joint_vel[:, self.j], targets[sub], gain, strength
            )
            a.set_joint_effort_target(self.torque[:, self.j_inv])
            a.instantaneous_wrench_composer.set_forces_and_torques(
                forces=ext[:, :, :3].contiguous(), torques=ext[:, :, 3:].contiguous(), is_global=True
            )
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(0.005)
            self.f[:, sub, self.sensed] = self.sensor.data.force_matrix_w.sum(2)
            self.hit |= self.scene["feet_touch"].data.force_matrix_w.flatten(1).norm(dim=1) > 1.0
        return self.read()

    def read(self):
        a = self.art.data
        s = states(
            self.robot,
            a.joint_pos[:, self.j],
            a.joint_vel[:, self.j],
            a.body_link_pos_w[:, self.b],
            matrix_from_quat(a.body_link_quat_w[:, self.b]),
            a.body_link_lin_vel_w[:, self.b],
            a.body_link_ang_vel_w[:, self.b],
        )
        s.update(contacts(self.robot, self.f, self.hit.clone()), torque=self.torque)
        return s
