"""Single-G1 task physics. The host mirror on mjlab is for sensing and rendering."""

from pathlib import Path
import numpy as np
import mujoco
import torch

from gala.simulation.v2_runtime import LINKS, SUBSTEPS, load_plant
from gala.learning.data import pack_observation
from gala.navigation.goal import Pose2D, wrap_angle
from gala.whole_body.learned_reference import controller_reference


class ForwardPlant:
    def __init__(self, kit: Path, backend: str, device: str):
        self.model, self.lower, names = load_plant(kit, device)
        self.data = mujoco.MjData(self.model)
        self.body = [self.model.body(n).id for n in LINKS]
        joints = [self.model.joint(n).id for n in names]
        self.q = self.model.jnt_qposadr[joints]
        self.v = self.model.jnt_dofadr[joints]
        self.nominal = self.lower.default_joint_position.numpy().reshape(29)
        meta = self.lower.module.metadata
        self.kp, self.kd = (
            np.asarray(meta[k].split(","), dtype=float)
            for k in ("joint_stiffness", "joint_damping")
        )
        self.sim = None
        if backend == "mjlab":
            if device != "cuda":
                raise ValueError("mjlab task physics requires --device cuda")
            from mjlab.sim import Simulation, SimulationCfg

            self.sim = Simulation(1, SimulationCfg(), model=self.model, device="cuda:0")
        elif backend != "mujoco":
            raise ValueError(f"Unknown physics backend {backend}")

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.lower.reset()
        self.data.qpos[self.q] = self.nominal
        mujoco.mj_forward(self.model, self.data)
        # 模型在自由基座零位上，以足底碰撞球定位地面，不使用示范的起始速度。
        feet = np.isin(self.model.geom_bodyid, self.body[3:])
        soles = feet & (self.model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
        if not soles.any():
            raise ValueError("G1 model must define sole collision spheres")
        self.data.qpos[2] -= np.min(self.data.geom_xpos[soles, 2] - self.model.geom_size[soles, 0])
        mujoco.mj_forward(self.model, self.data)
        if self.sim is not None:
            self.sim.reset()
            torch.cuda.synchronize()
            self.sim.data.qpos[0].copy_(
                torch.as_tensor(self.data.qpos, device="cuda", dtype=torch.float32)
            )
            self.sim.data.qvel[0].zero_()
            torch.cuda.synchronize()
            self.sim.forward()
            torch.cuda.synchronize()

    @property
    def pose(self):
        x, y = self.data.xpos[self.body[0], :2]
        r = self.data.xmat[self.body[0]].reshape(3, 3)
        return Pose2D(x, y, np.arctan2(r[1, 0], r[0, 0]))

    def measured(self):
        return tuple(
            torch.as_tensor(a[self.body], dtype=torch.float32)[None]
            for a in (self.data.xpos, self.data.xquat)
        )

    def observation(self, goal):
        r = self.data.xmat[self.body[0]].reshape(3, 3)
        error = r.T @ [goal.x - self.pose.x, goal.y - self.pose.y, 0.0]
        return pack_observation(
            self.data.qpos[self.q] - self.nominal,
            self.data.qvel[self.v],
            self.data.qvel[3:6],
            -r[2],
            error[:2],
            wrap_angle(goal.yaw - self.pose.yaw),
            np.zeros(3),
            0,
            r.T @ self.data.qvel[:3],
        )

    def step(self, c225):
        pos, quat = self.measured()
        ref = controller_reference(c225.reshape(1, 225), pos, quat, 0.0)

        def host_tensor(a):
            return torch.as_tensor(a, dtype=torch.float32)[None]

        target = self.lower(
            **ref,
            robot_root_quaternion_wxyz=quat[:, 0],
            robot_root_angular_velocity_b=host_tensor(self.data.qvel[3:6]),
            robot_joint_position=host_tensor(self.data.qpos[self.q]),
            robot_joint_velocity=host_tensor(self.data.qvel[self.v]),
        )[0].numpy()
        if self.sim is None:
            for _ in range(SUBSTEPS):
                tau = self.kp * (target - self.data.qpos[self.q]) - self.kd * self.data.qvel[self.v]
                self.data.ctrl[:] = np.clip(tau, *self.model.actuator_ctrlrange.T)
                mujoco.mj_step(self.model, self.data)
        else:
            self._gpu_step(target)
        mujoco.mj_forward(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise FloatingPointError("Non-finite physical state")
        return ref["reference_position_w"][0, 0].numpy()

    def _gpu_step(self, target):
        gpu = self.sim.data

        def array(x):
            return torch.as_tensor(x, device="cuda", dtype=torch.float32)

        kp, kd, limits, target = map(
            array, (self.kp, self.kd, self.model.actuator_ctrlrange, target)
        )
        for _ in range(SUBSTEPS):
            tau = kp * (target - gpu.qpos[0][self.q.tolist()]) - kd * gpu.qvel[0][self.v.tolist()]
            gpu.ctrl[0].copy_(tau.clamp(limits[:, 0], limits[:, 1]))
            # Warp 与 Torch 共享控制张量，本版单环境用显式同步保证顺序。
            torch.cuda.synchronize()
            self.sim.step()
            torch.cuda.synchronize()
        self.data.qpos[:] = gpu.qpos[0].cpu().numpy()
        self.data.qvel[:] = gpu.qvel[0].cpu().numpy()
        self.data.time = float(gpu.time[0].item())
