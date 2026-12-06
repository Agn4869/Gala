"""Differentiable PyTorch forward kinematics over versioned robot-model data."""

from __future__ import annotations

import numpy as np
import torch

from .kinematics_data import load_artifact
from .robot import RobotSpec
from .rotations import axis_angle_to_mat, mm3, mv3, quat_to_mat


class Kinematics:
    def __init__(self, robot: RobotSpec, device: str, *, exported: bool = False):
        if exported:
            values = load_artifact(robot)
        else:
            values = self._mujoco_model(robot)
        bodies, parent, joint_idx, axes, offs_p, offs_R, lo, hi = values
        self.device = device
        self.body_names = bodies
        self.parent = parent
        self.joint_idx = joint_idx
        self.axes = torch.tensor(np.array(axes), dtype=torch.float32, device=device)
        self.off_p = torch.tensor(np.array(offs_p), dtype=torch.float32, device=device)
        self.off_R = quat_to_mat(torch.tensor(np.array(offs_R), dtype=torch.float32, device=device))
        self.tracked_idx = [bodies.index(n) for n in robot.tracked_bodies]
        self.num_bodies = len(bodies)
        depth = [0] * self.num_bodies
        for i in range(self.num_bodies):
            if parent[i] >= 0:
                depth[i] = depth[parent[i]] + 1
        self.layers = tuple(tuple(i for i, d in enumerate(depth) if d == level)
                            for level in range(max(depth) + 1))
        self.layer_indices = tuple(
            (torch.tensor(nodes, dtype=torch.long, device=device),
             torch.tensor([joint_idx[i] for i in nodes], dtype=torch.long, device=device))
            for nodes in self.layers[1:]
        )
        self.layered = False
        self.q_lo = torch.tensor(lo, dtype=torch.float32, device=device)
        self.q_hi = torch.tensor(hi, dtype=torch.float32, device=device)

    @staticmethod
    def _mujoco_model(robot: RobotSpec):
        import mujoco

        m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
        jname_to_idx = {n: i for i, n in enumerate(robot.joint_names)}
        # moving bodies in tree order (mujoco orders parents before children)
        bodies, parent, joint_idx, axes, offs_p, offs_R = [], [], [], [], [], []
        mj_to_local = {}
        for b in range(1, m.nbody):
            name = m.body(b).name
            if m.body_jntnum[b] == 0:
                continue  # fixed links are merged visually only; none are tracked
            jid = m.body_jntadr[b]
            mj_to_local[b] = len(bodies)
            bodies.append(name)
            if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                parent.append(-1)
                joint_idx.append(-1)
            else:
                pb = m.body_parentid[b]
                while pb not in mj_to_local:  # skip fixed parents
                    raise RuntimeError(f"fixed parent for {name}")
                parent.append(mj_to_local[pb])
                joint_idx.append(jname_to_idx[m.joint(jid).name])
            axes.append(m.jnt_axis[jid].copy())
            offs_p.append(m.body_pos[b].copy())
            offs_R.append(m.body_quat[b].copy())
        # joint limits (in joint_names order)
        lo, hi = np.zeros(robot.num_joints), np.zeros(robot.num_joints)
        for j in range(m.njnt):
            n = m.joint(j).name
            if n in jname_to_idx:
                lo[jname_to_idx[n]], hi[jname_to_idx[n]] = m.jnt_range[j]
        return bodies, parent, joint_idx, axes, offs_p, offs_R, lo, hi

    def forward(self, p, R, v, w, q, qd, all_bodies: bool = False):
        """Tracked-body world positions, rotations, linear (link-origin) and angular velocities.

        Args:
            p, R, v, w: root position (B,3), rotation (B,3,3), world lin/ang velocity (B,3).
            q, qd: joint positions/velocities (B,J) in joint_names order.
        """
        if self.layered:
            return self._forward_layered(p, R, v, w, q, qd, all_bodies)
        P, Rs, V, W = [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies
        for i in range(self.num_bodies):
            par = self.parent[i]
            if par < 0:
                P[i], Rs[i], V[i], W[i] = p, R, v, w
                continue
            j = self.joint_idx[i]
            Rp = Rs[par]
            pi = P[par] + mv3(Rp, self.off_p[i])
            R_off = mm3(Rp, self.off_R[i])
            Ri = mm3(R_off, axis_angle_to_mat(self.axes[i], q[..., j]))
            axis_w = mv3(R_off, self.axes[i])
            wi = W[par] + axis_w * qd[..., j : j + 1]
            vi = V[par] + torch.cross(W[par], pi - P[par], dim=-1)
            P[i], Rs[i], V[i], W[i] = pi, Ri, vi, wi
        idx = range(self.num_bodies) if all_bodies else self.tracked_idx
        return (
            torch.stack([P[i] for i in idx], -2),
            torch.stack([Rs[i] for i in idx], -3),
            torch.stack([V[i] for i in idx], -2),
            torch.stack([W[i] for i in idx], -2),
        )

    def _forward_layered(self, p, R, v, w, q, qd, all_bodies: bool = False):
        """Vectorized FK over one tree-depth at a time (siblings share one batched op)."""
        P, Rs, V, W = [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies
        roots = self.layers[0]
        for i in roots:
            P[i], Rs[i], V[i], W[i] = p, R, v, w
        for nodes, (body_ids, joint_ids) in zip(self.layers[1:], self.layer_indices, strict=True):
            parents = [self.parent[i] for i in nodes]
            Rp = torch.stack([Rs[i] for i in parents], dim=1)
            Pp = torch.stack([P[i] for i in parents], dim=1)
            Vp = torch.stack([V[i] for i in parents], dim=1)
            Wp = torch.stack([W[i] for i in parents], dim=1)
            off_p, off_R, axes = self.off_p[body_ids], self.off_R[body_ids], self.axes[body_ids]
            pi = Pp + mv3(Rp, off_p)
            R_off = mm3(Rp, off_R)
            angle = q.index_select(-1, joint_ids)
            Ri = mm3(R_off, axis_angle_to_mat(axes, angle))
            axis_w = mv3(R_off, axes)
            wi = Wp + axis_w * qd.index_select(-1, joint_ids).unsqueeze(-1)
            vi = Vp + torch.cross(Wp, pi - Pp, dim=-1)
            for k, i in enumerate(nodes):
                P[i], Rs[i], V[i], W[i] = pi[:, k], Ri[:, k], vi[:, k], wi[:, k]
        idx = range(self.num_bodies) if all_bodies else self.tracked_idx
        return (
            torch.stack([P[i] for i in idx], -2),
            torch.stack([Rs[i] for i in idx], -3),
            torch.stack([V[i] for i in idx], -2),
            torch.stack([W[i] for i in idx], -2),
        )
