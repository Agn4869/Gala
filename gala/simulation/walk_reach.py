"""Single-G1 MuJoCo environment using the pinned frozen lower controller.

CPU MuJoCo physics + CUDA HoloMotion inference is a correctness baseline,
not a massively parallel replacement for HoloBoxing's Warp training env.
"""
import json
from pathlib import Path
import numpy as np
import mujoco
import torch
from gala.learning.data import pack_observation
from gala.whole_body.gait import LINK_NAMES
from gala.whole_body.holomotion import create_sim_controller
from gala.whole_body.learned_reference import controller_reference


def yaw(r):
    return np.arctan2(r[1,0],r[0,0])


def wrap(a):
    return (a+np.pi)%(2*np.pi)-np.pi


class WalkReach:
    dt=.02

    def __init__(self, config):
        self.cfg=json.loads(Path(config).read_text(encoding="utf8"))
        c=self.cfg
        self.device=c.get("device","cuda:0")
        self.model=mujoco.MjModel.from_xml_path(c["scene_xml"])
        self.data=mujoco.MjData(self.model)
        self.names=tuple(c["joint_names"])
        self.ids=[self.model.joint(n).id for n in self.names]
        if len(self.ids)!=29 or len(set(self.ids))!=29:
            raise ValueError("expected 29 unique body joints in ONNX order")
        if any(self.model.jnt_type[j]!=mujoco.mjtJoint.mjJNT_HINGE for j in self.ids):
            raise ValueError("body joints must be hinges")
        self.qidx=self.model.jnt_qposadr[self.ids]
        self.vidx=self.model.jnt_dofadr[self.ids]
        self.bodies=[self.model.body(n).id for n in LINK_NAMES]
        self.root=self.bodies[0]
        root_joints=np.flatnonzero(self.model.jnt_bodyid==self.root)
        if len(root_joints)!=1 or self.model.jnt_type[root_joints[0]]!=mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("pelvis must have a free joint")
        self.act=np.array([self.model.actuator(n).id for n in c["actuator_names"]])
        if len(self.act)!=29 or len(set(self.act))!=29:
            raise ValueError("expected one actuator per body joint")
        for j,a in zip(self.ids,self.act):
            if (self.model.actuator_trntype[a]!=mujoco.mjtTrn.mjTRN_JOINT
                or self.model.actuator_trnid[a,0]!=j
                or self.model.actuator_dyntype[a]!=mujoco.mjtDyn.mjDYN_NONE
                or self.model.actuator_gaintype[a]!=mujoco.mjtGain.mjGAIN_FIXED
                or self.model.actuator_biastype[a]!=mujoco.mjtBias.mjBIAS_NONE
                or not np.isclose(self.model.actuator_gainprm[a,0],1)
                or not np.isclose(self.model.actuator_gear[a,0],1)):
                raise ValueError("scene must use unit-gear direct torque motors in declared order")
        self.lower=create_sim_controller(config_path=c["lower_config"],onnx_path=c["lower_onnx"],
            robot_file_path=c["robot_fk_xml"],scene_joint_names=self.names,
            cache_directory=c.get("cache_directory","runs/lower_cache"),device=self.device)
        meta=self.lower.module.metadata
        def gains(key):
            v=np.array([float(x) for x in meta[key].split(",")])
            if v.shape!=(29,) or not np.isfinite(v).all() or (v<0).any():
                raise ValueError("invalid controller metadata "+key)
            return v
        self.kp,self.kd=gains("joint_stiffness"),gains("joint_damping")
        self.nominal=self.lower.default_joint_position.detach().cpu().numpy()
        self.effort=np.asarray(c["effort_limits_nm"],dtype=float)
        if self.effort.shape!=(29,) or not np.isfinite(self.effort).all() or (self.effort<=0).any():
            raise ValueError("positive effort limits required in ONNX order")
        self.goal=np.asarray(c["goal_xy_yaw"],dtype=float)
        self.wrist=np.asarray(c["right_wrist_goal_world"],dtype=float)
        if self.goal.shape!=(3,) or self.wrist.shape!=(3,) or not np.isfinite([*self.goal,*self.wrist]).all():
            raise ValueError("invalid task goals")
        self.ground=float(c.get("ground_z",0))
        self.table={self.model.geom(n).id for n in c["table_geom_names"]}
        if not self.table:
            raise ValueError("table geoms required for contact evaluation")
        self.robot_geoms=set()
        for i,b in enumerate(self.model.geom_bodyid):
            while b and b!=self.root:
                b=self.model.body_parentid[b]
            if b==self.root:
                self.robot_geoms.add(i)
        self.substeps=round(self.dt/self.model.opt.timestep)
        if self.substeps<1 or not np.isclose(self.substeps*self.model.opt.timestep,self.dt):
            raise ValueError("physics timestep must divide 20 ms exactly")
        self.limit=int(c.get("max_steps",750))
        self.reset()

    def tensor(self,x):
        return torch.as_tensor(np.array(x,copy=True),dtype=torch.float32,device=self.device)

    def reset(self,qpos=None):
        mujoco.mj_resetData(self.model,self.data)
        if qpos is None:
            self.data.qpos[self.qidx]=self.nominal
        else:
            qpos=np.asarray(qpos)
            if qpos.shape!=(self.model.nq,) or not np.isfinite(qpos).all():
                raise ValueError("invalid initial qpos")
            self.data.qpos[:]=qpos
        mujoco.mj_forward(self.model,self.data)
        self.lower.reset()
        self.phase=0
        self.steps=0
        self.hold=0
        return self.observation()

    def measured(self):
        return self.tensor(self.data.xpos[self.bodies][None]),self.tensor(self.data.xquat[self.bodies][None])

    def _kin(self):
        r=self.data.xmat[self.root].reshape(3,3)
        v=np.zeros(6)
        mujoco.mj_objectVelocity(self.model,self.data,mujoco.mjtObj.mjOBJ_BODY,self.root,v,1)
        return r,v[:3],v[3:]

    def metrics(self):
        r,omega,vel=self._kin()
        p=self.data.xpos[self.root]
        return dict(distance=float(np.linalg.norm(self.goal[:2]-p[:2])),
            yaw_error=float(abs(wrap(self.goal[2]-yaw(r)))),
            wrist_error=float(np.linalg.norm(self.wrist-self.data.xpos[self.bodies[2]])),
            speed=float(np.linalg.norm(vel)),angular_speed=float(np.linalg.norm(omega)))

    def observation(self):
        r,omega,vel=self._kin()
        p=self.data.xpos[self.root]
        m=self.metrics()
        if self.phase==0 and m["distance"]<=.15 and m["yaw_error"]<=np.deg2rad(10) and m["speed"]<=.10:
            self.phase=1
        if self.phase==1 and (m["distance"]>.20 or m["yaw_error"]>np.deg2rad(15)):
            self.phase=0
        goal_world=np.array([*self.goal[:2],p[2]])
        return pack_observation(self.data.qpos[self.qidx]-self.nominal,self.data.qvel[self.vidx],
            omega,r.T@np.array([0.,0.,-1.]),(r.T@(goal_world-p))[:2],
            wrap(self.goal[2]-yaw(r)),r.T@(self.wrist-p),self.phase,vel)

    def style(self):
        """64-D instantaneous features; AMP uses consecutive pairs."""
        r,omega,_=self._kin()
        return np.concatenate((self.data.qpos[self.qidx]-self.nominal,self.data.qvel[self.vidx],
                               omega,r.T@np.array([0.,0.,-1.]))).astype(np.float32)

    def step(self,c225):
        old=self.metrics()
        pos,quat=self.measured()
        _,omega,_=self._kin()
        ref=controller_reference(self.tensor(c225).reshape(1,225),pos,quat,self.ground)
        with torch.inference_mode():
            target=self.lower(**ref,robot_root_quaternion_wxyz=quat[:,0],
                robot_root_angular_velocity_b=self.tensor(omega[None]),
                robot_joint_position=self.tensor(self.data.qpos[self.qidx][None]),
                robot_joint_velocity=self.tensor(self.data.qvel[self.vidx][None]))
        target=target[0].detach().cpu().numpy()
        if not np.isfinite(target).all():
            raise RuntimeError("nonfinite joint target")
        limited=self.model.jnt_limited[self.ids].astype(bool)
        target[limited]=np.clip(target[limited],self.model.jnt_range[self.ids][limited,0],
                                self.model.jnt_range[self.ids][limited,1])
        collision=False
        for _ in range(self.substeps):
            effort=self.kp*(target-self.data.qpos[self.qidx])-self.kd*self.data.qvel[self.vidx]
            self.data.ctrl[self.act]=np.clip(effort,-self.effort,self.effort)
            mujoco.mj_step(self.model,self.data)
            for i in range(self.data.ncon):
                a,b=self.data.contact[i].geom
                collision |= (a in self.table and b in self.robot_geoms) or (b in self.table and a in self.robot_geoms)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise RuntimeError("nonfinite physics state")
        self.steps+=1
        obs=self.observation()
        m=self.metrics()
        r,_,_=self._kin()
        fall=bool(self.data.xpos[self.root,2]-self.ground<float(self.cfg.get("min_pelvis_height",.45)) or r[2,2]<.6)
        reached=(self.phase==1 and m["distance"]<=.15 and m["yaw_error"]<=np.deg2rad(10)
                 and m["wrist_error"]<=.05 and m["speed"]<=.05 and m["angular_speed"]<=.2)
        self.hold=self.hold+1 if reached and not collision and not fall else 0
        success=self.hold>=100
        done=bool(success or fall or collision or self.steps>=self.limit)
        reward=2*(old["distance"]-m["distance"])+.2*(old["yaw_error"]-m["yaw_error"])
        if self.phase==1:
            reward+=2*(old["wrist_error"]-m["wrist_error"])+.02*np.exp(-10*m["wrist_error"])
        reward+=.01*float(reached)-.001
        reward+=2*float(success)-2*float(fall or collision)
        return obs,float(reward),done,dict(m,success=success,fall=fall,collision=collision,hold=self.hold)
