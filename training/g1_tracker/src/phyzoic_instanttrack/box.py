"""Object-conditioned SuperMimic for G1. All learner and reference quantities are Z-up."""
from pathlib import Path
import json
import numpy as np
import torch
from instanttrack.mdp import MDP, flatten_state, unflatten_state
from instanttrack.motion import MotionLib
from instanttrack.networks import WorldModel
from instanttrack.rotations import quat_to_rotvec, mat_to_quat, quat_to_mat, so3_exp
from .frames import basis
from .settings import z_up_host


class BoxMotion(MotionLib):
    @staticmethod
    def from_dir(path, robot, kin, device):
        files = sorted(Path(path).glob("*.csv"))
        if len(files) != 1:
            raise ValueError("Each box task requires one paired robot and object trajectory.")
        def read(file):
            p, r, q, _ = robot.load_motion(file)
            return p, r, q, 50.
        motion = BoxMotion([str(files[0])], kin, device, read)
        with np.load(files[0].with_suffix(".npz"), allow_pickle=False) as data:
            box = torch.as_tensor(data["box"], device=device, dtype=torch.float32)
        motion.box = torch.cat((box[:, :3], quat_to_rotvec(box[:, 3:7]), box[:, 7:]), -1)
        motion.task = json.loads(files[0].with_suffix(".json").read_text(encoding="utf-8"))
        if len(box) != motion.num_frames or not torch.isfinite(box).all():
            raise ValueError("Mismatched box and robot reference frames.")
        return motion


def pack_box_state(s):
    return torch.cat((flatten_state(s[:6]), s[6]), -1)


def unpack_box_state(x):
    return (*unflatten_state(x[..., :-12]), x[..., -12:])


class BoxWorldModel(WorldModel):
    """One coupled dynamics network predicts both robot and free-object increments."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, extra_input=15, extra_output=12)

    def inputs(self, s, a, previous, context):
        box = s[6]
        return torch.cat((super().inputs(s[:6], a, previous, context), box, box[..., :3] - s[0]), -1)

    def targets(self, s, next_state):
        return torch.cat((super().targets(s[:6], next_state[:6]), next_state[6] - s[6]), -1)

    def apply_delta(self, s, delta):
        return (*super().apply_delta(s[:6], delta[..., :-12]), s[6] + delta[..., -12:])

    def state_error(self, predicted, actual):
        return torch.cat((super().state_error(predicted[:6], actual[:6]), predicted[6] - actual[6]), -1)


class BoxMDP(MDP):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.obs_dim += 15
        self.critic_extra += 15
        self.obs_noise = torch.cat((self.obs_noise, self.obs_noise.new_zeros(15)))
        self.obs_scale = torch.cat((self.obs_scale, self.obs_scale.new_ones(15)))

    def object_features(self, s, frame):
        box = s[6]
        return torch.cat((box[..., :3] - s[0], box[..., 3:], self.motion.box[frame, :3] - box[..., :3]), -1)

    def obs(self, s, previous, context, frame):
        return torch.cat((super().obs(s[:6], previous, context, frame), self.object_features(s, frame)), -1)

    def critic_features(self, s, frame, context):
        return torch.cat((super().critic_features(s[:6], frame, context), self.object_features(s, frame)), -1)

    def reward(self, s, f, a, a_prev, terms=False, **kwargs):
        base = super().reward(s[:6], f, a, a_prev, terms=terms, **kwargs)
        robot_reward = base[0] if terms else base
        error = s[6] - self.motion.box[f]
        position = error[..., :3].square().sum(-1)
        rotation = error[..., 3:6].square().sum(-1)
        velocity = error[..., 6:9].square().sum(-1)
        object_reward = (.6 * torch.exp(-position / .12**2) + .25 * torch.exp(-position / .40**2)
                         + .10 * torch.exp(-rotation / .5**2) + .05 * torch.exp(-velocity))
        reward = .65 * robot_reward + .035 * object_reward
        return (reward, dict(base[1], box_position_error_m2=position)) if terms else reward

    def termination(self, s, frame):
        fallen = super().termination(s, frame)
        if self.motion.task['task'] == 'place':
            lost = (s[6][..., :3]-self.motion.box[frame,:3]).square().sum(-1) > .35**2
            return fallen | lost
        return fallen

    def soft_termination(self, s, frame):
        fallen = super().soft_termination(s, frame)
        if self.motion.task['task'] == 'place':
            error = (s[6][..., :3]-self.motion.box[frame,:3]).norm(dim=-1)
            return 1.-(1.-fallen)*torch.sigmoid((.35-error)/.025)
        return fallen


def add_box_scene(cfg, motion, sensors):
    from dataclasses import replace
    from phyzoiclab.assets import AssetInitialStateCfg, RigidObjectCfg
    from phyzoiclab.sensors import ContactSensorCfg
    entities = dict(cfg.entities)
    entities["box"] = RigidObjectCfg(name="payload", prim_path="/main/Scene/payload", primitive="box",
        size=(.30,.32,.36) if z_up_host() else (.30,.36,.32), mass=1.5, friction=1., color=(.9, .49, .12),
        init_state=AssetInitialStateCfg(pos=(.44,.04,.18) if z_up_host() else (.44,.18,-.04)))
    filters = {"left_hand": "humanoid::left_rubber_hand", "right_hand": "humanoid::right_rubber_hand",
               "floor": "ground"}
    if "table" in motion.task:
        x, y, h, dx, dy = motion.task["table"]
        entities["table"] = RigidObjectCfg(name="landing_table", prim_path="/main/Scene/landing_table",
            primitive="box", size=(dx,dy,h) if z_up_host() else (dx,h,dy), static=True, track_state=False, friction=.9,
            color=(.23, .51, .68), init_state=AssetInitialStateCfg(pos=(x,y,h/2) if z_up_host() else (x,h/2,-y)))
        filters["table_top"] = "landing_table"
    if sensors:
        for name, target in filters.items():
            entities[name] = ContactSensorCfg(name="payload_"+name, prim_path="payload",
                filter_paths=(target,), track_forces=False)
        if "table" in motion.task:
            for side in ('left','right'):
                name=side+'_foot_floor'
                entities[name]=ContactSensorCfg(name=name, prim_path='ground',
                    filter_paths=('humanoid::'+side+'_ankle_roll_link',),track_forces=False)
    return replace(cfg, entities=entities)


def read_box(asset, origins):
    raw = asset.data.root_state_w
    b = basis(raw.device, raw.dtype)
    rot = quat_to_rotvec(raw[:, (6, 3, 4, 5)]) @ b
    return torch.cat(((raw[:, :3] - origins) @ b, rot, raw[:, 7:10] @ b, raw[:, 10:13] @ b), -1)


def reset_box(asset, origins, reference, ids, mask):
    b = basis(reference.device, reference.dtype)
    rot = mat_to_quat(so3_exp(reference[:, 3:6] @ b.T))
    raw = asset.data.root_state_w.clone()
    raw[ids] = torch.cat((reference[:, :3] @ b.T + origins[ids], rot[:, (1, 2, 3, 0)],
                          reference[:, 6:9] @ b.T, reference[:, 9:12] @ b.T), -1)
    asset.write_root_state_to_sim(raw, env_mask=mask)
