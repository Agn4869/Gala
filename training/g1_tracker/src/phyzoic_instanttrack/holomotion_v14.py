"""G1 actor interface from HorizonRobotics/HoloMotion v1.4.0 (5b51cc2).

Joint metadata comes from the published model_14000.onnx. Physics and the
InstantTrack world model use the robot specification's native joint order.
"""

from dataclasses import replace
import hashlib
from pathlib import Path

import torch
from instanttrack.mdp import MDP
from instanttrack.networks import Policy
from instanttrack.rotations import mv3

from .holomotion_schema import (
    ACTION_LIMIT, CURRENT_DIM, HISTORY, HISTORY_SCHEMA, JOINT_NAMES, METADATA, OBS_DIM, PROFILE, joint_values,
)


def official_action(action: torch.Tensor, to_official: torch.Tensor) -> torch.Tensor:
    """Native dimensionless action [...,29] -> clipped ONNX action in metadata order."""
    return action.clamp(-ACTION_LIMIT, ACTION_LIMIT)[..., to_official]


def robot_spec(robot):
    if len(robot.joint_names) != len(JOINT_NAMES) or set(robot.joint_names) != set(JOINT_NAMES):
        raise ValueError('HoloMotion v1.4.0 requires the published G1 joint set.')
    return replace(robot, default_joint_pos=joint_values('default_joint_pos'),
                   action_scale=joint_values('action_scale'))


def official_order(joint_names, device=None):
    return torch.tensor([joint_names.index(name) for name in JOINT_NAMES], device=device)


def _yaw(rotation):
    return torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])


def _sin_cos(angle):
    return torch.stack((angle.sin(), angle.cos()), dim=-1)


class HoloMotionMDP(MDP):
    """Same observations for physical sampling, replay and model imagination."""

    def __init__(self, kin, motion, default_q, xi_dim, sensing, *, joint_names):
        super().__init__(kin, motion, default_q, xi_dim, sensing)
        self.obs_dim = OBS_DIM
        self.order = official_order(joint_names, default_q.device)

    def current_features(self, S: tuple, a_prev: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """Return [...,134] at f. rotation maps body axes to world axes; q is in native order."""
        _, rotation, _, angular, q, qd = S
        m = self.motion
        reference_R = m.root_R[f]
        rotation_inv = rotation.transpose(-1, -2)
        # Preserve the order of the official actor observation schema.
        current = (
            -reference_R[..., 2, :], m.root_v_local[f], m.root_w_local[f],
            m.q[f][..., self.order], m.root_p[f][..., 2:3],
            _sin_cos(_yaw(reference_R) - _yaw(rotation)),
            -rotation[..., 2, :], mv3(rotation_inv, angular),
            (q - self.default_q)[..., self.order], qd[..., self.order],
            a_prev[..., self.order],
        )
        return torch.cat(current, dim=-1)

    def future_features(self, rotation: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """Return [...,470] at f+1..f+10. Legacy training uses raw world yaw at episode entry."""
        m = self.motion
        future = m.future_frames(f, HISTORY)
        reference_R, future_R = m.root_R[f], m.root_R[future]
        future_relative = rotation.transpose(-1, -2).unsqueeze(-3) @ future_R
        # Flatten each feature over the ten reference frames before concatenating.
        future_terms = (
            m.q[future][..., self.order], m.root_p[future][..., 2:3],
            -future_R[..., 2, :], m.root_v_local[future], m.root_w_local[future],
            _sin_cos(_yaw(future_R) - _yaw(reference_R).unsqueeze(-1)),
            future_relative[..., :2].flatten(-2),
        )
        return torch.cat([term.flatten(-2) for term in future_terms], dim=-1)

    def obs(self, S, a_prev, xi, f):
        return torch.cat((self.current_features(S, a_prev, f), self.future_features(S[1], f)), dim=-1)

    def add_noise(self, observation):
        return observation


class HoloMotionPolicy(Policy):
    """Lightweight InstantTrack actor with a one-step HoloMotion observation."""

    def __init__(self, joint_names, cfg):
        widths = {name: tuple(map(int, cfg[name].split(','))) for name in ('enc_hidden', 'dec_hidden')}
        super().__init__(CURRENT_DIM, OBS_DIM - CURRENT_DIM, len(JOINT_NAMES), hist=1,
                         experts=cfg.get('pi_experts', 1), simba_arch=cfg.get('pi_simba', ''), **widths)
        self.register_buffer('to_official', official_order(joint_names))
        self.register_buffer('to_native', self.to_official.argsort())
        self.register_buffer('q_default', torch.tensor([joint_values('default_joint_pos')[name] for name in joint_names]))
        self.register_buffer('alpha', torch.tensor([joint_values('action_scale')[name] for name in joint_names]))
        self.residual = cfg.get('ref_residual', 0.)

    def forward(self, obs_hist, goal=None, z=None):
        reference = obs_hist[:, -1, CURRENT_DIM:]
        action = super().forward(obs_hist[..., :CURRENT_DIM], reference)
        if self.residual:
            # The first future field starts with next-frame joint angles. Convert
            # them to a native-order action offset using q_default and alpha.
            q_next = reference[..., :len(JOINT_NAMES)][..., self.to_native]
            action = action + self.residual * (q_next - self.q_default) / self.alpha
        return action

    @torch.no_grad()
    def update_observation_stats(self, obs):
        self.obs_norm.update(obs[..., :CURRENT_DIM])
        self.goal_norm.update(obs[..., CURRENT_DIM:])


def make_holomotion_policy(joint_names, cfg):
    if cfg.get('holomotion_joint'):
        from .holomotion_joint import JointHoloMotionPolicy
        return JointHoloMotionPolicy(joint_names, cfg)
    if cfg.get('holomotion_temporal'):
        from .holomotion_temporal import TemporalHoloMotionPolicy
        return TemporalHoloMotionPolicy(joint_names, cfg)
    return HoloMotionPolicy(joint_names, cfg)


class OnnxActor(torch.nn.Module):
    """Stateless obs/actions branch supported by the official simulator."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, obs):
        return official_action(self.policy(obs.unsqueeze(1)), self.policy.to_official)


def checkpoint_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_onnx_actor(path, checkpoint, to_native, *, temporal=False, joint=False):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    metadata = session.get_modelmeta().custom_metadata_map
    expected = dict(METADATA, policy_profile=PROFILE, checkpoint_sha256=checkpoint_hash(checkpoint))
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError('ONNX metadata does not match the selected checkpoint or the HoloMotion contract.')
    expected_inputs = [('obs', [1, OBS_DIM], 'tensor(float)')]
    expected_outputs = [('actions', [1, 29], 'tensor(float)')]
    if joint:
        if metadata.get('history_window') != HISTORY_SCHEMA:
            raise ValueError('Expected fixed-window ONNX metadata.')
        expected_inputs = [('obs', [1, HISTORY, OBS_DIM], 'tensor(float)')]
    if temporal:
        from .holomotion_temporal import CACHE_SHAPE, CONTEXT
        if metadata.get('holomotion_temporal') != 'true':
            raise ValueError('Expected temporal ONNX metadata.')
        expected_inputs += [('past_key_values', list(CACHE_SHAPE), 'tensor(float)'),
                            ('step_idx', [1], 'tensor(int64)')]
        expected_outputs += [('present_key_values', list(CACHE_SHAPE), 'tensor(float)')]
        cache = torch.zeros(CACHE_SHAPE).numpy()
    else:
        cache = None
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if ([(node.name, node.shape, node.type) for node in inputs] != expected_inputs
            or [(node.name, node.shape, node.type) for node in outputs] != expected_outputs):
        raise ValueError('Unexpected HoloMotion ONNX tensor signature.')

    def infer(history, goal):
        nonlocal cache
        obs = history if joint else history[:, -1, :OBS_DIM]
        feed = {'obs': obs.contiguous().numpy()}
        if temporal:
            step = history[:, -1, OBS_DIM].long()
            # Reset on the absolute episode step before wrapping the ONNX input.
            if not step.item():
                cache.fill(0)
            feed.update(past_key_values=cache, step_idx=step.remainder(CONTEXT).numpy())
            actions, cache = session.run(None, feed)
        else:
            actions, = session.run(['actions'], feed)
        return torch.from_numpy(actions)[..., to_native]

    return infer
