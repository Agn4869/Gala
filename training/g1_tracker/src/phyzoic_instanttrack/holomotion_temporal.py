"""One-layer causal attention for the HoloMotion-compatible InstantTrack actor."""

import torch
from torch import nn

from .holomotion_v14 import CURRENT_DIM, OBS_DIM, HoloMotionPolicy, official_action

CONTEXT = 32
HEADS = 4
HEAD_DIM = 16
# ONNX axes: layer, key/value, batch, time, head, head dimension.
CACHE_SHAPE = (1, 2, 1, CONTEXT, HEADS, HEAD_DIM)


def stamp_observation(obs, step):
    # Only internal history tokens carry the episode step as a 605th value.
    return torch.cat((obs, step.unsqueeze(-1).to(obs.dtype)), dim=-1)


class TemporalHoloMotionPolicy(HoloMotionPolicy):
    """The local actor plus a causal attention residual over up to 32 observations.

    Keys and values depend on the input token only. Rebuilding a replay window
    and appending to the inference cache therefore have the same semantics.
    """

    def __init__(self, joint_names, cfg):
        super().__init__(joint_names, cfg)
        width = HEADS * HEAD_DIM
        self.embed = nn.Linear(OBS_DIM, width)
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, HEADS * (HEAD_DIM - 1))
        self.attention_output = nn.Linear(HEADS * (HEAD_DIM - 1), width)
        self.feedforward = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                         nn.SiLU(), nn.Linear(2 * width, width))
        self.temporal_action = nn.Linear(width, len(joint_names))
        nn.init.zeros_(self.temporal_action.bias)
        with torch.no_grad():
            self.temporal_action.weight.mul_(0.01)
        self.register_buffer('offsets', torch.arange(CONTEXT - 1, -1, -1), persistent=False)
        self.register_buffer('frequencies', 10000 ** (-torch.arange(0, HEAD_DIM, 2) / HEAD_DIM),
                             persistent=False)

    def _rotate(self, x, step):
        # Match the official evaluator, which wraps step_idx every 32 calls.
        angle = (step.remainder(CONTEXT).float().unsqueeze(-1) * self.frequencies).unsqueeze(-2)
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack((even * angle.cos() - odd * angle.sin(),
                            even * angle.sin() + odd * angle.cos()), dim=-1).flatten(-2)

    def _token(self, obs):
        normalized = torch.cat((self.obs_norm(obs[..., :CURRENT_DIM]),
                                self.goal_norm(obs[..., CURRENT_DIM:])), dim=-1)
        return self.embed(normalized)

    def _keys_values(self, norm, step):
        key = self._rotate(self.key(norm).unflatten(-1, (HEADS, HEAD_DIM)), step)
        value = self.value(norm).unflatten(-1, (HEADS, HEAD_DIM - 1))
        # Store validity in the spare value channel. A zeroed cache is empty,
        # even when the official runtime wraps step_idx back to zero.
        value = torch.cat((value, torch.ones_like(value[..., :1])), dim=-1)
        return key, value

    def _action(self, obs, token, norm, step, key, value, valid):
        query = self._rotate(self.query(norm).unflatten(-1, (HEADS, HEAD_DIM)), step)
        score = (key * query.unsqueeze(1)).sum(-1) * HEAD_DIM ** -0.5
        weights = score.masked_fill(~valid.unsqueeze(-1), -1e4).softmax(dim=1)
        attended = (weights.unsqueeze(-1) * value[..., :-1]).sum(1).flatten(-2)
        hidden = token + self.attention_output(attended)
        hidden = hidden + self.feedforward(hidden)
        return super().forward(obs.unsqueeze(1)) + self.temporal_action(hidden)

    def forward(self, obs_hist, goal=None, z=None):
        obs, step = obs_hist[..., :OBS_DIM], obs_hist[..., OBS_DIM].long()
        token = self._token(obs)
        norm = self.norm(token)
        key, value = self._keys_values(norm, step)
        latest = step[:, -1]
        # Replay pads missing history with the oldest available frame.
        # Compare absolute episode steps so each real frame is attended once.
        valid = step == latest.unsqueeze(-1) - self.offsets
        return self._action(obs[:, -1], token[:, -1], norm[:, -1], latest, key, value, valid)

    def cached_step(self, obs, cache, step):
        token = self._token(obs)
        norm = self.norm(token)
        key, value = self._keys_values(norm, step)
        # Drop the oldest entry and append the current token before attending.
        keys = torch.cat((cache[0, 0, :, 1:], key.unsqueeze(1)), dim=1)
        values = torch.cat((cache[0, 1, :, 1:], value.unsqueeze(1)), dim=1)
        valid = values[..., 0, -1] > 0
        actions = self._action(obs, token, norm, step, keys, values, valid)
        return actions, torch.stack((keys, values), dim=0).unsqueeze(0)


class TemporalOnnxActor(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, obs, past_key_values, step_idx):
        actions, present = self.policy.cached_step(obs, past_key_values, step_idx)
        return official_action(actions, self.policy.to_official), present
