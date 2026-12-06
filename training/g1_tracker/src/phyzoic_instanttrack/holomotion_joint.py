"""Fixed-window adaptation of MetaCircle's Joint Attention token policy to HoloMotion."""
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from instanttrack import networks
from .holomotion_v14 import CURRENT_DIM, OBS_DIM, JOINT_NAMES, joint_values, official_order, official_action

from .holomotion_schema import HISTORY, FUTURE_WIDTHS

WIDTH, HEADS = 192, 4


def future_tokens(reference: torch.Tensor) -> torch.Tensor:
    """Normalized field-major [B,470] -> chronological [B,10,47]."""
    # HoloMotion flattens each field over ten frames before appending the next field.
    groups = reference.split([HISTORY * w for w in FUTURE_WIDTHS], dim=-1)
    return torch.cat([x.reshape(-1, HISTORY, w) for x, w in zip(groups, FUTURE_WIDTHS)], -1)


class TokenStream(nn.Module):
    def __init__(self, features, positions):
        super().__init__()
        self.stem = nn.Linear(features, WIDTH)
        phase = positions[:, None] * 10000 ** (-torch.arange(0, WIDTH, 2) / WIDTH)
        self.register_buffer('position', torch.stack((phase.sin(), phase.cos()), -1).flatten(-2),
                             persistent=False)
        self.norm = nn.LayerNorm(WIDTH)
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.key = nn.Linear(WIDTH, WIDTH, bias=False)
        self.value = nn.Linear(WIDTH, WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.ff_norm = nn.LayerNorm(WIDTH)
        self.gate = nn.Linear(WIDTH, 512)
        self.ff_value = nn.Linear(WIDTH, 512)
        self.down = nn.Linear(512, WIDTH)

    def project(self, x):
        normalized = self.norm(x)
        located = normalized + self.position
        return self.query(located), self.key(located), self.value(normalized)

    def finish(self, x, attended):
        x = x + self.out(attended)
        normalized = self.ff_norm(x)
        return x + self.down(F.silu(self.gate(normalized)) * self.ff_value(normalized))


class JointHoloMotionPolicy(nn.Module):
    def __init__(self, joint_names, cfg):
        super().__init__()
        self.history = TokenStream(CURRENT_DIM, torch.arange(1 - HISTORY, 1))
        self.reference = TokenStream(sum(FUTURE_WIDTHS), torch.arange(1, HISTORY + 1))
        self.readout = nn.Linear(2 * HISTORY * WIDTH, WIDTH)
        self.action = nn.Linear(WIDTH, len(JOINT_NAMES))
        with torch.no_grad():
            self.action.weight.mul_(0.01)
            self.action.bias.zero_()
        self.obs_norm = networks.RunningNorm(CURRENT_DIM)
        self.goal_norm = networks.RunningNorm(OBS_DIM - CURRENT_DIM)
        self.register_buffer('to_official', official_order(joint_names))
        self.register_buffer('to_native', self.to_official.argsort())
        for key, name in [('default_joint_pos', 'q_default'), ('action_scale', 'alpha')]:
            mapping = joint_values(key)
            self.register_buffer(name, torch.tensor([mapping[j] for j in joint_names]))
        self.residual = cfg.get('ref_residual', 0.)

    @torch.no_grad()
    def update_observation_stats(self, obs):
        self.obs_norm.update(obs[..., :CURRENT_DIM])
        self.goal_norm.update(obs[..., CURRENT_DIM:])

    def forward(self, obs_hist: torch.Tensor | tuple[torch.Tensor, torch.Tensor], goal=None, z=None) -> torch.Tensor:
        """[B,10,604] or ([B,10,134],[B,470]) -> [B,29] in native joint order."""
        if isinstance(obs_hist, tuple):  # compact replay / imagination state
            current, latest = obs_hist
        else:
            current, latest = obs_hist[..., :CURRENT_DIM], obs_hist[:, -1, CURRENT_DIM:]
        amp = networks.AMP_DTYPE
        context = torch.autocast('cuda', dtype=amp) if amp is not None and current.is_cuda else nullcontext()
        with context:
            h = self.history.stem(self.obs_norm(current))
            r = self.reference.stem(future_tokens(self.goal_norm(latest)))
            q, k, v = (torch.cat((a, b), 1).reshape(-1, 2 * HISTORY, HEADS, WIDTH // HEADS).transpose(1, 2)
                       for a, b in zip(self.history.project(h), self.reference.project(r)))
            if torch.onnx.is_in_onnx_export():
                weights = (q @ k.transpose(-2, -1) * (WIDTH // HEADS) ** -0.5).softmax(-1)
                attended = weights @ v
            else:
                attended = F.scaled_dot_product_attention(q, k, v)
            attended = attended.transpose(1, 2).reshape(-1, 2 * HISTORY, WIDTH)
            history = self.history.finish(h, attended[:, :HISTORY])
            reference = self.reference.finish(r, attended[:, HISTORY:])
            hidden = self.readout(torch.cat((history.flatten(1), reference.flatten(1)), -1))
            action = self.action(F.silu(hidden)).float()
        if self.residual:
            q_next = latest[:, :len(JOINT_NAMES)][:, self.to_native]
            action = action + self.residual * (q_next - self.q_default) / self.alpha
        return action


class JointOnnxActor(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, obs):
        return official_action(self.policy(obs), self.policy.to_official)
