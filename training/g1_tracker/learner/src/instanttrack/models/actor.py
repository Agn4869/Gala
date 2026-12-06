from __future__ import annotations

import torch
from torch import nn
from .layers import RunningNorm, mlp, run_mlp, simba

class Policy(nn.Module):
    """a = dec(enc(g), o_{t-9:t}); deterministic, latent z in R^32 bounded by tanh.

    ``ref_residual`` > 0 (InstantTrack): the decoder outputs a correction on top of the next reference
    joint pose read from the goal, a = dec(...) + beta * (q_ref(f+1) - q_default) / alpha, so the
    untrained policy already commands the reference. ``q_default`` and ``alpha`` are buffers (set by
    ``set_reference_action``, then saved in the state dict)."""

    def __init__(self, obs_dim: int, goal_dim: int, act_dim: int, hist: int = 10, z_dim: int = 32,
                 enc_hidden=(2048, 1024, 512, 256), dec_hidden=(2048, 1024, 512, 256), ref_residual: float = 0.0,
                 experts: int = 1, simba_arch: str = ""):  # fmt: skip
        """``experts`` E > 1 (InstantTrack): E decoders mixed by a softmax gate on the motion latent z, so
        dissimilar motions (walking, dancing, getting up) need not share one decoder.

        ``simba_arch`` "<width>x<blocks>" (InstantTrack): encoder and decoder are SimBa residual stacks instead of
        plain MLPs (the observation / goal running normalizers stay as in SimBa)."""
        super().__init__()
        self.hist = hist
        self.ref_residual = ref_residual
        self.experts = experts
        if ref_residual > 0:
            self.register_buffer("q_default", torch.zeros(act_dim))
            self.register_buffer("alpha", torch.ones(act_dim))
        if simba_arch:
            sw, sb = (int(x) for x in simba_arch.split("x"))
            self.enc = simba(goal_dim, sw, sb, z_dim)
            self.dec = simba(z_dim + obs_dim * hist, sw, sb, act_dim)
        else:
            self.enc = mlp(goal_dim, list(enc_hidden), z_dim)
            self.dec = mlp(z_dim + obs_dim * hist, list(dec_hidden), act_dim)
        if experts > 1:
            assert not simba_arch
            self.decs = nn.ModuleList([self.dec] + [mlp(z_dim + obs_dim * hist, list(dec_hidden), act_dim) for _ in range(experts - 1)])
            self.gate = nn.Linear(z_dim, experts)
            nn.init.zeros_(self.gate.weight), nn.init.zeros_(self.gate.bias)
        with torch.no_grad():
            for d in self.decs if experts > 1 else [self.dec]:
                d[-1].weight.mul_(0.01)
                d[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.goal_norm = RunningNorm(goal_dim)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        """obs_hist: (B, hist, obs_dim) noisy observations, newest last. ``z`` (optional) is ``encode(goal)``
        computed beforehand, e.g. for a whole imagined horizon at once."""
        if z is None:
            z = self.encode(goal)
        o = self.obs_norm(obs_hist).flatten(-2)
        x = torch.cat((z, o), -1)
        if self.experts > 1:
            gw = torch.softmax(self.gate(z), -1)
            a = sum(gw[..., e : e + 1] * run_mlp(d, x) for e, d in enumerate(self.decs))
        else:
            a = run_mlp(self.dec, x)
        if self.ref_residual > 0:  # goal frame 1 = [dp 3, rot 6, v 3, w 3, q J, qd J]
            q_next = goal[..., 15 : 15 + a.shape[-1]]
            a = a + self.ref_residual * (q_next - self.q_default) / self.alpha
        return a

    def encode(self, goal: torch.Tensor) -> torch.Tensor:
        """Motion latent z from goal features (reference only, independent of the robot state)."""
        return torch.tanh(run_mlp(self.enc, self.goal_norm(goal)))

    def set_reference_action(self, q_default: torch.Tensor, alpha: torch.Tensor):
        self.q_default.copy_(q_default), self.alpha.copy_(alpha)
