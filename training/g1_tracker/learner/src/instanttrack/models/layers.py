from __future__ import annotations

import torch
from torch import nn

def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class SimBaBlock(nn.Module):
    """Pre-LayerNorm inverted-bottleneck residual block (SimBa, Lee et al., ICLR 2025)."""

    def __init__(self, h: int, expand: int = 4):
        super().__init__()
        self.ln = nn.LayerNorm(h)
        self.fc1, self.fc2 = nn.Linear(h, expand * h), nn.Linear(expand * h, h)
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity="relu")
        nn.init.xavier_normal_(self.fc2.weight)

    def forward(self, x):
        return x + self.fc2(torch.relu(self.fc1(self.ln(x))))


def simba(inp: int, h: int, blocks: int, out: int) -> nn.Sequential:
    """SimBa stack: linear embedding, residual blocks, post-LayerNorm, linear head."""
    return nn.Sequential(nn.Linear(inp, h), *[SimBaBlock(h) for _ in range(blocks)], nn.LayerNorm(h), nn.Linear(h, out))


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated from data without gradients, frozen after ``max_count``."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps

    # InstantTrack: when true, the freeze test runs on the GPU (torch.where) instead of a host-side `if`
    no_sync: bool = False

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.reshape(-1, x.shape[-1]).float()
        if not RunningNorm.no_sync and self.count >= self.max_count:
            return
        n = x.shape[0]
        m, v = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        mean = self.mean + delta * n / tot
        var = (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot
        if RunningNorm.no_sync:
            live = self.count < self.max_count
            self.mean.copy_(torch.where(live, mean, self.mean))
            self.var.copy_(torch.where(live, var, self.var))
            self.count.copy_(torch.where(live, tot, self.count))
        else:
            self.mean.copy_(mean)
            self.var = var
            self.count = tot

    def forward(self, x):
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self):
        return torch.sqrt(self.var + self.eps**2)



def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    # AMP_DTYPE 是旧训练/评估入口可写的公开开关，两个入口必须读取同一处。
    from .. import networks

    if networks.AMP_DTYPE is None:
        return net(x)
    with torch.autocast("cuda", dtype=networks.AMP_DTYPE):
        return net(x).float()
