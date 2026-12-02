"""Gala's task-conditioned planner, reusing the pinned upstream motion prior."""
import torch
from torch import nn
from holoboxing.training.motion_prior import MotionPrior, PriorConfig, unit_vector

OBS_DIM = 75
LATENT_DIM = 32
REFERENCE_DIM = 225
FORMAT = "gala_walk_reach_v1"


class Planner(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        if mean.shape != (OBS_DIM,) or scale.shape != (OBS_DIM,):
            raise ValueError("wrong observation statistics")
        if not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError("invalid observation statistics")
        self.register_buffer("mean", mean.detach().clone())
        self.register_buffer("scale", scale.detach().clone())
        self.net = nn.Sequential(nn.Linear(OBS_DIM,256),nn.ELU(),
                                 nn.Linear(256,128),nn.ELU(),nn.Linear(128,LATENT_DIM))

    def raw(self, obs):
        return self.net((obs-self.mean)/self.scale)

    def forward(self, obs):
        return unit_vector(self.raw(obs))


class UpperPolicy(nn.Module):
    def __init__(self, planner, decoder):
        super().__init__()
        self.planner = planner
        self.decoder = decoder.eval().requires_grad_(False)

    def forward(self, obs):
        return self.decoder(self.planner(obs))


def load_policy(path, device="cpu"):
    # Only load checkpoints produced by this project / trusted sources.
    state = torch.load(path,map_location="cpu",weights_only=True)
    if state["format"] != FORMAT:
        raise ValueError("unsupported Gala checkpoint")
    p = state["planner"]
    planner = Planner(p["mean"],p["scale"])
    planner.load_state_dict(p,strict=True)
    d = state["decoder"]
    prior = MotionPrior(d["reference_mean"],d["reference_scale"],PriorConfig())
    prior.decoder.load_state_dict(d,strict=True)
    return UpperPolicy(planner,prior.decoder).to(device).eval()
