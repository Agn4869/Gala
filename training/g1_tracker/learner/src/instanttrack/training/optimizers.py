"""Adam/Muon state, capturable learning rates, and the original optimizer groups."""

import math
import warnings
import torch
from torch import nn


class Combined:
    """Muon (Jordan et al. 2024; Liu et al. 2025) for the hidden weight matrices of an MLP stack and Adam for
    everything else (input / output layers, biases, norms), behind one optimizer-like interface."""

    def __init__(self, opts):
        self.opts = opts
        self.param_groups = [g for o in opts for g in o.param_groups]

    def zero_grad(self, set_to_none=True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for o in self.opts:
            o.step()

    def state_dict(self):
        return {str(i): o.state_dict() for i, o in enumerate(self.opts)}

    def load_state_dict(self, sd):
        for i, o in enumerate(self.opts):
            o.load_state_dict(sd[str(i)])


def make_opt(args, LR, fused, model: nn.Module, betas=(0.9, 0.999), name: str = ""):
    lr = LR.clone() if torch.is_tensor(LR) else LR
    if not args.muon or name not in args.muon_on.split(","):
        return torch.optim.Adam(model.parameters(), lr=lr, betas=betas, **fused)
    hidden = []
    for m in model.modules():  # Linear layers of each MLP except its first and last
        if isinstance(m, nn.Sequential):
            lins = [x for x in m if isinstance(x, nn.Linear)]
            hidden += [x.weight for x in lins[1:-1]]
    if not hidden:
        warnings.warn(
            f"{name}: no eligible hidden matrices for Muon; using Adam.", RuntimeWarning, stacklevel=2
        )
        return torch.optim.Adam(model.parameters(), lr=lr, betas=betas, **fused)
    ids = {id(p) for p in hidden}
    rest = [p for p in model.parameters() if id(p) not in ids]
    muon = torch.optim.Muon(hidden, lr=args.lr, weight_decay=0.0, adjust_lr_fn="match_rms_adamw")
    return Combined([muon, torch.optim.Adam(rest, lr=lr, betas=betas, **fused)])


def build_optimizers(args, wm, pi, critic):
    dev = args.device
    fused = {"fused": True} if args.fused_adam else {}
    if args.cuda_graph:
        assert (
            args.no_sync and args.fused_adam and not (args.demo_replay or args.anchored or args.cudagraphs)
        ), "--cuda_graph needs --no_sync --fused_adam"
        # the step counter lives on the GPU and lr is a tensor, so the captured optimizer steps follow the schedule
        fused = {"fused": True, "capturable": True, "lr": torch.tensor(args.lr, device=dev)}
    LR = fused.pop("lr", args.lr)
    opt_wm = make_opt(args, LR, fused, wm, name="wm")
    opt_pi = make_opt(args, LR, fused, pi, betas=(args.pi_beta1, 0.95), name="pi")
    pi_avg = torch.optim.swa_utils.AveragedModel(pi, device=dev, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.pi_ema),
                                                 use_buffers=True) if args.pi_ema > 0 else None  # fmt: skip
    opt_v = torch.optim.Adam(critic.parameters(), lr=LR.clone() if torch.is_tensor(LR) else LR, **fused)
    return opt_wm, opt_pi, pi_avg, opt_v


def lr_at(args, it: int) -> float:
    if it >= args.lr_decay_iters:
        return args.lr * 0.03
    return args.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * it / args.lr_decay_iters)))


def set_requires_grad(m: nn.Module, flag: bool):
    for p in m.parameters():
        p.requires_grad_(flag)


# ------------------------------------------------------------------------------------------------
@torch.no_grad()
def ema_update(pi_avg, pi, decay: float):
    """The EMA step of ``AveragedModel.update_parameters`` without its host-side first-call check (capturable)."""
    avg = [
        t for t in list(pi_avg.module.parameters()) + list(pi_avg.module.buffers()) if t.is_floating_point()
    ]
    live = [t for t in list(pi.parameters()) + list(pi.buffers()) if t.is_floating_point()]
    torch._foreach_lerp_(avg, [t.detach() for t in live], 1 - decay)
    pi_avg.n_averaged += 1


def apply_learning_rate(args, it: int, optimizers) -> float:
    lr = lr_at(args, it)
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            if torch.is_tensor(group["lr"]):
                group["lr"].fill_(lr)
            else:
                group["lr"] = lr

    return lr
