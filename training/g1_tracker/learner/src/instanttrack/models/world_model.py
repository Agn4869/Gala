from __future__ import annotations

import torch
from torch import nn
from ..mdp import inv_dim, invariant_features
from ..rotations import mm3, mv3, so3_exp, yaw_mat
from .layers import RunningNorm, mlp, run_mlp

class WorldModel(nn.Module):
    """Deterministic dynamics s_{t+1} = f(s_t, a_t, xi) predicting frame-local state increments.

    With ``use_prev_action`` the model also sees a_{t-1}: delayed actuators still track the previous
    action's target during the first physics steps of a control step.
    """

    def __init__(self, num_j: int, xi_dim: int, use_prev_action: bool = False, hidden=(2048, 2048, 2048),
                 contact_modes: bool = False, ens_heads: int = 1, extra_input: int = 0, extra_output: int = 0):  # fmt: skip
        """``contact_modes`` (InstantTrack): the last layer predicts the two feet's next-step ground contact
        and one increment head per contact mode (flight, left, right, double support); the increment is the
        mixture of the heads weighted by the predicted mode probabilities, so each head stays smooth within
        its mode instead of one MLP smoothing across touch-down and lift-off.

        ``ens_heads`` K > 1 (InstantTrack): a shared trunk with K increment heads; the model predicts their
        mean, and their spread (variance in normalized increment units) measures epistemic uncertainty."""
        super().__init__()
        self.num_j = num_j
        self.use_prev_action = use_prev_action
        self.contact_modes = contact_modes
        self.ens_heads = ens_heads
        assert not (contact_modes and ens_heads > 1)
        self.in_dim = inv_dim(num_j) + num_j * (2 if use_prev_action else 1) + xi_dim + extra_input
        self.out_dim = 3 + 3 + 3 + 3 + num_j + num_j + extra_output
        n_out = 4 * self.out_dim + 2 if contact_modes else ens_heads * self.out_dim
        self.net = mlp(self.in_dim, list(hidden), n_out, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        if ens_heads > 1:  # distinct heads (the mean still starts near zero)
            nn.init.normal_(self.net[-1].weight, std=1e-2)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.out_dim, eps=1e-4)

    def inputs(self, S, a, a_prev, xi_n):
        if self.use_prev_action:
            return torch.cat((invariant_features(S), a, a_prev, xi_n), -1)
        return torch.cat((invariant_features(S), a, xi_n), -1)

    @staticmethod
    def targets(S, S1):
        """Frame-local increments from S to S1 (the regression targets)."""
        from ..rotations import so3_log

        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                mv3(H.transpose(-1, -2), p1 - p),
                so3_log(mm3(Rt, R1)),
                mv3(Rt, v1 - v),
                mv3(Rt, w1 - w),
                q1 - q,
                qd1 - qd,
            ),
            -1,
        )

    def step(self, S, a, a_prev, xi_n):
        return self.step_c(S, a, a_prev, xi_n)[0]

    def step_c(self, S, a, a_prev, xi_n):
        """Next state and next-step foot-contact logits (B, 2), or None without ``contact_modes``."""
        S1, logits, _ = self.step_full(S, a, a_prev, xi_n)
        return S1, logits

    def step_full(self, S, a, a_prev, xi_n):
        """Next state, contact logits (or None) and the per-head normalized increments (B, K, D) (or None)."""
        y = run_mlp(self.net, self.in_norm(self.inputs(S, a, a_prev, xi_n)))
        heads = None
        if self.ens_heads > 1:
            heads = y.unflatten(-1, (self.ens_heads, self.out_dim))
            y = heads.mean(-2)
        S1, logits = self.integrate(S, y)
        return S1, logits, heads

    @staticmethod
    def disagreement(heads):
        """Mean over dimensions of the across-head variance, in normalized increment units: (B,)."""
        return heads.var(-2, unbiased=False).mean(-1)

    def integrate(self, S, y):
        logits = None
        if self.contact_modes:
            logits = y[..., -2:]
            cl, cr = torch.sigmoid(logits).unbind(-1)
            mode_w = torch.stack(((1 - cl) * (1 - cr), cl * (1 - cr), (1 - cl) * cr, cl * cr), -1)
            y = (y[..., :-2].unflatten(-1, (4, self.out_dim)) * mode_w.unsqueeze(-1)).sum(-2)
        d = y * self.out_norm.std() + self.out_norm.mean
        return self.apply_delta(S, d), logits

    def apply_delta(self, S, d):
        p, R, v, w, q, qd = S[:6]
        H = yaw_mat(R)
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, self.num_j, self.num_j), -1)
        p1 = p + mv3(H, dp)
        R1 = mm3(R, so3_exp(dth))
        v1 = v + mv3(R, dv)
        w1 = w + mv3(R, dw)
        return p1, R1, v1, w1, q + dq, qd + dqd

    @staticmethod
    def state_error(S_hat, S):
        """Frame-local state error components (same layout as ``targets``)."""
        from ..rotations import so3_log

        p, R, v, w, q, qd = S
        ph, Rh, vh, wh, qh, qdh = S_hat
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                mv3(H.transpose(-1, -2), ph - p),
                so3_log(mm3(Rt, Rh)),
                mv3(Rt, vh - v),
                mv3(Rt, wh - w),
                qh - q,
                qdh - qd,
            ),
            -1,
        )
