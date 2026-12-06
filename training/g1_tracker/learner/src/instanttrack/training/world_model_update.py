"""Fit the dynamics to windows of measured transitions. S_hat fields have shape [B,k,...]."""

import torch
from torch import nn
from .execution import compiler


class WorldModelUpdate:
    def __init__(self, args, system):
        self.args, self.model, self.optimizer = args, system.wm, system.opt_wm
        self.kin, self.replay = system.kin, system.replay
        self.unpack_state, self.normalize_xi = system.unpack_state, system.layout.normalize
        self.foot_ids, self.foot_contact_z = system.mdp.feet, 0.045
        J, dev = system.robot.num_joints, args.device
        # per-component floors on the error normalization (pos, rot, lin vel, ang vel, q, qd increments)
        self.error_floor = torch.cat((torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2),
                               torch.full((J,), 3e-3), torch.full((J,), 5e-2))).to(dev)  # fmt: skip
        if args.box_task:
            self.error_floor = torch.cat((self.error_floor, self.error_floor[:12]))

        compile_kernel = compiler(args)
        self.rollout = compile_kernel(self.predict_window)
        self.error = compile_kernel(self.window_loss)
        self.ensemble_loss = compile_kernel(self.bootstrap_loss)
        self.normalization_data = compile_kernel(self.norm_data) if args.compile_more else self.norm_data

    def predict_window(self, s, a, a_prev, xi):
        S = self.unpack_state(s[:, 0])
        preds, logits, heads0 = [], [], None
        for j in range(self.args.wm_window):
            S, c, hd = self.model.step_full(S, a[:, j], a_prev[:, j], self.normalize_xi(xi[:, j]))
            preds.append(S)
            logits.append(c)
            if j == 0:
                heads0 = hd
        S_hat = tuple(torch.stack(values, 1) for values in zip(*preds))
        return S_hat, torch.stack(logits, 1) if self.model.contact_modes else None, heads0

    def bootstrap_loss(self, heads0, s, s1, mask):
        """One-step loss of each head from the logged state, on a random half of the batch per head
        (bootstrap), in normalized increment units; the multi-step loss trains the heads' mean."""
        S0, S1 = self.unpack_state(s[:, 0]), self.unpack_state(s1[:, 0])
        y = (self.model.targets(S0, S1) - self.model.out_norm.mean) / self.model.out_norm.std()
        e = ((heads0 - y.unsqueeze(1)) ** 2).mean(-1)  # (B, K)
        boot = (torch.rand_like(e) < 0.5).float()
        w = boot * mask[:, :1]
        return (e * w).sum() / w.sum().clamp(min=1)

    def foot_error(self, S_hat, S1):
        """Contact-masked foot position (1 cm units) and velocity (0.1 m/s units) errors, summed over feet: (B, k)."""
        B, k = S1[0].shape[:2]
        fl = lambda S: tuple(x.flatten(0, 1) for x in S)  # noqa: E731
        bp_h, _, bv_h, _ = self.kin.forward(*fl(S_hat))
        bp, _, bv, _ = self.kin.forward(*fl(S1))
        on_ground = (bp[:, self.foot_ids, 2] < self.foot_contact_z).float()
        e = ((bp_h[:, self.foot_ids] - bp[:, self.foot_ids]) / 0.01).pow(2).sum(-1) + (
            (bv_h[:, self.foot_ids] - bv[:, self.foot_ids]) / 0.1
        ).pow(2).sum(-1)
        return (e * on_ground).sum(-1).view(B, k)

    def contact_loss(self, logits, S1):
        """BCE of the predicted next-step foot contact against the logged next state: (B, k)."""
        B, k = S1[0].shape[:2]
        bp = self.kin.forward(*(x.flatten(0, 1) for x in S1))[0]
        on_ground = (bp[:, self.foot_ids, 2] < self.foot_contact_z).float().view(B, k, 2)
        return nn.functional.binary_cross_entropy_with_logits(logits, on_ground, reduction="none").sum(-1)

    def window_loss(self, S_hat, logits, s1, mask):
        std = torch.maximum(self.model.out_norm.std(), self.error_floor)
        S1 = self.unpack_state(s1)
        e = (self.model.state_error(S_hat, S1) / std) ** 2  # (B, k, D)
        e = e.mean(-1)
        loss = e
        if self.args.wm_foot_weight > 0:
            loss = e + self.args.wm_foot_weight * self.foot_error(S_hat, S1)
        if logits is not None:
            loss = loss + self.args.wm_contact * self.contact_loss(logits, S1)
        return (loss * mask).sum() / s1.shape[0], e[:, -1]

    def norm_data(self, S0, S1, a, a_prev, xi):
        return self.model.inputs(S0, a, a_prev, self.normalize_xi(xi)), self.model.targets(S0, S1)

    def update(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return normalized window loss and masked last-step state error (scalars)."""
        w = self.replay.sample_windows(self.args.wm_batch, self.args.wm_window)
        S_hat, logits, heads0 = self.rollout(w["s"], w["a"], w["a_prev"], w["xi"])
        loss, e_last = self.error(S_hat, logits, w["s1"], w["mask"])
        if heads0 is not None:
            loss = loss + self.ensemble_loss(heads0, w["s"], w["s1"], w["mask"])
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        m = w["mask"][:, -1]
        return loss.detach() / self.args.wm_window, (e_last.detach() * m).sum() / m.sum().clamp(min=1)
