"""Detached critic features, lambda returns and value regression."""

from __future__ import annotations
import torch
from torch import nn
from .execution import compiler
from .imagination import Trajectory


class CriticUpdate:
    def __init__(self, args, system):
        self.args, self.critic, self.optimizer = args, system.critic, system.opt_v
        self.mdp, self.kin = system.mdp, system.kin
        compile_kernel = compiler(args)
        self.inputs = compile_kernel(self.features)
        self.targets = compile_kernel(self.gae_targets) if args.fused_adam else self.gae_targets
        self.loss = compile_kernel(self.mse) if args.fused_adam else self.mse

    def features(self, S, f, xi_n, g, body_p=None):
        return torch.cat((self.mdp.critic_features(S, f, xi_n, body_p=body_p), g), -1)

    def gae_targets(self, V, rews, dones):
        """GAE(lambda) returns over the imagined transitions; V is (H+1, B), bootstrapped from V[-1]."""
        R = V[-1]
        targets = []
        for t in range(self.args.horizon - 1, -1, -1):
            R = rews[t] + self.args.gamma * (1 - dones[t]) * (
                (1 - self.args.lam) * V[t + 1] + self.args.lam * R
            )
            targets.append(R)
        return torch.stack(targets[::-1])

    def mse(self, X, Y):
        return ((self.critic(X) - Y) ** 2).mean()

    @torch.no_grad()
    def observations(self, path: Trajectory) -> torch.Tensor:
        """Include S0 and bootstrap state SH, producing [H+1,B,C]."""
        HZ, B = path.rewards.shape
        S_c = tuple(
            torch.cat((initial.unsqueeze(0), torch.stack(values).detach()), 0).flatten(0, 1)
            for initial, values in zip(path.initial, zip(*path.states))
        )
        f_c = torch.cat((path.first_frame.unsqueeze(0), torch.stack(path.frames)), 0).flatten()
        g_c = torch.cat((path.first_goal.unsqueeze(0), torch.stack(path.goals)), 0).flatten(0, 1)
        xi_c = path.xi_normalized.unsqueeze(0).expand(HZ + 1, -1, -1).flatten(0, 1)
        if self.args.fk_reuse:
            bp0 = self.kin.forward(*path.initial)[0]
            body_p_c = torch.cat((bp0.unsqueeze(0), path.body_positions.detach()), 0).flatten(0, 1)
        else:
            body_p_c = None
        return self.inputs(S_c, f_c, xi_c, g_c, body_p_c).view(HZ + 1, B, -1)

    def update(self, X: torch.Tensor, rews: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
        """Fit V using [H+1,B,C] features and [H,B] rewards and termination probabilities."""
        self.critic.norm.update(X)
        with torch.no_grad():
            targets = self.targets(self.critic(X), rews, dones)  # (H, B)
        Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
        n = Xf.shape[0]
        mb = n // self.args.critic_minibatches
        for _ in range(self.args.critic_epochs):
            perm = torch.randperm(n, device=self.args.device)
            for i in range(self.args.critic_minibatches):
                idx = perm[i * mb : (i + 1) * mb]
                v_loss = self.loss(Xf[idx], Yf[idx])
                self.optimizer.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.optimizer.step()

        return v_loss.detach()
