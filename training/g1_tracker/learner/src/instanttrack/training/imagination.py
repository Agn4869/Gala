"""Differentiable policy rollout and finite-horizon return, shared by full batch and microbatch."""

from __future__ import annotations
from dataclasses import dataclass
import torch
from instanttrack.motion import CONTROL_DT
from instanttrack.rotations import mm3
from .history import append_observation, stamped
from .execution import compiler

State = tuple[torch.Tensor, ...]


@dataclass
class Trajectory:
    loss: torch.Tensor
    reward_sum: torch.Tensor
    survival: torch.Tensor
    initial: State
    states: list[State]
    first_frame: torch.Tensor
    frames: list[torch.Tensor]
    first_goal: torch.Tensor
    goals: list[torch.Tensor]
    xi_normalized: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    body_positions: torch.Tensor | None


def _anchor(P, Q, R1, m):
    """Real next state R1 corrected by the model's predicted effect of the action change, P - Q; where
    the logged trajectory is cut (m = 0) the pure model prediction P is used."""
    mb = m.bool()
    out = []
    for i, (p, q, r) in enumerate(zip(P, Q, R1)):
        if i == 1:  # rotation: left-multiply the predicted world-frame rotation difference
            v = mm3(mm3(p, q.transpose(-1, -2)), r)
        else:
            v = r + p - q
        out.append(torch.where(mb.view(-1, *([1] * (p.dim() - 1))), v, p))
    return tuple(out)


class Imagination:
    def __init__(self, args, system, critic_inputs):
        self.args = args
        self.actor, self.world_model, self.critic = system.pi, system.wm, system.critic
        self.mdp, self.motion, self.pipe, self.robot = system.mdp, system.motion, system.pipe, system.robot
        self.unpack_state, self.normalize_xi = system.unpack_state, system.layout.normalize
        self.bootstrap_input = critic_inputs
        self.disagreement = None
        compile_kernel = compiler(args)
        self.step = compile_kernel(self.policy_step)
        self.sensed = compile_kernel(self.sensed_step)
        self.anchored = compile_kernel(self.anchored_step)
        self.reward = compile_kernel(self.score)

    def policy_step(
        self,
        S: State,
        o_hist,
        a_prev: torch.Tensor,
        f: torch.Tensor,
        xi: torch.Tensor,
        xi_n: torch.Tensor,
        g: torch.Tensor,
        z=None,
    ) -> tuple:
        """S is a tuple of [B,...] physical fields; actions use the 29 native joints."""
        a = self.actor(o_hist, g, z)
        if self.args.imag_action_noise > 0:
            a = a + self.args.imag_action_noise * torch.randn_like(
                a
            )  # reparameterized: the gradient reaches the mean action
        S1, _, heads = self.world_model.step_full(S, a, a_prev, xi_n)
        f1 = f + 1
        if self.args.holomotion_temporal or self.args.holomotion_joint:
            f1 = torch.minimum(f1, self.motion.clip_end[self.motion.clip_id[f]])
        if self.args.holomotion_joint:
            current = self.mdp.current_features(S1, a, f1)
            o_hist = (append_observation(o_hist[0], current), self.mdp.future_features(S1[1], f1))
        else:
            o1 = self.mdp.add_noise(self.mdp.obs(S1, a, xi, f1))
            if self.args.holomotion_temporal:
                o1 = stamped(o1, o_hist[:, -1, -1] + 1, True)
            o_hist = append_observation(o_hist, o1)
        u = self.world_model.disagreement(heads) if heads is not None else torch.zeros_like(S1[0][..., 0])
        return S1, a, o_hist, f1, self.motion.goal(f1, self.args.goal_frames), u

    def anchored_step(self, S, o_hist, a_prev, f, xi, xi_n, g, Sr, ar, apr, Sr1, m):
        a = self.actor(o_hist, g)
        if self.args.imag_action_noise > 0:
            a = a + self.args.imag_action_noise * torch.randn_like(a)
        P = self.world_model.step(S, a, a_prev, xi_n)
        with torch.no_grad():
            Q = self.world_model.step(Sr, ar, apr, xi_n)
        S1 = _anchor(P, Q, Sr1, m)
        f1 = f + 1
        o1 = self.mdp.add_noise(self.mdp.obs(S1, a, xi, f1))
        o_hist = append_observation(o_hist, o1)
        return S1, a, o_hist, f1, self.motion.goal(f1, self.args.goal_frames)

    def sensed_step(self, S, o_hist, a_prev, f, xi, xi_n, g, st):
        """Imagination step with the robot's stateful signal chain (filters, delay) at the control rate."""
        a = self.actor(o_hist, g)
        S1 = self.world_model.step(S, a, a_prev, xi_n)
        f1 = f + 1
        gyro, accel = (
            self.pipe.imu_from_states(S, S1, CONTROL_DT)
            if self.robot.sensing.imu is not None
            else (None, None)
        )
        st = self.pipe.filter_update(st, S1[5], gyro, accel, xi, CONTROL_DT, noise=True, ctrl_rate=True)
        o1, st = self.pipe.observe(st, self.pipe.raw_obs(st, S1, a, xi, f1), noise=True, delay=True)
        o_hist = append_observation(o_hist, o1)
        return S1, a, o_hist, f1, self.motion.goal(f1, self.args.goal_frames), st

    def score(self, S, f, a, a_prev):
        fk = self.mdp.kin.forward(*S)
        r = self.mdp.reward(
            S,
            f,
            a,
            a_prev,
            w_contact=self.args.contact_reward,
            w_root=self.args.root_reward,
            root_std=self.args.root_reward_std,
            fk=fk,
        )
        return r, self.mdp.soft_termination(S, f), fk[0]

    def rollout(self, start: dict, o_hist, window=None, st=None) -> Trajectory:
        """Unroll H world-model transitions from B replay states. Rewards are [H,B]."""
        # 冻结模型参数仍允许 dS(t+1)/da(t)。窗口和递推状态都参与 BPTT。
        S = self.unpack_state(start["s"])
        xi, f, a_prev = start["xi"], start["f"], start["a_prev"]
        xi_n = self.normalize_xi(xi)
        B, horizon = f.shape[0], self.args.horizon
        if self.args.anchored:
            win = window
            Wr, Wr1 = self.unpack_state(win["s"]), self.unpack_state(win["s1"])
        g0 = self.motion.goal(f, self.args.goal_frames)
        g = g0
        S0 = S
        states, actions, previous_actions, frames, goals, restarts, uncertainties = [], [], [], [], [], [], []
        Z = None
        if self.args.batch_goal_enc:
            # the goal sequence of an imagined rollout depends only on the reference (frames f, f+1, ...), so the
            # motion encoder runs once on all H goals: one large GEMM chain instead of H small ones (same gradient)
            fH = f.unsqueeze(0) + torch.arange(horizon, device=self.args.device).unsqueeze(-1)  # (H, B)
            Z = self.actor.encode(self.motion.goal(fH.flatten(), self.args.goal_frames)).view(horizon, B, -1)
        for t in range(horizon):
            previous_actions.append(a_prev)
            if self.pipe.stateful:
                S, a_prev, o_hist, f, g, st = self.sensed(S, o_hist, a_prev, f, xi, xi_n, g, st)
            elif self.args.anchored:
                sel = lambda X: tuple(x[:, t] for x in X)  # noqa: E731
                S, a_prev, o_hist, f, g = self.anchored(S, o_hist, a_prev, f, xi, xi_n, g, sel(Wr), win["a"][:, t], win["a_prev"][:, t],
                                                              sel(Wr1), win["mask"][:, t])  # fmt: skip
            else:
                S, a_prev, o_hist, f, g, u = self.step(
                    S, o_hist, a_prev, f, xi, xi_n, g, Z[t] if Z is not None else None
                )
                uncertainties.append(u)
            states.append(S), actions.append(a_prev), frames.append(f), goals.append(g)
            if self.args.demo_replay:
                # DiffMimic-style demonstration replay: a failed imagined state is scored (above) and then
                # replaced by the reference state, so the rest of the horizon still yields gradients
                with torch.no_grad():
                    rep = self.mdp.soft_termination(S, f) > 0.5
                    if self.args.demo_replay_thr > 0:
                        e_pos = self.mdp.reward(S, f, a_prev, previous_actions[-1], terms=True)[1][
                            "e_body_pos"
                        ]
                        rep = rep | (e_pos > self.args.demo_replay_thr)
                    ref = self.motion.ref_state(f)
                    o_ref = self.mdp.add_noise(self.mdp.obs(ref, a_prev, xi, f))
                S = tuple(
                    torch.where(rep.view(-1, *([1] * (x.dim() - 1))), r_.detach(), x) for x, r_ in zip(S, ref)
                )
                o_hist = torch.cat(
                    (o_hist[:, :-1], torch.where(rep[:, None], o_ref, o_hist[:, -1]).unsqueeze(1)), 1
                )
                restarts.append(rep)
        flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731  (H*B, ...)
        S_all = tuple(flat(values) for values in zip(*states))
        f_all = flat(frames)
        rewards, done, bp_flat = self.reward(S_all, f_all, flat(actions), flat(previous_actions))
        body_positions = bp_flat.view(horizon, B, *bp_flat.shape[1:]) if self.args.fk_reuse else None
        rewards, done = rewards.view(horizon, B), done.view(horizon, B)
        if uncertainties and self.world_model.ens_heads > 1:
            U = torch.stack(uncertainties)
            self.disagreement = U.detach().mean()
            if self.args.wm_ens_pen > 0:
                rewards = rewards - self.args.wm_ens_pen * U * CONTROL_DT
        survival_before, alive = self.survival_weights(done, restarts)
        discount = self.args.gamma ** torch.arange(
            horizon, device=self.args.device, dtype=torch.float32
        ).unsqueeze(-1)
        returns = (discount * survival_before * rewards).sum(0)
        c = alive[-1]
        r_sum = (survival_before * rewards).detach().sum(0)

        if not self.args.no_critic:
            body_p_last = body_positions[-1] if self.args.fk_reuse else None
            returns = returns + (self.args.gamma**horizon) * c * self.critic(
                self.bootstrap_input(S, f, xi_n, g, body_p_last)
            )
        loss = -returns.mean()

        return Trajectory(
            loss,
            r_sum,
            c,
            S0,
            states,
            start["f"],
            frames,
            g0,
            goals,
            xi_n,
            rewards.detach(),
            done.detach(),
            body_positions,
        )

    def survival_weights(self, done: torch.Tensor, restarts: list) -> tuple[torch.Tensor, torch.Tensor]:
        """[H,B] survival probability immediately before and after each prediction."""
        horizon, B = done.shape
        if self.args.demo_replay:
            # survival weight restarts at 1 after a replay (the replayed state is a fresh episode start)
            c, cs = torch.ones(B, device=self.args.device), []
            for t in range(horizon):
                cs.append(c)
                c = torch.where(restarts[t], 1.0, c * (1 - done[t]))
            survival_before = torch.stack(cs)
            alive = torch.cat((survival_before[1:], c.unsqueeze(0)), 0)
        else:
            if (
                self.args.cuda_graph
            ):  # cumprod's backward reads a scalar on the host (zero check): use a product loop
                acc, cs = torch.ones_like(done[0]), []
                for t in range(horizon):
                    acc = acc * (1 - done[t])
                    cs.append(acc)
                alive = torch.stack(cs)
            else:
                alive = torch.cumprod(1 - done, 0)  # c_{t+1}
            survival_before = torch.cat((torch.ones(1, B, device=self.args.device), alive[:-1]), 0)
        return survival_before, alive
