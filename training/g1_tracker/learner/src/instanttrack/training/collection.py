"""Measured transitions enter replay before any differentiable imagination."""

import time
import torch
from .history import append_observation, stamped


class Collector:
    def __init__(self, args, system, dynamics, metrics):
        self.args, self.system, self.dynamics, self.metrics = args, system, dynamics, metrics
        self.history = torch.zeros(
            args.num_envs, args.hist, system.mdp.obs_dim + int(args.holomotion_temporal), device=args.device
        )
        self.sim_steps = system.sim_steps

    @torch.no_grad()
    def collect(self, n_steps: int, stats: dict) -> None:
        """Append n_steps x num_envs real transitions. Reset lanes repeat their first frame."""
        args, system = self.args, self.system
        env, pi, wm = system.env, system.pi, system.wm
        physics_seconds = 0.0
        collect_start = time.perf_counter()
        for _ in range(n_steps):
            o = env.observe()
            fresh = env.ep_step == 0
            # Replace history for freshly reset environments. The temporal actor
            # uses the episode step to mask repeated padding frames at the start.
            token = stamped(o, env.ep_step, args.holomotion_temporal)
            self.history = append_observation(self.history, token, fresh)
            g = system.motion.goal(env.f, args.goal_frames)
            if args.policy_profile == "holomotion-v1.4.0":
                pi.update_observation_stats(o)
            else:
                pi.obs_norm.update(o)
                pi.goal_norm.update(g)
            a = pi(self.history, g)
            a = torch.clamp(a + args.action_noise * torch.randn_like(a), -20, 20)
            if self.metrics.diagnostics:
                torch.cuda.synchronize(args.device)
                physics_start = time.perf_counter()
            out = env.step(a)
            if self.metrics.diagnostics:
                torch.cuda.synchronize(args.device)
                physics_seconds += time.perf_counter() - physics_start
            system.replay.add(out)
            S0, S1 = system.unpack_state(out["s"]), system.unpack_state(out["s1"])
            wm_in, wm_out = self.dynamics.normalization_data(S0, S1, out["a"], out["a_prev"], out["xi"])
            wm.in_norm.update(wm_in)
            wm.out_norm.update(wm_out)
            self.sim_steps += args.num_envs
            stats["r"].append(out["r"].mean() / 0.1)
            if "ep_len" in out:
                stats["ep_len"].append(out["ep_len"].mean())
                stats["ep_ret"].append(out["ep_ret_norm"].mean())
                stats["term"].append(out["term"].float().sum())
                stats["done"].append(out["done"].float().sum())
            if self.metrics.diagnostics:
                torch.cuda.synchronize(args.device)
        self.metrics.times["physics_step"] = self.metrics.times.get("physics_step", 0.0) + physics_seconds
        self.metrics.times["collect_data"] = self.metrics.times.get("collect_data", 0.0) + max(
            0.0, time.perf_counter() - collect_start - physics_seconds
        )
        self.metrics.times["collect_total"] = (
            self.metrics.times.get("collect_total", 0.0) + time.perf_counter() - collect_start
        )
