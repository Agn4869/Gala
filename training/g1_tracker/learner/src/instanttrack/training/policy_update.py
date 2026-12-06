"""Sampling, BPTT accumulation, one policy optimizer step, then detached critic training."""

from __future__ import annotations
import time
import torch
from torch import nn
from .critic_update import CriticUpdate
from .imagination import Imagination
from .optimizers import ema_update, set_requires_grad
from .replay_sampling import ReplayStarts


class PolicyUpdate:
    def __init__(self, args, system, metrics):
        self.args, self.system, self.metrics = args, system, metrics
        self.starts = ReplayStarts(args, system)
        self.value = CriticUpdate(args, system)
        critic_input = self.value.inputs if args.compile_more else self.value.features
        self.imagination = Imagination(args, system, critic_input)

    def step_actor(self) -> torch.Tensor:
        """Clip once after all backward passes so the cap applies to the effective batch."""
        args, system = self.args, self.system
        pi, pi_avg, opt_pi = system.pi, system.pi_avg, system.opt_pi
        gn = nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
        if args.pi_clip_value > 0:
            nn.utils.clip_grad_value_(pi.parameters(), args.pi_clip_value)
        if args.no_sync:
            # 保留原路径：非有限梯度置零，Adam 动量及步数仍可变化。
            finite = torch.isfinite(gn)
            for p in pi.parameters():
                if p.grad is not None:
                    p.grad.copy_(torch.where(finite, p.grad, 0.0))
            opt_pi.step()
        elif torch.isfinite(gn):
            opt_pi.step()
        if pi_avg is not None:
            if args.cuda_graph and (torch.cuda.is_current_stream_capturing() or int(pi_avg.n_averaged) > 0):
                ema_update(pi_avg, pi, args.pi_ema)
            else:
                pi_avg.update_parameters(pi)

        set_requires_grad(system.wm, True)
        set_requires_grad(system.critic, True)
        return gn.detach()

    def update(self) -> tuple[torch.Tensor, ...]:
        args, system = self.args, self.system
        total = args.pi_batch
        chunk = args.pi_microbatch if 0 < args.pi_microbatch < total else total
        split = chunk < total
        if split and (args.anchored or args.demo_replay or system.pipe.stateful or args.cuda_graph):
            raise ValueError(
                "Chunked BPTT requires stateless, unanchored eager execution without demonstration replay."
            )
        profile = self.metrics.profile and not args.cuda_graph
        if profile:
            torch.cuda.synchronize()
            start_time = time.time()
        self.metrics.mark(0)
        starts, measured, *windows = self.starts.sample(total)
        history = measured["o"] if system.pipe.stateful else self.starts.history(measured)
        sensor_state = system.pipe.unpack(starts["obs_state"]) if system.pipe.stateful else None

        set_requires_grad(system.wm, False)
        set_requires_grad(system.critic, False)
        system.opt_pi.zero_grad(set_to_none=True)
        features, rewards, dones = [], [], []
        if split:
            loss_sum, reward_sum, survival_sum = (torch.zeros((), device=args.device) for _ in range(3))
        for begin in range(0, total, chunk):
            end = min(begin + chunk, total)
            if split:
                batch = {key: tensor[begin:end] for key, tensor in starts.items()}
                window = (
                    tuple(x[begin:end] for x in history) if isinstance(history, tuple) else history[begin:end]
                )
            else:
                batch, window = starts, history
            path = self.imagination.rollout(batch, window, windows[0] if windows else None, sensor_state)
            # 尾块可比其他分块短。按样本比例缩放后反传，所有分块共同执行一次裁剪和 Adam 更新。
            loss = path.loss * ((end - begin) / total) if split else path.loss
            if profile and not split:
                torch.cuda.synchronize()
                forward_time = time.time()
            loss.backward()
            if split:
                loss_sum = loss_sum + loss.detach()
                reward_sum = reward_sum + (path.reward_sum / args.horizon / 0.1).sum()
                survival_sum = survival_sum + path.survival.detach().sum()
                if not args.no_critic:
                    features.append(self.value.observations(path))
                    rewards.append(path.rewards)
                    dones.append(path.dones)
                del path, loss
            elif profile:
                torch.cuda.synchronize()
                backward_time = time.time()

        gradient_norm = self.step_actor()
        self.metrics.mark(1)
        value_loss = torch.zeros((), device=args.device)
        if not args.no_critic:
            if split:
                inputs, r, d = (torch.cat(xs, dim=1) for xs in (features, rewards, dones))
            else:
                inputs, r, d = self.value.observations(path), path.rewards, path.dones
            value_loss = self.value.update(inputs, r, d)
        self.metrics.mark(2)
        if profile:
            torch.cuda.synchronize()
            if split:
                print(f"[prof] chunked imagine+backward {1e3*(time.time()-start_time):.0f} ms", flush=True)
            else:
                print(
                    f"[prof] imagine fwd {1e3*(forward_time-start_time):.0f} ms | bwd {1e3*(backward_time-forward_time):.0f} ms | critic {1e3*(time.time()-backward_time):.0f} ms",
                    flush=True,
                )
        if split:
            return (
                loss_sum.detach(),
                value_loss,
                reward_sum / total,
                gradient_norm,
                (survival_sum / total).detach(),
            )
        return (
            path.loss.detach(),
            value_loss,
            (path.reward_sum / args.horizon / 0.1).mean(),
            gradient_norm,
            path.survival.mean().detach(),
        )
