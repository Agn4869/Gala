"""SuperMimic 第 A.1 算法。真实采样 → 动力学拟合 → 想象 BPTT → 策略与价值更新。"""

from __future__ import annotations
import json
import os
import time
import torch
from instanttrack import networks
from instanttrack.training.config import parse_args
from instanttrack.training.collection import Collector
from instanttrack.training.checkpoints import save
from instanttrack.training.execution import Graphed
from instanttrack.training.metrics import KernelProfiler, Metrics
from instanttrack.training.optimizers import apply_learning_rate
from instanttrack.training.policy_update import PolicyUpdate
from instanttrack.training.setup import build_system, simulation_backend
from instanttrack.training.world_model_update import WorldModelUpdate


def train(args) -> None:
    backend = simulation_backend(args.sim_backend)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
    os.makedirs(args.log_dir, exist_ok=True)
    metrics = Metrics(args)
    system = build_system(args, metrics.stage, backend)
    with open(os.path.join(args.log_dir, "args.json"), "w", encoding="utf-8") as stream:
        json.dump(vars(args), stream, indent=2)

    dynamics = WorldModelUpdate(args, system)
    policy = PolicyUpdate(args, system, metrics)
    collector = Collector(args, system, dynamics, metrics)
    world_graph = Graphed(dynamics.update, system.replay) if args.cuda_graph else None
    policy_graph = Graphed(policy.update, system.replay) if args.cuda_graph else None
    profiler = KernelProfiler(args)
    metrics.open_log(system.start_iteration, system.wall_offset)
    try:
        # Replay 不随 checkpoint 保存，恢复训练后也要先积累真实转移。
        collector.collect(args.warmup_steps, metrics.stats)
        metrics.stage("after_initial_collection")
        metrics.start_time = time.time() - system.wall_offset
        metrics.last_log_time = time.time()
        next_checkpoint = system.wall_offset + args.ckpt_minutes * 60
        pending_steps = 0.0
        for it in range(system.start_iteration, args.iterations):
            start = time.perf_counter()
            metrics.iteration = it + 1
            if metrics.diagnostics:
                metrics.times.clear()
            if args.cudagraphs:
                torch.compiler.cudagraph_mark_step_begin()
            if profiler.finished(it):
                break
            lr = apply_learning_rate(args, it, (system.opt_wm, system.opt_pi, system.opt_v))

            # 一、在物理仿真采样，并更新真实观测和动力学目标的运行统计量。
            pending_steps += 1.0 / args.utd
            steps = int(pending_steps)
            pending_steps -= steps
            profile = metrics.profile and it % 20 == 0 and it > args.wm_only_iters + 5
            if profile:
                torch.cuda.synchronize()
                collection_start = time.time()
            collector.collect(steps, metrics.stats)
            metrics.stage("after_collection", it + 1)
            if profile:
                torch.cuda.synchronize()
                collection_end = time.time()

            # 二、在 replay 的真实连续转移上拟合多步世界模型。
            world_start = time.perf_counter()
            world_update = (
                world_graph if world_graph is not None and it >= args.wm_only_iters else dynamics.update
            )
            for _ in range(args.wm_batches):
                world_loss, final_error = world_update()
            if metrics.diagnostics:
                torch.cuda.synchronize(args.device)
                metrics.times["world_model_update"] = time.perf_counter() - world_start
                metrics.stage("after_world_model_update", it + 1)
            metrics.agg["wm"].append(world_loss)
            metrics.agg["wm8"].append(final_error)

            # 三、从 replay 启动 32 步想象，反传并更新 Actor，再用脱离计算图的轨迹训练 Critic。
            if it >= args.wm_only_iters:
                if profile:
                    torch.cuda.synchronize()
                    world_end = time.time()
                awaiting_capture = policy_graph is not None and policy_graph.graph is None
                results = policy_graph() if policy_graph is not None else policy.update()
                metrics.finish_graph(policy_graph, awaiting_capture)
                for key, value in zip(("pi", "v", "ir", "gn", "surv"), results, strict=True):
                    metrics.agg[key].append(value)
                if profile:
                    torch.cuda.synchronize()
                    print(
                        f"[prof] collect {1e3*(collection_end-collection_start):.0f} ms ({steps} steps) | wm {1e3*(world_end-collection_end):.0f} ms | policy+critic {1e3*(time.time()-world_end):.0f} ms",
                        flush=True,
                    )

            # 四、记录原格式日志，按迭代数与墙钟时间写入 checkpoint。
            metrics.log(it, collector.sim_steps, lr, policy.imagination.disagreement)
            metrics.finish_iteration(it, start)
            elapsed = time.time() - metrics.start_time
            out_of_time = args.max_hours is not None and elapsed >= args.max_hours * 3600
            timed = args.ckpt_minutes > 0 and elapsed >= next_checkpoint
            if timed:
                next_checkpoint += args.ckpt_minutes * 60
            if (it + 1) % args.ckpt_every == 0 or it + 1 == args.iterations or timed or out_of_time:
                save(args, system, it, metrics.start_time, collector.sim_steps)
            if out_of_time:
                print(f"time budget of {args.max_hours} h reached at it {it + 1}", flush=True)
                break
    finally:
        metrics.close()


if __name__ == "__main__":
    train(parse_args())
