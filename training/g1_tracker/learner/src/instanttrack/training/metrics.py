"""Training CSV/TensorBoard, phase timings, and optional CUDA profiling."""

import csv
import os
import time
import torch


class Metrics:
    def __init__(self, args):
        self.args, self.diagnostics = args, args.memory_diagnostics
        self.times, self.peak = {}, 0
        self.iteration = None
        self.stage_file = self.timing_file = self.tensorboard = None
        self.profile = bool(int(os.environ.get("SM_PROFILE", "0")))
        self.graph_events = None
        if self.diagnostics and args.cuda_graph:
            # Retain event record nodes when replaying the whole policy+critic update.
            self.graph_events = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(3)]

        if self.diagnostics:
            self.stage_file = open(os.path.join(args.log_dir, "memory_stages.csv"), "a", newline="")
            self.timing_file = open(os.path.join(args.log_dir, "phase_timing.csv"), "a", newline="")
            self.stage_writer = csv.writer(self.stage_file)
            self.timing_writer = csv.writer(self.timing_file)
            if self.stage_file.tell() == 0:
                self.stage_writer.writerow(
                    (
                        "stage",
                        "iteration",
                        "elapsed_s",
                        "allocated_bytes",
                        "reserved_bytes",
                        "phase_peak_allocated_bytes",
                        "cuda_global_used_bytes",
                        "cuda_global_free_bytes",
                        "cuda_global_total_bytes",
                    )
                )
            if self.timing_file.tell() == 0:
                self.timing_writer.writerow(
                    (
                        "iteration",
                        "collect_total_s",
                        "physics_step_s",
                        "data_collection_nonphysics_s",
                        "world_model_update_s",
                        "actor_update_s",
                        "critic_update_s",
                        "iteration_total_s",
                    )
                )
            t_cuda = time.perf_counter()
            torch.cuda.init()
            torch.cuda.synchronize(self.args.device)
            self.stage("cuda_initialized", elapsed_s=time.perf_counter() - t_cuda)

    def stage(self, name: str, iteration=None, elapsed_s=None):
        if not self.diagnostics:
            return
        torch.cuda.synchronize(self.args.device)
        allocated = torch.cuda.memory_allocated(self.args.device)
        reserved = torch.cuda.memory_reserved(self.args.device)
        peak_allocated = torch.cuda.max_memory_allocated(self.args.device)
        self.peak = max(self.peak, peak_allocated)
        free_bytes, total_bytes = torch.cuda.mem_get_info(self.args.device)
        self.stage_writer.writerow(
            (
                name,
                iteration if iteration is not None else "",
                f"{elapsed_s:.6f}" if elapsed_s is not None else "",
                allocated,
                reserved,
                peak_allocated,
                total_bytes - free_bytes,
                free_bytes,
                total_bytes,
            )
        )
        self.stage_file.flush()
        torch.cuda.reset_peak_memory_stats(self.args.device)

    def open_log(self, start_it: int, wall_offset: float):
        self.log_file = open(os.path.join(self.args.log_dir, "train_log.csv"), "a")
        self.tensorboard = None
        if self.args.tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self.tensorboard = SummaryWriter(log_dir=os.path.join(self.args.log_dir, "tensorboard"))
        if self.log_file.tell() == 0:
            self.log_file.write(
                "iteration,wall_h,sim_steps,wm_loss,wm_err8,pi_loss,v_loss,imag_rew,pi_gradnorm,imag_survival,sim_rew,ep_len,ep_ret_norm,term_frac,it_per_s,lr\n"
            )

        self.start_time = time.time() - wall_offset
        self.last_log_time, self.last_iteration = time.time(), start_it
        self.stats = {k: [] for k in ("r", "ep_len", "ep_ret", "term", "done")}
        self.agg = {k: [] for k in ("wm", "wm8", "pi", "v", "ir", "gn", "surv")}

    def mark(self, boundary: int):
        # CUDA Graph 回放不执行 Python 计时；捕获的 event 会在每次 replay 时重新记录。
        if self.graph_events:
            self.graph_events[boundary].record()
        elif self.diagnostics:
            torch.cuda.synchronize(self.args.device)
            if boundary > 0:
                phase = ("actor_update", "critic_update")[boundary - 1]
                self.times[phase] = self.times.get(phase, 0.0) + time.perf_counter() - self.phase_start
                self.stage("after_" + phase, self.iteration)
            self.phase_start = time.perf_counter()

    def finish_graph(self, policy_graph, awaiting_capture):
        if self.graph_events:
            self.graph_events[2].synchronize()
            self.times["actor_update"] = self.graph_events[0].elapsed_time(self.graph_events[1]) / 1000
            self.times["critic_update"] = self.graph_events[1].elapsed_time(self.graph_events[2]) / 1000
            phase = "warmup" if policy_graph.graph is None else ("capture" if awaiting_capture else "replay")
            self.stage("after_policy_graph_" + phase, iteration=self.iteration)

    def log(self, it: int, sim_steps: int, lr: float, disagreement):
        stats, agg = self.stats, self.agg
        if (it + 1) % self.args.log_every == 0 or it + 1 == self.args.iterations:
            mean = lambda x: float(sum(float(v) for v in x) / max(len(x), 1))  # noqa: E731
            ips = (it + 1 - self.last_iteration) / (time.time() - self.last_log_time)
            self.last_iteration = it + 1
            self.last_log_time = time.time()
            wall_h = (time.time() - self.start_time) / 3600
            term_frac = float(
                sum(float(v) for v in stats["term"]) / max(sum(float(v) for v in stats["done"]), 1)
            )
            row = [it + 1, wall_h, sim_steps, mean(agg["wm"]), mean(agg["wm8"]), mean(agg["pi"]), mean(agg["v"]), mean(agg["ir"]),
                   mean(agg["gn"]), mean(agg["surv"]), mean(stats["r"]), mean(stats["ep_len"]), mean(stats["ep_ret"]), term_frac, ips, lr]  # fmt: skip
            self.log_file.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row) + "\n")
            self.log_file.flush()
            if self.tensorboard is not None:
                scalars = {
                    "loss/world_model": row[3],
                    "error/world_model_horizon8": row[4],
                    "loss/policy": row[5],
                    "loss/critic": row[6],
                    "reward/imagined": row[7],
                    "policy/imagined_survival": row[9],
                    "reward/tracking_simulator": row[10],
                    "episode/length": row[11],
                    "episode/return_normalized": row[12],
                    "termination/fraction": row[13],
                    "throughput/iterations_per_second": ips,
                    "throughput/simulated_frames_per_second": sim_steps / max(wall_h * 3600, 1e-9),
                    "training/sim_steps": sim_steps,
                    "training/wall_hours": wall_h,
                    "training/learning_rate": lr,
                    "gradient/policy_norm": row[8],
                }
                for tag, value in scalars.items():
                    self.tensorboard.add_scalar(tag, value, it + 1)
                self.tensorboard.flush()
            print(f"it {it + 1} | {wall_h:.3f} h | wm {row[3]:.4f} e8 {row[4]:.4f} | pi {row[5]:.3f} v {row[6]:.4f} imag_r {row[7]:.3f} surv {row[9]:.3f} "
                  f"| sim_r {row[10]:.3f} ep_len {row[11]:.1f} ep_ret {row[12]:.3f} term {term_frac:.2f} | {ips:.2f} it/s"
                  + (f" | ens_u {float(disagreement):.4g}" if disagreement is not None else ""), flush=True)  # fmt: skip
            self.stats = {k: [] for k in stats}
            self.agg = {k: [] for k in agg}

    def finish_iteration(self, it: int, iter_start: float):
        if self.diagnostics:
            torch.cuda.synchronize(self.args.device)
            iter_elapsed = time.perf_counter() - iter_start
            self.timing_writer.writerow(
                (
                    it + 1,
                    f"{self.times.get('collect_total', 0):.6f}",
                    f"{self.times.get('physics_step', 0):.6f}",
                    f"{self.times.get('collect_data', 0):.6f}",
                    f"{self.times.get('world_model_update', 0):.6f}",
                    f"{self.times.get('actor_update', 0):.6f}",
                    f"{self.times.get('critic_update', 0):.6f}",
                    f"{iter_elapsed:.6f}",
                )
            )
            self.timing_file.flush()
            self.stage("iteration_end", iteration=it + 1, elapsed_s=iter_elapsed)
            if self.tensorboard is not None:
                self.tensorboard.add_scalar("memory/process_peak_allocated_bytes", self.peak, it + 1)
                for name, seconds in self.times.items():
                    self.tensorboard.add_scalar("timing/" + name + "_s", seconds, it + 1)

    def close(self):
        for resource in (self.tensorboard, self.log_file, self.stage_file, self.timing_file):
            if resource is not None:
                resource.close()


class KernelProfiler:
    def __init__(self, args):
        self.length = args.torch_profile or int(os.environ.get("SM_TORCH_PROFILE", "0"))
        self.start = args.wm_only_iters + 30
        self.log_dir = args.log_dir
        self.context = None

    def finished(self, it: int) -> bool:
        if self.length and it == self.start:
            torch.cuda.synchronize()
            self.context = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            )
            self.context.__enter__()
            self.start_time = time.time()
        if self.context is not None and it == self.start + self.length:
            torch.cuda.synchronize()
            wall_ms = 1e3 * (time.time() - self.start_time) / self.length
            self.context.__exit__(None, None, None)
            ka = self.context.key_averages()
            dev_ms = (
                lambda e: getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))
                / 1e3
                / self.length
            )  # noqa: E731
            kern = [(e.key, dev_ms(e), e.count / self.length) for e in ka if dev_ms(e) > 0]
            total = sum(k[1] for k in kern)
            is_gemm = lambda n: any(
                t in n.lower()
                for t in ("gemm", "cutlass", "sm90", "sm100", "sm120", "matmul", "nvjet", "ampere", "cublas")
            )  # noqa: E731
            gemm = sum(k[1] for k in kern if is_gemm(k[0]))
            launches = sum(k[2] for k in kern)
            print(f"[torch-profile] per iteration: wall {wall_ms:.1f} ms | GPU busy {total:.1f} ms ({100 * total / wall_ms:.0f} %) | "
                  f"GEMM {gemm:.1f} ms ({100 * gemm / max(total, 1e-9):.0f} % of GPU) | other kernels {total - gemm:.1f} ms | "
                  f"kernel launches {launches:.0f}", flush=True)  # fmt: skip
            for name, ms, cnt in sorted(kern, key=lambda k: -k[1])[:25]:
                print(
                    f"[torch-profile] {ms:7.2f} ms  x{cnt:6.0f}  {'GEMM ' if is_gemm(name) else '     '}{name[:110]}",
                    flush=True,
                )
            self.context.export_chrome_trace(os.path.join(self.log_dir, "trace.json"))
            return True
        return False
