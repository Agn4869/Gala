"""Run one controlled A-D experiment using native Phyzoic on the training host."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "A": ("--holomotion_temporal", 2048, False),
    "B": ("--holomotion_joint", 2048, False),
    "C": ("--holomotion_joint", 4096, False),
    "D": ("--holomotion_joint", 4096, True),
}


def summarize(run):
    def rows(name):
        with (run / name).open(newline="") as stream:
            return list(csv.DictReader(stream))
    memory = rows("memory_stages.csv")
    report = json.loads((run / "eval/report.json").read_text(encoding="utf-8"))
    return dict(parameters=json.loads((run / "model_sizes.json").read_text()),
                peak_torch_allocated_bytes=max(int(row["phase_peak_allocated_bytes"]) for row in memory),
                last_training_metrics=rows("train_log.csv")[-1],
                phase_timings="phase_timing.csv", phase_memory="memory_stages.csv",
                graph_replay_iterations=sum(row["stage"] == "after_policy_graph_replay" for row in memory),
                tracking=report["clip_results"], evaluation_step_limit_reached=report["step_limit_reached"])


def main(group=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if group is None:
        parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--short", action="store_true", help="8 iterations including actor updates and graph replay")
    parser.add_argument("--iterations", type=int, help="total iteration target, including resumed iterations")
    parser.add_argument("--resume", action="store_true", help="resume last.pt in this run directory")
    parser.add_argument("--eval-only", action="store_true", help="repeat evaluation and regenerate the summary")
    parser.add_argument("--dry-run", action="store_true", help="print commands without starting Phyzoic")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--motion-dir", type=Path, default=ROOT / "data/motions_multiaction")
    parser.add_argument("--eval-motion-dir", type=Path, help="default: same clips as training")
    parser.add_argument("--eval-steps", type=int)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sim-root", type=Path, help="Phyzoic 2026b installation")
    args = parser.parse_args()
    group = group or args.group
    actor, chunk, graph = GROUPS[group]
    iterations = args.iterations if args.iterations is not None else (8 if args.short else 320000)
    eval_steps = args.eval_steps if args.eval_steps is not None else (200 if args.short else 20000)
    if min(iterations, eval_steps, args.num_envs) < 1 or not args.device.startswith("cuda:"):
        parser.error("Choose positive sizes and a CUDA device on the training host")
    tag = "short" if args.short else "train"
    run = (args.run_dir or ROOT / "runs" / f"5090-{group}-{tag}").resolve()
    train_dir = args.motion_dir.resolve()
    eval_dir = (args.eval_motion_dir or train_dir).resolve()
    launcher = [sys.executable, str(ROOT / "scripts/phyzoic_entry.py")]
    host = ["--device", args.device]
    if args.sim_root:
        host += ["--sim-root", str(args.sim_root)]
    train = launcher + ["train", *host, "--num-envs", str(args.num_envs),
                        "--motion-dir", str(train_dir), "--run-dir", str(run),
                        "--policy_profile", "holomotion-v1.4.0", actor, "--pi_batch", "4096",
                        "--pi_microbatch", str(chunk), "--horizon", "32", "--fk_layered",
                        "--no-muon", "--tensorboard", "--memory_diagnostics", "--family_balanced_resets",
                        "--iterations", str(iterations), "--seed", "0"]
    if args.short:
        train += ["--wm_only_iters", "1", "--buffer_steps", "64", "--warmup_steps", "64",
                  "--log_every", "1", "--ckpt_every", "2"]
    if graph:
        train += ["--cuda-graph"]
    checkpoint = run / "last.pt"
    if args.resume:
        train += ["--checkpoint", str(checkpoint)]
    evaluate = launcher + ["eval", *host, "--all-clips", "--motion-dir", str(eval_dir),
                           "--steps", str(eval_steps), "--checkpoint", str(checkpoint),
                           "--run-dir", str(run / "eval")]
    commands = [evaluate] if args.eval_only else [train, evaluate]
    if args.dry_run:
        print(json.dumps(commands, indent=2))
        return
    if (args.resume or args.eval_only) and not checkpoint.is_file():
        parser.error(f"Missing {checkpoint}")
    if args.resume or args.eval_only:
        saved = json.loads((run / "args.json").read_text())
        if (not saved.get(actor[2:]) or saved["pi_microbatch"] != chunk or saved["cuda_graph"] != graph
                or saved["pi_batch"] != 4096 or not saved["fk_layered"] or saved["fk_reuse"]):
            parser.error("Saved run configuration differs from selected experiment")
    for command in commands:
        subprocess.run(command, check=True)
    summary = summarize(run)
    summary.update(group=group, evaluation_motion_dir=str(eval_dir), training_motion_dir=str(train_dir))
    (run / "experiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
