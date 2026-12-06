"""Train a five-point motion prior and a goal-conditioned G1 upper policy."""

import argparse
import csv
import json
from math import ceil
from pathlib import Path

import numpy as np
import torch
from holoboxing.evaluation.runtime.representation import encode_c
from gala.learning.models import load_policy
from gala.learning.train import fit
from gala.navigation.forward_task import ForwardTask
from gala.navigation.goal import GoalController
from gala.simulation.forward import ForwardPlant
from gala.whole_body.gait import DT, FivePointGait, LinkPose


class GaitTeacher:
    """Used only for generating supervised samples."""

    def __init__(self, plant):
        p, q = plant.measured()
        self.gait = FivePointGait(
            tuple(LinkPose(tuple(pi.tolist()), tuple(qi.tolist())) for pi, qi in zip(p[0], q[0]))
        )
        self.controller = GoalController()

    def reference(self, plant, goal):
        cmd = self.controller.command(plant.pose, goal)
        frames = self.gait.preview(cmd)
        fp = torch.tensor([[p.position for p in frame] for frame in frames], dtype=torch.float32)[
            None
        ]
        fq = torch.tensor([[p.quaternion for p in frame] for frame in frames], dtype=torch.float32)[
            None
        ]
        self.gait.advance(cmd)
        return encode_c(*plant.measured(), fp, fq)


@torch.inference_mode()
def episode(plant, distance, seconds, policy=None, video=None):
    plant.reset()
    task = ForwardTask(plant.pose, distance)
    teacher = GaitTeacher(plant) if policy is None else None
    samples, targets, path = [], [], []
    hold = 0
    reason = "timeout"
    for tick in range(ceil(seconds / DT)):
        obs = plant.observation(task.goal)
        if teacher is not None:
            ref = teacher.reference(plant, task.goal)
            samples.append(obs)
            targets.append(ref[0].numpy())
        else:
            ref = policy(torch.from_numpy(obs)[None])
        actual_reference = plant.step(ref)
        speed = np.linalg.norm(plant.data.qvel[:2])
        progress, error, steady = task.measure(plant.pose, speed)
        hold = hold + 1 if steady else 0
        height = float(plant.data.xpos[plant.body[0], 2])
        path.append((tick + 1, progress, error, speed, height, plant.pose.x, plant.pose.y))
        if video is not None and tick % 2 == 0:
            video.frame(plant, actual_reference, task.goal)
        if height < 0.45 or plant.data.xmat[plant.body[0], 8] < 0.5:
            reason = "fall"
            break
        if hold >= 50:
            reason = "arrived"
            break
    report = dict(
        distance_m=distance,
        forward_progress_m=float(progress),
        final_error_m=float(error),
        steps=len(path),
        stable_s=hold * DT,
        stop_reason=reason,
    )
    return samples, targets, path, report


class Video:
    def __init__(self, plant, path):
        import cv2
        import mujoco

        self.renderer = mujoco.Renderer(plant.model, height=600, width=800)
        self.cam = mujoco.MjvCamera()
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 2.6, 120, -12
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (800, 600))
        if not self.writer.isOpened():
            self.close()
            raise RuntimeError("Cannot create MP4")

    def frame(self, plant, target, goal):
        from experiments.v2_replay.replay import draw_frame

        self.writer.write(
            draw_frame(
                self.renderer, self.cam, plant.data, plant.data.xpos[plant.body], target, goal
            )
        )

    def close(self):
        self.writer.release()
        self.renderer.close()


def collect(plant, args):
    for split, distances in (("train", args.train_distances), ("val", args.val_distances)):
        xs, ys, reports = [], [], []
        for distance in distances:
            x, y, _, report = episode(plant, distance, args.seconds)
            reports.append(report)
            # 跌倒的教师轨迹无法提供成功走到终点的示范。
            if report["stop_reason"] == "arrived":
                xs.extend(x)
                ys.extend(y)
            print("teacher", split, report, flush=True)
        (args.output / f"{split}-episodes.json").write_text(json.dumps(reports, indent=2))
        if not any(r["distance_m"] > 0.1 and r["stop_reason"] == "arrived" for r in reports):
            raise RuntimeError(f"No successful moving teacher episode for {split}")
        np.savez_compressed(args.output / f"{split}.npz", obs=np.stack(xs), reference=np.stack(ys))


def train(args):
    prior = args.output / "prior.pt"
    upper = args.output / "planner.pt"
    for stage, path, epochs in (
        ("prior", prior, args.prior_epochs),
        ("sl", upper, args.planner_epochs),
    ):
        fit(
            argparse.Namespace(
                stage=stage,
                train=args.output / "train.npz",
                val=args.output / "val.npz",
                output=path,
                device=args.device,
                epochs=epochs,
                batch=128,
                lr=0.0003,
                seed=args.seed,
                prior=prior,
            )
        )
    return upper


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "run"])
    p.add_argument("--kit", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--backend", choices=["mujoco", "mjlab"], default="mujoco")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--meters", type=float, default=0.5)
    p.add_argument("--seconds", type=float, default=10)
    p.add_argument("--train-distances", type=float, nargs="+", default=[0.0, 0.35, 0.65, 1.0])
    p.add_argument("--val-distances", type=float, nargs="+", default=[0.8])
    p.add_argument("--prior-epochs", type=int, default=40)
    p.add_argument("--planner-epochs", type=int, default=60)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--policy", type=Path)
    p.add_argument("--video", action="store_true")
    args = p.parse_args()
    if args.mode == "run" and not args.policy:
        p.error("run requires --policy")
    if (
        not np.isfinite(args.seconds)
        or args.seconds <= 0
        or min(args.prior_epochs, args.planner_epochs) < 1
    ):
        p.error("expected positive duration and epoch counts")
    distances = [*args.train_distances, *args.val_distances, args.meters]
    if not all(np.isfinite(x) and x >= 0 for x in distances):
        p.error("distances must be finite and nonnegative")
    if args.mode == "train" and (
        set(args.train_distances) & set(args.val_distances) or args.meters in distances[:-1]
    ):
        p.error("use distinct train, validation and evaluation goals")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    plant = ForwardPlant(args.kit, args.backend, args.device)
    if args.mode == "train":
        collect(plant, args)
        checkpoint = train(args)
    else:
        checkpoint = args.policy
    policy = load_policy(checkpoint, device="cpu")
    video = Video(plant, args.output / "forward.mp4") if args.video else None
    try:
        _, _, path, report = episode(plant, args.meters, args.seconds, policy=policy, video=video)
    finally:
        if video:
            video.close()
    with (args.output / "trajectory.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "forward_m", "error_m", "speed_mps", "pelvis_z_m", "x_m", "y_m"])
        writer.writerows(path)
    report.update(
        backend=args.backend, lower_provider=plant.lower.module.provider, policy=str(checkpoint)
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report, flush=True)
    return 0 if report["stop_reason"] == "arrived" else 2


if __name__ == "__main__":
    raise SystemExit(main())
