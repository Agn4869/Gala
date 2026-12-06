"""Single-G1, five-link reference tracking with the published V2 ONNX and MuJoCo."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor"))
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import cv2
import mujoco as mj
import numpy as np
import torch
if __package__:
    from gala.simulation.v2_runtime import LINKS, POLICY_DT, SUBSTEPS, load_plant
else:
    from v2_runtime import LINKS, POLICY_DT, SUBSTEPS, load_plant


def initialize(model, data, clip, names):
    src_names = clip["joint_names"].tolist()
    joint_ids = [model.joint(name).id for name in names]
    qadr = model.jnt_qposadr[joint_ids]
    vadr = model.jnt_dofadr[joint_ids]
    root = model.joint("floating_base_joint").id
    rq = model.jnt_qposadr[root]
    rv = model.jnt_dofadr[root]
    order = [src_names.index(name) for name in names]
    init = np.tile(model.qpos0, (2, 1))
    init[:, rq:rq+3] = clip["pos"][:2, 0]
    init[:, rq+3:rq+7] = clip["quat"][:2, 0]
    init[:, qadr] = clip["initial_joint_pos"][:, order]
    data.qpos[:] = init[0]
    mj.mj_differentiatePos(model, data.qvel, POLICY_DT, init[0], init[1])
    mj.mj_forward(model, data)
    return qadr, vadr, rv


def draw_frame(renderer, camera, data, actual, goal, task_goal=None):
    camera.lookat[:] = (actual[0, 0], actual[0, 1], .71)
    renderer.update_scene(data, camera=camera)
    sc = renderer.scene
    if task_goal is not None:
        # 绿色圆盘表示固定世界系终点。相机跟随骨盆，终点保持在地面原位。
        mj.mjv_initGeom(sc.geoms[sc.ngeom], mj.mjtGeom.mjGEOM_CYLINDER,
                        np.array([.10,.003,0.]), np.array([task_goal.x,task_goal.y,.004]),
                        np.eye(3).ravel(), np.array([.15,.95,.25,.6],np.float32))
        sc.ngeom += 1
    for points, radius, color in ((goal, .032, [1., .35, .04, .88]), (actual, .021, [.0, .84, 1., 1.])):
        for p in points:
            g = sc.geoms[sc.ngeom]
            mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_SPHERE, np.full(3, radius), p, np.eye(3).ravel(), np.array(color, np.float32))
            sc.ngeom += 1
    frame = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
    cv2.putText(frame, "Orange: target   Cyan: measured", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, .65, (255,255,255), 2)
    mean_cm = 100 * np.linalg.norm(actual-goal, axis=1).mean()
    cv2.putText(frame, f"{data.time:.2f} s     Mean error {mean_cm:.1f} cm", (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX, .60, (255,255,255), 1)
    if task_goal is not None:
        remaining = np.linalg.norm(actual[0,:2] - [task_goal.x,task_goal.y])
        cv2.putText(frame, f"Green: destination   Distance to goal: {remaining:.2f} m", (15,88),
                    cv2.FONT_HERSHEY_SIMPLEX,.60,(255,255,255),1)
    return frame


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    model, controller, names = load_plant(ROOT, args.device)
    network = controller.module
    data = mj.MjData(model)
    with np.load(ROOT / "clips" / (args.clip + ".npz"), allow_pickle=False) as f:
        clip = dict(f)
    if tuple(clip["links"]) != LINKS or float(clip["fps"]) != 50:
        raise ValueError("Reference link order or control rate mismatch")
    pos, quat = clip["pos"], clip["quat"]
    qadr, vadr, rv = initialize(model, data, clip, names)
    ids = [model.body(name).id for name in LINKS]
    kp, kd = [np.array(controller.module.metadata[key].split(","), dtype=float) for key in ("joint_stiffness", "joint_damping")]
    out = args.output or ROOT / "runs" / (args.clip + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(parents=True, exist_ok=False)
    print(f"Output: {out.resolve()}", flush=True)
    renderer = mj.Renderer(model, height=600, width=800)
    camera = mj.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 2.6, 120, -12
    video = cv2.VideoWriter(str(out / "tracking.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25., (800,600))
    window_count = len(pos) - 5
    n = min(window_count, args.steps or window_count)
    errors = []
    angular_errors = []
    reason = "clip_end" if n == window_count else "step_limit"
    def tensor(a):
        return torch.tensor(a, dtype=torch.float32).unsqueeze(0)
    try:
        if not video.isOpened():
            raise RuntimeError("OpenCV could not open the MP4 writer")
        with (out / "tracking.csv").open("x", newline="") as f:
            log = csv.writer(f)
            log.writerow(["frame","time_s","pelvis_height_m",*[name+"_error_m" for name in LINKS],
                         *[name+"_angle_deg" for name in LINKS]])
            for t in range(n):
                # 只在初始化读取两个全身姿态。此后关节状态、角速度均来自 MuJoCo。
                # 五点保留片段的世界系锚点，误差也在同一固定世界系计算。
                target = controller(reference_position_w=tensor(pos[t+1:t+6]), reference_quaternion_wxyz=tensor(quat[t+1:t+6]),
                    current_reference_root_position_w=tensor(pos[t,0]), reference_root_height=tensor(pos[t,0,2:3]),
                    robot_root_quaternion_wxyz=tensor(data.xquat[ids[0]]), robot_root_angular_velocity_b=tensor(data.qvel[rv+3:rv+6]),
                    robot_joint_position=tensor(data.qpos[qadr]), robot_joint_velocity=tensor(data.qvel[vadr]))[0].numpy()
                for _ in range(SUBSTEPS):
                    data.ctrl[:] = np.clip(kp*(target-data.qpos[qadr])-kd*data.qvel[vadr], *model.actuator_ctrlrange.T)
                    mj.mj_step(model, data)
                # mj_step 后刷新派生位姿，严格用 t+1 的测量对比 t+1 的参考。
                mj.mj_forward(model, data)
                actual = data.xpos[ids]
                if not np.isfinite(data.qvel).all() or not np.isfinite(actual).all() or not np.isclose(data.time,(t+1)*POLICY_DT):
                    raise RuntimeError(f"Invalid physical state at frame {t+1}")
                goal = pos[t+1]
                err = np.linalg.norm(actual-goal, axis=1)
                dot = np.sum(data.xquat[ids] * quat[t+1], axis=1)
                angle = np.rad2deg(2*np.arccos(np.clip(np.abs(dot),0,1)))
                errors.append(err)
                angular_errors.append(angle)
                log.writerow([t+1, data.time, actual[0,2], *err, *angle])
                fall = actual[0,2] < .45 or data.xmat[ids[0],8] < .5
                if t % 2 == 0 or fall:
                    video.write(draw_frame(renderer,camera,data,actual,goal))
                if fall:
                    reason = "fall"
                    break
                if (t+1) % 50 == 0:
                    print(f"{t+1}/{n} ticks, five-point mean {err.mean():.3f} m", flush=True)
    finally:
        video.release()
        renderer.close()
    report = dict(clip=args.clip, provider=network.provider, steps=len(errors), available_steps=window_count,
                  stop_reason=reason, simulated_seconds=data.time, mean_error_m=np.mean(errors),
                  mean_error_by_link_m=dict(zip(LINKS,np.mean(errors,axis=0))),
                  mean_angle_by_link_deg=dict(zip(LINKS,np.mean(angular_errors,axis=0))), video="tracking.mp4")
    print(json.dumps(report,indent=2),flush=True)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    if args.open_video and os.name=="nt":
        os.startfile(out/"tracking.mp4")
    return 2 if reason=="fall" else 0


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", choices=["walk","taichi"], default="walk")
    parser.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    parser.add_argument("--steps",type=int)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--open-video",action="store_true")
    args=parser.parse_args()
    if args.steps is not None and args.steps<1:
        parser.error("--steps must be positive")
    sys.exit(run(args))
