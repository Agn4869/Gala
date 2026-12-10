"""CPU MuJoCo 50 Hz closed-loop probe with the official HoloMotion-1.5 ONNX.

Uses HoloDeploy's pinned HEFT packet/action contract. This is a local Python
reproduction, not the native HoloDeploy runtime or an official success score.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import mujoco
import numpy as np
import onnxruntime as ort

from gala.simulation.fetch_coke_scene import load_model
from gala.whole_body.v15_reference import QposTrajectory, pack_reference


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _reference(manifest: dict, trace: Path | None, trajectory_path: Path | None,
               duration_s: float) -> QposTrajectory:
    names = tuple(manifest["joint_names"])
    if trajectory_path is not None:
        with np.load(trajectory_path, allow_pickle=False) as data:
            q = data["qpos"].copy()
            declared = tuple(str(x) for x in data["joint_names"])
        if declared != names:
            raise ValueError("IK trajectory joint order differs from manifest")
        source = f"mink_collision_ik:{_sha256(trajectory_path)}"
    elif trace is None:
        count = round(duration_s * 50) + 17
        q = np.zeros((count, 36), dtype=float)
        q[:, 2] = 0.793
        q[:, 3] = 1
        q[:, 7:] = manifest["default_q"]
        source = "manifest_default_q_stand"
    else:
        with np.load(trace, allow_pickle=False) as data:
            if data["qpos"].ndim != 3 or data["qpos"].shape[2] != 36:
                raise ValueError("expected public trace qpos (T,N,36)")
            q = data["qpos"][:, 0, :].copy()
        source = f"official_public_lafan1_rollout:{_sha256(trace)}"
    times = np.arange(len(q), dtype=float) * 0.02
    return QposTrajectory(times, q, names, "world", source)


def run(model_path: Path, manifest_path: Path, g1_xml: Path,
        revo2_mjcf_dir: Path, output: Path, video: Path,
        trace: Path | None = None, trajectory_path: Path | None = None,
        duration_s: float = 1.5,
        holodeploy_python: Path | None = None,
        left_hand_close_after_tick: int | None = None) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = _sha256(model_path)
    if digest != manifest["model_sha256"]:
        raise ValueError("HoloMotion-1.5 ONNX SHA256 mismatch")
    trajectory = _reference(manifest, trace, trajectory_path, duration_s)
    steps = min(round(duration_s * 50), len(trajectory.qpos) - 16)
    if steps <= 0:
        raise ValueError("reference has no complete 320 ms lookahead")
    hal = None
    if holodeploy_python is not None:
        sys.path.insert(0, str(holodeploy_python.resolve()))
        from holodeploy.core.types import JointCommand
        from holodeploy.hal.mujoco_sim import MujocoSim
        from holodeploy.robots.spec import load_robot
        from gala.simulation.fetch_coke_scene import compose_xml

        upstream_root = holodeploy_python.parent
        scene_path = output.parent / "holodeploy_mujoco_scene.xml"
        scene_path.parent.mkdir(parents=True, exist_ok=True)
        scene_path.write_text(compose_xml(g1_xml, revo2_mjcf_dir=revo2_mjcf_dir,
                                          all_torque=True), encoding="utf-8")
        spec = load_robot(str(upstream_root / "configs/robots/unitree_g1.yaml"))
        spec.sim["mjcf"] = str(scene_path.resolve())
        spec.sim["init_base_pos"] = trajectory.qpos[0, :3].tolist()
        hal = MujocoSim(spec, realtime=False, viewer=False, elastic_band=False,
                        init_q=trajectory.qpos[0, 7:])
        model, data = hal.model, hal.data
    else:
        model = load_model(g1_xml, revo2_mjcf_dir=revo2_mjcf_dir, body_torque=True)
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
    if abs(model.opt.timestep - .002) > 1e-9:
        raise ValueError("expected 500 Hz MuJoCo physics")
    data.qpos[:7] = trajectory.qpos[0, :7]
    names = tuple(manifest["joint_names"])
    for name, angle in zip(names, trajectory.qpos[0, 7:]):
        data.qpos[model.joint(name).qposadr[0]] = angle
    if trace is not None or trajectory_path is not None:
        for name, velocity in zip(names, np.diff(trajectory.qpos[:2, 7:], axis=0)[0] / .02):
            data.qvel[model.joint(name).dofadr[0]] = velocity
    mujoco.mj_forward(model, data)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    started = perf_counter()
    session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
    load_s = perf_counter() - started
    if [x.name for x in session.get_inputs()] != ["proprio", "reference", "previous_action", "memory", "step"]:
        raise ValueError("unexpected ONNX input order")
    memory = np.zeros(manifest["memory_shape"], dtype=np.float32)
    previous = np.zeros((1, 29), dtype=np.float32)
    scale = np.asarray(manifest["action_scale"])
    default = np.asarray(manifest["default_q"])
    kp = np.asarray(manifest["kp"])
    kd = np.asarray(manifest["kd"])
    qadr = np.array([model.joint(n).qposadr[0] for n in names])
    vadr = np.array([model.joint(n).dofadr[0] for n in names])
    aids = np.array([model.actuator(n).id for n in names])
    hand_aids = np.array([i for i in range(model.nu) if i not in set(aids)], dtype=int)
    hand_qadr = np.array([model.jnt_qposadr[model.actuator_trnid[i, 0]] for i in hand_aids])
    hand_vadr = np.array([model.jnt_dofadr[model.actuator_trnid[i, 0]] for i in hand_aids])
    hand_names = [model.joint(model.actuator_trnid[i, 0]).name for i in hand_aids]
    if left_hand_close_after_tick is not None:
        if hal is None:
            raise ValueError("independent Revo2 torque control requires HoloDeploy MuJoCo HAL")
        hal.extra_ids = np.array([], dtype=int)  # Gala drives only the Revo2 motors below.
    qrange = model.jnt_range[[model.joint(n).id for n in names]]
    pelvis = model.body("pelvis").id
    wrist = model.body("right_wrist_yaw_link").id
    left_wrist = model.body("left_wrist_yaw_link").id
    handle_geom = model.geom("fridge_handle").id
    fridge_body = model.body("fridge_cabinet").id
    door_body = model.body("fridge_door").id
    left_hand_bodies = {left_wrist}
    for body_id in range(1, model.nbody):
        parent = body_id
        while parent > 0:
            if parent == left_wrist:
                left_hand_bodies.add(body_id)
                break
            parent = int(model.body_parentid[parent])
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.lookat[:] = (.45, 0, .85)
    camera.distance = 2.1
    camera.azimuth = 135
    camera.elevation = -12
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg required for phase video")
    video.parent.mkdir(parents=True, exist_ok=True)
    writer = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo",
                               "-pix_fmt", "rgb24", "-s", "352x256", "-r", "25", "-i", "-",
                               "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video)],
                              stdin=subprocess.PIPE)
    inference_ms, errors, heights, tilts, wrist_xyz = [], [], [], [], []
    root_position_errors, root_orientation_errors = [], []
    left_wrist_xyz, handle_dists, fridge_contacts, hand_handle_contacts, door_angles = [], [], [], [], []
    unexpected_fridge_contacts = []
    unexpected_pairs = set()
    handle_contact_bodies = set()
    failure = None
    try:
        with mujoco.Renderer(model, width=352, height=256) as renderer:
            for tick in range(steps):
                # Robot joint order is checked by names; gyro is pelvis local.
                if hal is not None:
                    state = hal.read_state()
                    model_order = np.asarray([spec.joint_names.index(name) for name in names])
                    proprio = np.concatenate((state.q[model_order], state.dq[model_order],
                                              state.base_gyro, state.base_quat_wxyz)).astype(np.float32)[None]
                else:
                    spatial = np.zeros(6)
                    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY,
                                             pelvis, spatial, 1)
                    proprio = np.concatenate((data.qpos[qadr], data.qvel[vadr],
                                              spatial[:3], data.qpos[3:7])).astype(np.float32)[None]
                packet = pack_reference(trajectory, tick, manifest_path)[None]
                start = perf_counter()
                action, memory, observation = session.run(None, {
                    "proprio": proprio, "reference": packet,
                    "previous_action": previous, "memory": memory,
                    "step": np.array([tick], dtype=np.int64),
                })
                inference_ms.append((perf_counter() - start) * 1000)
                if not np.isfinite(action).all() or not np.isfinite(memory).all():
                    failure = "nonfinite_model_output"
                    break
                previous = action.astype(np.float32)
                targets = np.clip(default + action[0] * scale, qrange[:, 0], qrange[:, 1])
                if hal is not None:
                    cmd = JointCommand(q=targets, kp=kp, kd=kd)
                    hal.write_command(cmd)
                    if left_hand_close_after_tick is None:
                        hal.step(.02)
                    else:
                        hand_target = np.array([.5 if tick >= left_hand_close_after_tick
                                                and name.startswith("left_") else 0.0
                                                for name in hand_names])
                        for _ in range(10):
                            hand_torque = 5.0 * (hand_target - data.qpos[hand_qadr]) \
                                          - .2 * data.qvel[hand_vadr]
                            data.ctrl[hand_aids] = np.clip(
                                hand_torque, model.actuator_ctrlrange[hand_aids, 0],
                                model.actuator_ctrlrange[hand_aids, 1])
                            hal.step(.002)
                else:
                    for _ in range(10):
                        torque = kp * (targets - data.qpos[qadr]) - kd * data.qvel[vadr]
                        data.ctrl[aids] = np.clip(torque, model.actuator_ctrlrange[aids, 0],
                                                  model.actuator_ctrlrange[aids, 1])
                        mujoco.mj_step(model, data)
                if not np.isfinite(data.qpos).all():
                    failure = "nonfinite_physics_state"
                    break
                errors.append(data.qpos[qadr] - trajectory.qpos[tick, 7:])
                reference_root = trajectory.qpos[tick]
                root_position_errors.append(float(np.linalg.norm(data.qpos[:3] - reference_root[:3])))
                dot = abs(float(np.dot(data.qpos[3:7], reference_root[3:7])))
                root_orientation_errors.append(float(2 * np.degrees(np.arccos(np.clip(dot, -1, 1)))))
                heights.append(float(data.xpos[pelvis, 2]))
                tilts.append(float(np.degrees(np.arccos(np.clip(data.xmat[pelvis, 8], -1, 1)))))
                wrist_xyz.append(data.xpos[wrist].tolist())
                left_wrist_xyz.append(data.xpos[left_wrist].tolist())
                handle_dists.append(float(np.linalg.norm(data.xpos[left_wrist] - data.geom_xpos[handle_geom])))
                door_angles.append(float(data.qpos[model.joint("fridge_door_hinge").qposadr[0]]))
                fridge_contacts.append(sum(1 for c in data.contact
                    if {int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])}
                    & {fridge_body, door_body}
                    and any(0 < model.geom_bodyid[g] < fridge_body for g in (c.geom1, c.geom2))))
                hand_handle_contacts.append(sum(1 for c in data.contact
                    if handle_geom in (c.geom1, c.geom2)
                    and any(model.geom_bodyid[g] in left_hand_bodies for g in (c.geom1, c.geom2))))
                for c in data.contact:
                    if handle_geom in (c.geom1, c.geom2):
                        for geom in (c.geom1, c.geom2):
                            body_id = int(model.geom_bodyid[geom])
                            if body_id in left_hand_bodies:
                                handle_contact_bodies.add(model.body(body_id).name)
                unexpected = 0
                for c in data.contact:
                    pair = (c.geom1, c.geom2)
                    robot_geom = next((g for g in pair
                                       if 0 < model.geom_bodyid[g] < fridge_body), None)
                    fridge_geom = next((g for g in pair
                                        if model.geom_bodyid[g] in (fridge_body, door_body)), None)
                    if robot_geom is None or fridge_geom is None or fridge_geom == handle_geom:
                        continue
                    unexpected += 1
                    unexpected_pairs.add((model.body(model.geom_bodyid[robot_geom]).name,
                                          model.geom(fridge_geom).name))
                unexpected_fridge_contacts.append(unexpected)
                if tick % 2 == 0:
                    renderer.update_scene(data, camera=camera)
                    writer.stdin.write(renderer.render().tobytes())
                if heights[-1] < .45 or tilts[-1] > 45:
                    failure = "robot_fell"
                    break
    finally:
        writer.stdin.close()
        writer.wait(timeout=30)
    err = np.asarray(errors)
    planned_hinge = 0.0
    if trajectory_path is not None:
        plan_report = trajectory_path.with_name("report.json")
        if plan_report.is_file():
            planned_hinge = float(json.loads(plan_report.read_text(encoding="utf-8")).get("planned_hinge_rad", 0))
    task_failure = None
    if planned_hinge > 0 and (not door_angles or door_angles[-1] < .8 * planned_hinge):
        task_failure = "door_not_opened_no_opposing_handle_grasp" \
                       if not any("thumb" in name for name in handle_contact_bodies) \
                       else "door_not_opened_despite_hand_contact"
    stats = {
        "kind": "holodeploy_python_mujoco_hal_closed_loop" if hal is not None
                else "local_python_closed_loop_not_native_holodeploy",
        "reference_source": trajectory.source,
        "model_sha256": digest,
        "g1_source": str(g1_xml.resolve()),
        "hand_source": str(revo2_mjcf_dir.resolve()),
        "control_hz": 50,
        "physics_hz": 500,
        "requested_duration_s": duration_s,
        "executed_ticks": len(errors),
        "executed_duration_s": round(len(errors) / 50, 3),
        "failure_reason": failure,
        "task_failure_reason": task_failure,
        "planned_hinge_rad": planned_hinge,
        "joint_rmse_rad": float(np.sqrt(np.mean(err ** 2))) if err.size else None,
        "joint_rmse_29_rad": np.sqrt(np.mean(err ** 2, axis=0)).tolist() if err.size else [],
        "root_position_rmse_m": float(np.sqrt(np.mean(np.square(root_position_errors))))
                                if root_position_errors else None,
        "root_orientation_rmse_deg": float(np.sqrt(np.mean(np.square(root_orientation_errors))))
                                     if root_orientation_errors else None,
        "min_root_height_m": min(heights) if heights else None,
        "max_root_tilt_deg": max(tilts) if tilts else None,
        "root_final_xyz_m": data.qpos[:3].tolist(),
        "root_final_quat_wxyz": data.qpos[3:7].tolist(),
        "right_wrist_motion_m": float(np.linalg.norm(np.asarray(wrist_xyz[-1]) - wrist_xyz[0]))
                                if len(wrist_xyz) > 1 else 0.0,
        "left_wrist_motion_m": float(np.linalg.norm(np.asarray(left_wrist_xyz[-1]) - left_wrist_xyz[0]))
                               if len(left_wrist_xyz) > 1 else 0.0,
        "final_left_wrist_handle_distance_m": handle_dists[-1] if handle_dists else None,
        "min_left_wrist_handle_distance_m": min(handle_dists) if handle_dists else None,
        "max_robot_fridge_contact_pairs": max(fridge_contacts) if fridge_contacts else None,
        "max_unexpected_robot_fridge_contact_pairs": max(unexpected_fridge_contacts)
                                                    if unexpected_fridge_contacts else None,
        "unexpected_robot_fridge_pairs": [list(p) for p in sorted(unexpected_pairs)],
        "left_hand_handle_contact_samples": sum(hand_handle_contacts),
        "left_hand_handle_contact_bodies": sorted(handle_contact_bodies),
        "left_hand_close_after_tick": left_hand_close_after_tick,
        "final_door_angle_rad": door_angles[-1] if door_angles else None,
        "inference_p50_ms": float(np.percentile(inference_ms, 50)) if inference_ms else None,
        "inference_p95_ms": float(np.percentile(inference_ms, 95)) if inference_ms else None,
        "model_load_s": load_s,
        "video": str(video.resolve()),
        "limitations": ["Menagerie G1 dynamics and provisional Revo2 flange differ from official HoloDeploy SONIC model",
                        "Official Python MuJoCo HAL used" if hal is not None else "Local Python PD physics loop used",
                        "Native Rust HoloDeploy 1.5 controller unavailable on this Windows host"],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--g1-xml", type=Path, required=True)
    parser.add_argument("--revo2-mjcf-dir", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument("--holodeploy-python", type=Path)
    parser.add_argument("--left-hand-close-after-tick", type=int)
    parser.add_argument("--duration-s", type=float, default=1.5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.model, args.manifest, args.g1_xml, args.revo2_mjcf_dir,
                         args.output, args.video, args.trace, args.trajectory,
                         args.duration_s, args.holodeploy_python,
                         args.left_hand_close_after_tick), indent=2))


if __name__ == "__main__":
    main()
