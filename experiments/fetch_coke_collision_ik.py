"""Collision-constrained Mink pregrasp; kinematic candidate, not physical reach."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

import mink
import mujoco
import numpy as np

from gala.simulation.fetch_coke_scene import load_model


def run(g1_xml: Path, revo2_mjcf_dir: Path, manifest_path: Path,
        output: Path, reference: Path, video: Path, iterations: int = 100,
        hinge_rad: float = 0.0) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model = load_model(g1_xml, revo2_mjcf_dir=revo2_mjcf_dir)
    config = mink.Configuration(model)
    config.update_from_keyframe("stand")
    q = config.data.qpos.copy()
    q[0], q[2] = .35, .793
    for name, value in zip(manifest["joint_names"], manifest["default_q"]):
        q[model.joint(name).qposadr[0]] = value
    config.update(q)
    start = q.copy()
    handle = config.data.geom_xpos[model.geom("fridge_handle").id].copy()
    target = handle + np.array([-.12, 0, 0])
    wrist = mink.FrameTask("left_wrist_yaw_link", "body", position_cost=25.0,
                           orientation_cost=0.0)
    wrist.set_target(mink.SE3.from_translation(target))
    tasks = [wrist]
    for name in ("left_ankle_roll_link", "right_ankle_roll_link", "pelvis"):
        task = mink.FrameTask(name, "body", position_cost=10.0, orientation_cost=3.0)
        task.set_target_from_configuration(config)
        tasks.append(task)
    posture = mink.PostureTask(model, cost=.05)
    posture.set_target_from_configuration(config)
    tasks.append(posture)
    # G1 root and 29 body joints occupy velocity indices 0..34. Lock the
    # root, Revo2 fingers, passive door and free can during the IK solve.
    freeze = mink.DofFreezingTask(model, list(range(6)) + list(range(35, model.nv)))
    fridge_body = model.body("fridge_cabinet").id
    door_body = model.body("fridge_door").id
    robot_geoms = [i for i in range(model.ngeom)
                   if model.geom_contype[i] and 0 < model.geom_bodyid[i] < fridge_body]
    fridge_geoms = [i for i in range(model.ngeom)
                    if model.geom_contype[i] and model.geom_bodyid[i] in (fridge_body, door_body)]
    collision = mink.CollisionAvoidanceLimit(
        model, [(robot_geoms, fridge_geoms)], gain=.75,
        minimum_distance_from_collisions=.015,
        collision_detection_distance=.10)
    # Conservative 1 rad/s cap keeps the 50 Hz candidate from teleporting
    # through obstacles or outrunning the downstream tracker.
    speed = mink.VelocityLimit(model, {name: 1.0 for name in manifest["joint_names"]})
    limits = [mink.ConfigurationLimit(model), speed, collision]
    frames = [start[:36].copy()]
    errors, contacts = [], []
    for _ in range(iterations):
        velocity = mink.solve_ik(config, tasks, .02, "daqp", damping=.05,
                                 limits=limits, constraints=[freeze])
        config.integrate_inplace(velocity, .02)
        frames.append(config.data.qpos[:36].copy())
        errors.append(float(np.linalg.norm(config.data.xpos[model.body("left_wrist_yaw_link").id] - target)))
        contacts.append(sum(1 for c in config.data.contact
                            if {int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])}
                            & {fridge_body, door_body}
                            and any(0 < model.geom_bodyid[g] < fridge_body
                                    for g in (c.geom1, c.geom2))))
        if errors[-1] < .025:
            break
    pregrasp_ticks = len(frames) - 1
    arc_errors = []
    if hinge_rad > 0:
        # Hold at the pregrasp while the independent hand controller closes.
        frames.extend([frames[-1].copy() for _ in range(20)])
        hinge_xy = config.data.xpos[door_body].copy()[:2]
        relative_xy = handle[:2] - hinge_xy
        arc_limit = mink.CollisionAvoidanceLimit(
            model, [(robot_geoms, [g for g in fridge_geoms
                                  if g != model.geom("fridge_handle").id])],
            gain=.75, minimum_distance_from_collisions=.015,
            collision_detection_distance=.10)
        for step in range(1, 51):
            theta = hinge_rad * step / 50
            co, si = np.cos(theta), np.sin(theta)
            moved = hinge_xy + np.array([co * relative_xy[0] - si * relative_xy[1],
                                         si * relative_xy[0] + co * relative_xy[1]])
            arc_target = np.array([moved[0] - .12, moved[1], handle[2]])
            wrist.set_target(mink.SE3.from_translation(arc_target))
            velocity = mink.solve_ik(config, tasks, .02, "daqp", damping=.05,
                                     limits=[mink.ConfigurationLimit(model), speed, arc_limit],
                                     constraints=[freeze])
            config.integrate_inplace(velocity, .02)
            frames.append(config.data.qpos[:36].copy())
            arc_errors.append(float(np.linalg.norm(
                config.data.xpos[model.body("left_wrist_yaw_link").id] - arc_target)))
    qpos = np.asarray(frames)
    # The official policy needs 16 future ticks even at the last moving frame.
    qpos = np.concatenate((qpos, np.repeat(qpos[-1:], 17, axis=0)))
    # Check interpolated poses too; contact only at IK knots is insufficient.
    swept_contacts = 0
    for a, b in zip(qpos[:-1], qpos[1:]):
        for alpha in (.25, .5, .75):
            config.update(np.r_[(1 - alpha) * a + alpha * b, start[36:]])
            swept_contacts = max(swept_contacts, sum(
                1 for c in config.data.contact
                if {int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])}
                & {fridge_body, door_body}
                and any(0 < model.geom_bodyid[g] < fridge_body
                        for g in (c.geom1, c.geom2))))
    reference.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(reference, time_s=np.arange(len(qpos)) * .02,
                        qpos=qpos, joint_names=np.asarray(manifest["joint_names"]))
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg required")
    video.parent.mkdir(parents=True, exist_ok=True)
    writer = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo",
                               "-pix_fmt", "rgb24", "-s", "352x256", "-r", "25", "-i", "-",
                               "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video)],
                              stdin=subprocess.PIPE)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.lookat[:] = (.75, 0, .85)
    camera.distance = 2.2
    camera.azimuth = 145
    camera.elevation = -12
    try:
        with mujoco.Renderer(model, width=352, height=256) as renderer:
            for pose in qpos[::2]:
                config.update(np.r_[pose, start[36:]])
                renderer.update_scene(config.data, camera=camera)
                writer.stdin.write(renderer.render().tobytes())
    finally:
        writer.stdin.close()
        writer.wait(timeout=30)
    result = {
        "kind": "kinematic_collision_constrained_hinge_attempt" if hinge_rad > 0
                else "kinematic_collision_constrained_pregrasp_only",
        "iterations": len(errors),
        "target_wrist_world_m": target.tolist(),
        "handle_world_m": handle.tolist(),
        "final_wrist_error_m": errors[-1] if errors else None,
        "max_robot_fridge_contact_pairs": max(contacts) if contacts else None,
        "final_robot_fridge_contact_pairs": contacts[-1] if contacts else None,
        "max_swept_robot_fridge_contact_pairs": swept_contacts,
        "body_qpos_shape": list(qpos.shape),
        "pregrasp_ticks": pregrasp_ticks,
        "planned_hinge_rad": hinge_rad,
        "final_arc_wrist_error_m": arc_errors[-1] if arc_errors else None,
        "reference": str(reference.resolve()),
        "video": str(video.resolve()),
        "failure_reason": "pregrasp_not_reached" if errors and errors[-1] >= .025 else None,
        "limitations": "Kinematic plan only; door angle is not set in physics by this planner",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g1-xml", type=Path, required=True)
    parser.add_argument("--revo2-mjcf-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--hinge-rad", type=float, default=0.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.g1_xml, args.revo2_mjcf_dir, args.manifest,
                         args.output, args.reference, args.video, args.iterations,
                         args.hinge_rad), indent=2))


if __name__ == "__main__":
    main()
