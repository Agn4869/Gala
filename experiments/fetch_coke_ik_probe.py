"""Headless Mink reach-to-handle feasibility check; no physical execution."""

import argparse
import json
from pathlib import Path

import mink
import mujoco
import numpy as np

from gala.simulation.fetch_coke_scene import load_model
from gala.whole_body.ik_fivepoint import encode_ik_preview


def run(g1_xml: Path, base_x_m: float = 0.35, iterations: int = 150,
        revo2_mjcf_dir: Path | None = None) -> dict:
    # Solve on G1 alone: fridge hinge/can freejoint cannot be moved by the IK QP.
    robot_model = mujoco.MjModel.from_xml_path(str(g1_xml))
    scene_model = load_model(g1_xml, revo2_mjcf_dir=revo2_mjcf_dir)
    scene_data = mujoco.MjData(scene_model)
    mujoco.mj_resetDataKeyframe(scene_model, scene_data, 0)
    mujoco.mj_forward(scene_model, scene_data)
    handle = scene_data.geom_xpos[scene_model.geom("fridge_handle").id].copy()

    config = mink.Configuration(robot_model)
    config.update_from_keyframe("stand")
    q = config.data.qpos.copy()
    q[0] = base_x_m  # fixed diagnostic initial placement, not a simulated step
    config.update(q)
    tasks = []
    for name in ("left_ankle_roll_link", "right_ankle_roll_link", "pelvis"):
        task = mink.FrameTask(name, "body", position_cost=10.0, orientation_cost=5.0)
        task.set_target_from_configuration(config)
        tasks.append(task)
    posture = mink.PostureTask(robot_model, cost=0.1)
    posture.set_target_from_configuration(config)
    tasks.append(posture)
    wrist = mink.FrameTask("right_wrist_yaw_link", "body", position_cost=20.0,
                           orientation_cost=0.0)
    wrist.set_target(mink.SE3.from_translation(handle))
    tasks.append(wrist)
    initial_wrist = config.data.xpos[robot_model.body("right_wrist_yaw_link").id].copy()
    initial_qpos = config.data.qpos.copy()
    for _ in range(iterations):
        velocity = mink.solve_ik(config, tasks, 0.02, "daqp", damping=0.1,
                                 limits=[mink.ConfigurationLimit(robot_model)])
        config.integrate_inplace(velocity, 0.02)
    final_wrist = config.data.xpos[robot_model.body("right_wrist_yaw_link").id].copy()
    config.check_limits()
    # This is an FK/interface preview only. The IK result contains contacts.
    preview_qpos = np.stack([initial_qpos + alpha * (config.data.qpos - initial_qpos)
                             for alpha in np.linspace(0.2, 1.0, 5)])
    c225 = encode_ik_preview(robot_model, initial_qpos, preview_qpos)

    # Check the kinematic candidate in the combined scene, without integrating it.
    scene_q = scene_data.qpos.copy()
    scene_q[:robot_model.nq] = config.data.qpos
    scene_data.qpos[:] = scene_q
    mujoco.mj_forward(scene_model, scene_data)
    fridge_bodies = {scene_model.body(name).id for name in ("fridge_cabinet", "fridge_door")}
    first_fridge_body = scene_model.body("fridge_cabinet").id
    robot_fridge_contacts = []
    for contact in scene_data.contact:
        bodies = {scene_model.geom_bodyid[contact.geom1], scene_model.geom_bodyid[contact.geom2]}
        if bool(bodies & fridge_bodies) and any(0 < b < first_fridge_body for b in bodies):
            robot_geom = next(g for g in (contact.geom1, contact.geom2)
                              if 0 < scene_model.geom_bodyid[g] < first_fridge_body)
            fridge_geom = contact.geom2 if robot_geom == contact.geom1 else contact.geom1
            robot_fridge_contacts.append({
                "robot_body": scene_model.body(scene_model.geom_bodyid[robot_geom]).name,
                "fridge_geom": scene_model.geom(fridge_geom).name,
                "distance_m": float(contact.dist),
            })
    return {
        "kind": "kinematic_ik_only",
        "mink_source": mink.__file__,
        "iterations": iterations,
        "base_x_m": base_x_m,
        "handle_world_m": handle.tolist(),
        "initial_wrist_error_m": float(np.linalg.norm(initial_wrist - handle)),
        "final_wrist_error_m": float(np.linalg.norm(final_wrist - handle)),
        "robot_fridge_contact_pairs_at_final_pose": len(robot_fridge_contacts),
        "robot_fridge_contacts": robot_fridge_contacts[:20],
        "robot_qpos_n": robot_model.nq,
        "scene_qpos_n": scene_model.nq,
        "v2_fivepoint_preview_shape": list(c225.shape),
        "v2_fivepoint_preview_finite": bool(np.isfinite(c225).all()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g1-xml", type=Path, required=True)
    parser.add_argument("--revo2-mjcf-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.g1_xml, revo2_mjcf_dir=args.revo2_mjcf_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
