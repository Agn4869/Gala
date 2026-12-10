"""CPU-only physical joint probe for externally generated BrainCo Revo2 MJCF."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from gala.simulation.fetch_coke_scene import load_model


def run(g1_xml: Path, revo2_mjcf_dir: Path, duration_s: float = 0.25) -> dict:
    model = load_model(g1_xml, revo2_mjcf_dir=revo2_mjcf_dir)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    robot_contacts = []
    for contact in data.contact:
        bodies = [model.body(model.geom_bodyid[g]).name
                  for g in (contact.geom1, contact.geom2)]
        if any("hand_" in body or "_thumb_" in body or "_index_" in body
               or "_middle_" in body or "_ring_" in body or "_pinky_" in body
               for body in bodies):
            robot_contacts.append({"bodies": bodies, "penetration_m": max(0.0, -contact.dist)})
    # Hold the starting G1 posture; ask two finger motors to flex. This tests
    # actuators and coupling only, without a grasp policy or object motion.
    for i in range(model.nu):
        joint_id = int(model.actuator_trnid[i, 0])
        if joint_id >= 0:
            pos = float(data.qpos[model.jnt_qposadr[joint_id]])
            data.ctrl[i] = np.clip(pos, *model.actuator_ctrlrange[i])
    data.ctrl[model.actuator("right_index_proximal_joint").id] = 0.6
    data.ctrl[model.actuator("right_thumb_proximal_joint").id] = 0.5
    for _ in range(round(duration_s / model.opt.timestep)):
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all():
            raise FloatingPointError("non-finite Revo2 physical state")
    q = lambda name: float(data.qpos[model.joint(name).qposadr[0]])
    index = q("right_index_proximal_joint")
    index_distal = q("right_index_distal_joint")
    thumb = q("right_thumb_proximal_joint")
    thumb_distal = q("right_thumb_distal_joint")
    hand_actuators = sum(model.actuator(i).name.startswith(("left_", "right_"))
                         and any(f"_{finger}_" in model.actuator(i).name
                                 for finger in ("thumb", "index", "middle", "ring", "pinky"))
                         for i in range(model.nu))
    return {
        "kind": "revo2_joint_diagnostic_only",
        "g1_xml": str(g1_xml.resolve()),
        "revo2_mjcf_dir": str(revo2_mjcf_dir.resolve()),
        "mujoco_version": mujoco.__version__,
        "duration_s": round(data.time, 6),
        "nq": model.nq,
        "body_actuators": model.nu - hand_actuators,
        "hand_actuators": hand_actuators,
        "hand_mimic_constraints": model.neq,
        "initial_hand_contacts": robot_contacts,
        "right_index_proximal_rad": index,
        "right_index_distal_rad": index_distal,
        "right_index_mimic_error_rad": index_distal - 1.155 * index,
        "right_thumb_proximal_rad": thumb,
        "right_thumb_distal_rad": thumb_distal,
        "right_thumb_mimic_error_rad": thumb_distal - thumb,
        "pelvis_final_z_m": float(data.xpos[model.body("pelvis").id, 2]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g1-xml", type=Path, required=True)
    parser.add_argument("--revo2-mjcf-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.g1_xml, args.revo2_mjcf_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
