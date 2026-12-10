"""CPU-only G1/fridge contact probe; does not execute a Fetch a Coke policy."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from gala.simulation.fetch_coke_scene import compose_xml
from gala.simulation.fetch_coke_observer import GroundTruthObserver
from gala.task_manager.fetch_coke import FetchCokeMonitor


def probe_xml(g1_xml: Path, revo2_mjcf_dir: Path | None = None) -> str:
    root = ET.fromstring(compose_xml(g1_xml, revo2_mjcf_dir=revo2_mjcf_dir))
    world = root.find("worldbody")
    ball = ET.SubElement(world, "body", name="diagnostic_pusher", pos="1.30 0.24 0.94")
    ET.SubElement(ball, "freejoint", name="diagnostic_pusher_freejoint")
    ET.SubElement(ball, "geom", name="diagnostic_pusher_geom", type="sphere",
                  size="0.045", mass="1.5", rgba="0.1 0.7 0.9 1")
    for key in root.findall("./keyframe/key"):
        key.set("qpos", key.get("qpos") + " 1.30 0.24 0.94 1 0 0 0")
    return ET.tostring(root, encoding="unicode")


def run(g1_xml: Path, duration_s: float = 1.0,
        revo2_mjcf_dir: Path | None = None) -> dict:
    model = mujoco.MjModel.from_xml_string(probe_xml(g1_xml, revo2_mjcf_dir))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    door_joint = model.joint("fridge_door_hinge")
    can_joint = model.joint("coke_freejoint")
    ball_joint = model.joint("diagnostic_pusher_freejoint")
    data.qvel[ball_joint.dofadr[0]] = -3.0
    # A release height at reset tests the can as an unconstrained body.
    data.qpos[can_joint.qposadr[0] + 2] += 0.12
    mujoco.mj_forward(model, data)
    initial_can_z = float(data.xpos[model.body("coke_can").id, 2])
    initial_door = float(data.qpos[door_joint.qposadr[0]])
    max_door = initial_door
    ball_door_contacts = 0
    can_shelf_contacts = 0
    ball_id = model.geom("diagnostic_pusher_geom").id
    door_ids = {model.geom("fridge_door_panel").id, model.geom("fridge_handle").id}
    can_id = model.geom("coke_can_geom").id
    shelf_id = model.geom("fridge_shelf").id
    pelvis_z_min = float("inf")
    observer = GroundTruthObserver(model)
    monitor = FetchCokeMonitor()
    monitor.update(observer.observe(data))
    steps = round(duration_s / model.opt.timestep)
    for _ in range(steps):
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all():
            raise FloatingPointError("non-finite physical state")
        max_door = max(max_door, float(data.qpos[door_joint.qposadr[0]]))
        pelvis_z_min = min(pelvis_z_min, float(data.xpos[model.body("pelvis").id, 2]))
        feedback = monitor.update(observer.observe(data))
        for contact in data.contact:
            pair = {contact.geom1, contact.geom2}
            ball_door_contacts += int(ball_id in pair and bool(pair & door_ids))
            can_shelf_contacts += int(pair == {can_id, shelf_id})
    final_can_z = float(data.xpos[model.body("coke_can").id, 2])
    return {
        "kind": "contact_diagnostic_only",
        "source_g1_xml": str(g1_xml.resolve()),
        "revo2_mjcf_dir": str(revo2_mjcf_dir.resolve()) if revo2_mjcf_dir else None,
        "mujoco_version": mujoco.__version__,
        "duration_s": round(steps * model.opt.timestep, 6),
        "robot_actuators": model.nu,
        "door_joint_type": "hinge" if door_joint.type == mujoco.mjtJoint.mjJNT_HINGE else str(door_joint.type),
        "door_actuated": bool(door_joint.id in model.actuator_trnid[:, 0]),
        "can_joint_type": "free" if can_joint.type == mujoco.mjtJoint.mjJNT_FREE else str(can_joint.type),
        "ball_door_contact_samples": ball_door_contacts,
        "can_shelf_contact_samples": can_shelf_contacts,
        "door_initial_rad": initial_door,
        "door_max_rad": max_door,
        "can_initial_z_m": initial_can_z,
        "can_final_z_m": final_can_z,
        "pelvis_min_z_m": pelvis_z_min,
        "task_stage_after_diagnostic": feedback.stage.value,
        "task_status_after_diagnostic": feedback.status,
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
