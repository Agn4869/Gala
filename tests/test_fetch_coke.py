"""Task monitor requires measured contact, movement and stable hold."""

import pytest
import json
from pathlib import Path

np = pytest.importorskip("numpy")

from gala.task_manager.fetch_coke import FetchCokeMonitor, Stage, TaskObservation, parse_fetch_coke_instruction
from gala.whole_body.v15_reference import QposTrajectory, future_qpos, pack_reference
from gala.perception.loft_geometry import LoftGeometry


def test_instruction_and_unmet_task():
    assert parse_fetch_coke_instruction("打开冰箱，拿出可乐") is Stage.OBSERVE_FRIDGE
    with pytest.raises(ValueError):
        parse_fetch_coke_instruction("打开窗户")
    monitor = FetchCokeMonitor()
    assert monitor.update(TaskObservation(time_s=0)).stage is Stage.OBSERVE_FRIDGE
    assert monitor.update(TaskObservation(time_s=0.1, fridge_visible=True)).stage is Stage.WALK_TO_FRIDGE
    assert monitor.update(TaskObservation(time_s=0.2, door_angle_rad=1.2)).stage is Stage.WALK_TO_FRIDGE


def test_timeout_and_fall():
    monitor = FetchCokeMonitor()
    assert monitor.update(TaskObservation(time_s=21)).failure_reason == "stage_timeout"
    monitor = FetchCokeMonitor()
    assert monitor.update(TaskObservation(time_s=0.1, robot_upright=False)).failure_reason == "robot_fell"


def test_completion_requires_measured_contact_extraction_and_hold():
    monitor = FetchCokeMonitor()
    observations = [
        TaskObservation(0.1, fridge_visible=True),
        TaskObservation(0.2, at_standoff=True),
        TaskObservation(0.3, handle_reached=True),
        TaskObservation(0.4, handle_contact=True, door_angle_rad=1.1),
        TaskObservation(0.5, coke_visible=True),
        TaskObservation(0.6, coke_reached=True),
    ]
    for obs in observations:
        monitor.update(obs)
    assert monitor.stage is Stage.GRASP_COKE
    assert monitor.update(TaskObservation(0.7, coke_contact=True)).stage is Stage.GRASP_COKE
    assert monitor.update(TaskObservation(0.8, coke_contact=True, coke_off_shelf=True)).stage is Stage.EXTRACT_AND_RETREAT
    assert monitor.update(TaskObservation(0.9, coke_contact=True, coke_off_shelf=True,
                                          coke_outside_fridge=True, stable_hold_s=1.9)).stage is Stage.EXTRACT_AND_RETREAT
    assert monitor.update(TaskObservation(1.0, coke_contact=True, coke_off_shelf=True,
                                          coke_outside_fridge=True, stable_hold_s=2.0)).stage is Stage.COMPLETE


def test_v15_gate_rejects_node_pose_and_wrong_joint_order(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    names = tuple(f"joint_{i}" for i in range(29))
    manifest.write_text(json.dumps({"schema": "holodeploy.supermimic_heft/1",
                                    "control_hz": 50, "joint_names": names}), encoding="utf-8")
    qpos = np.zeros((17, 36))
    qpos[:, 3] = 1
    traj = QposTrajectory(np.arange(17) * 0.02, qpos, names, "world", "unit-test")
    assert future_qpos(traj, 0, manifest).shape == (4, 36)
    packet = pack_reference(traj, 0, manifest)
    assert packet.shape == (177,)
    assert np.allclose(packet[:9], np.eye(3).ravel())
    assert np.allclose(packet[9:12], 0)
    assert np.allclose(packet[9 + 42 * 3 + 3:9 + 42 * 3 + 12], np.eye(3).ravel())
    with pytest.raises(ValueError, match="shape"):
        future_qpos(QposTrajectory(traj.times_s, np.zeros((17, 5, 7)), names,
                                   "world", "node-poses"), 0, manifest)
    with pytest.raises(ValueError, match="ordering"):
        future_qpos(QposTrajectory(traj.times_s, qpos, names[::-1], "world", "unit-test"), 0, manifest)


def test_loft_requires_metric_calibration():
    geometry = LoftGeometry(np.eye(4)[None], np.eye(3)[None], np.ones((1, 2, 2)))
    geometry.validate()
    with pytest.raises(ValueError, match="unknown clip scale"):
        geometry.metric_depth()
    assert np.allclose(LoftGeometry(geometry.camera_poses_c2w, geometry.intrinsics,
                                   geometry.depth, 0.5).metric_depth(), 0.5)


def test_fk_preview_contract_with_tiny_plant():
    mujoco = pytest.importorskip("mujoco")
    from gala.whole_body.ik_fivepoint import encode_ik_preview

    xml = '''<mujoco><worldbody><body name="pelvis" pos="0 0 1">
    <freejoint/><geom type="sphere" size="0.01" mass="1"/>
    <body name="left_wrist_yaw_link" pos="0 0.2 0"><geom type="sphere" size="0.01" mass="0.01"/></body>
    <body name="right_wrist_yaw_link" pos="0 -0.2 0"><geom type="sphere" size="0.01" mass="0.01"/></body>
    <body name="left_ankle_roll_link" pos="0 0.1 -0.8"><geom type="sphere" size="0.01" mass="0.01"/></body>
    <body name="right_ankle_roll_link" pos="0 -0.1 -0.8"><geom type="sphere" size="0.01" mass="0.01"/></body>
    </body></worldbody></mujoco>'''
    model = mujoco.MjModel.from_xml_string(xml)
    q = model.qpos0.copy()
    encoded = encode_ik_preview(model, q, np.repeat(q[None], 5, axis=0)).reshape(5, 5, 9)
    assert np.isfinite(encoded).all()
    assert np.allclose(encoded[:, 0, :3], 0)
    assert np.allclose(encoded[:, 0, 3:6], [1, 0, 0])
    assert np.allclose(encoded[:, 0, 6:9], [0, 0, 1])
