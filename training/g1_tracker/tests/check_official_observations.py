"""Compare 18 official feature terms on paired CSV/NPZ. The nonzero-yaw trial reports the legacy mismatch."""

from pathlib import Path
from types import SimpleNamespace as NS
import logging, os, sys
import numpy as np, torch
from omegaconf import OmegaConf
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkout", type=Path, help="HoloMotion v1.4 source checkout")
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
up = args.checkout / "deployment/unitree_g1_ros2_29dof/src"
os.environ["INSTANTTRACK_DATA_DIR"] = str(root / "data")
sys.path[:0] = [str(up), str(root / "src"), str(root / "learner/src")]
from humanoid_policy.observation_evaluator import PolicyObservationEvaluator
from humanoid_policy.obs_builder.obs_builder import PolicyObsBuilder
from humanoid_policy.motion_clip_library import load_motion_clip, validate_loaded_motion_clip
from instanttrack.robot import get_robot
from instanttrack.motion import MotionLib
from instanttrack.kinematics import Kinematics
from instanttrack.rotations import quat_to_mat
from phyzoic_instanttrack.holomotion_v14 import JOINT_NAMES, HoloMotionMDP, official_order, robot_spec

torch.set_num_threads(1)
cfg = OmegaConf.load(root / "evaluation/config.yaml")
robot = robot_spec(get_robot("g1"))
kin = Kinematics(robot, "cpu", exported=True)
motion = MotionLib.from_dir(str(root / "evaluation/walk"), robot, kin, "cpu")
dq = torch.tensor(robot.default_joint_pos_list())
mdp = HoloMotionMDP(kin, motion, dq, 33, robot.sensing, joint_names=robot.joint_names)
off = dq[official_order(robot.joint_names)].numpy()
n = NS(
    real_dof_names=robot.joint_names,
    dof_names_ref_motion=list(cfg.robot.dof_names),
    velocity_dof_names_onnx=JOINT_NAMES,
    motion_dof_names_onnx=JOINT_NAMES,
    velocity_default_angles_onnx=off,
    motion_default_angles_onnx=off,
    n_fut_frames=10,
    num_actions=29,
    actions_dim=29,
    current_policy_mode="motion",
    reference_stream_active=False,
    motion_frame_idx=0,
    n_motion_frames=301,
    actions_onnx=None,
    root_body_idx=0,
    _vr_reference=None,
    _lowstate_msg=None,
    get_logger=lambda: logging.getLogger(),
    motion_config=cfg,
)
ev = PolicyObservationEvaluator(n)
ev.initialize_observation_state()
specs = ev._get_policy_atomic_obs_list(cfg)
builder = PolicyObsBuilder(JOINT_NAMES, off, ev, specs)
data = load_motion_clip(root / "evaluation/walk1_subject1_04s_10s.npz")
ev._offline_reference.set_clip(
    validate_loaded_motion_clip(data, expected_dof_count=29, expected_body_count=30)
)
print("terms", builder._term_entries, flush=True)
# Use exactly the same world orientation and motor/gyro readings on each side.
for yaw in [0.0, 0.7]:
    maxes = {}
    for i in [0, 1, 5, 25, 110, 289, 297, 299, 300]:
        n.motion_frame_idx = i
        f = torch.tensor([i])
        s = list(motion.ref_state(f))
        robot_quat = data["global_rotation_quat"][i, 0][[3, 0, 1, 2]]
        w, x, y, z = robot_quat
        c, t = np.cos(yaw / 2), np.sin(yaw / 2)
        qa = np.array([c * w - t * z, c * x - t * y, c * y + t * x, c * z + t * w], np.float32)
        s[1] = quat_to_mat(torch.from_numpy(qa)[None])
        s[4] = s[4] + 0.067
        s[5] = s[5] - 0.341
        a = torch.linspace(-0.8, 0.8, 29)[None]
        n.actions_onnx = a[:, mdp.order].numpy()[0]
        n._lowstate_msg = NS(
            imu_state=NS(quaternion=qa, gyroscope=(s[1][0].T @ s[3][0]).numpy()),
            motor_state=[NS(q=float(q), dq=float(v)) for q, v in zip(s[4][0], s[5][0])],
        )
        if i == 0:
            ev.begin_motion_yaw_alignment()
        actual = builder.build_policy_obs().copy()
        local = mdp.obs(tuple(s), a, None, f).numpy()[0]
        for name, lo, hi, _ in builder._obs_slices:
            err = np.max(np.abs(actual[lo:hi] - local[lo:hi]))
            maxes[name] = max(maxes.get(name, 0), float(err))
        if i == 0:
            print("entry", yaw, "official", actual[39:41], "train", local[39:41])
    print("yaw", yaw, "per_term_errors", maxes)
    if yaw == 0:
        assert max(maxes.values()) < 1e-5, maxes
