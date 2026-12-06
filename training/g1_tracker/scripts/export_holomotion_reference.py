"""Export a 50 Hz G1 InstantTrack CSV clip for HoloMotion v1.4.0 simulation."""

import argparse
from dataclasses import replace
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'learner/src'))

from instanttrack.kinematics import Kinematics
from instanttrack.motion import MotionLib
from instanttrack.robot import get_robot
from instanttrack.rotations import mat_to_quat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip', type=Path)
    parser.add_argument('holomotion_config', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.suffix != '.npz' or args.output.exists():
        parser.error('Choose a new .npz output path.')
    cfg = yaml.safe_load(args.holomotion_config.read_text(encoding='utf-8'))
    if cfg['obs']['target_fps'] != 50:
        parser.error('The reference must use the 50 Hz HoloMotion tracking configuration.')
    robot = get_robot('g1')
    joints = cfg['robot']['dof_names']
    bodies = cfg['robot']['body_names']
    if len(joints) != robot.num_joints or set(joints) != set(robot.joint_names) or bodies[0] != 'pelvis':
        parser.error('Expected the published G1 joint set and pelvis root.')
    order = [robot.joint_names.index(name) for name in joints]
    assets = ROOT / 'data/g1_description'
    # The Windows MuJoCo XML loader needs an ASCII filesystem path.
    with TemporaryDirectory(prefix='holomotion-reference-') as temporary:
        base = Path(temporary)
        shutil.copytree(assets, base / 'g1_description')
        robot = replace(robot, mjcf_path=str(base / 'g1_description/g1_29dof.xml'), tracked_bodies=tuple(bodies))
        torch.set_num_threads(1)
        motion = MotionLib([str(args.clip)], Kinematics(robot, 'cpu'), 'cpu', robot.load_motion)
    arrays = {
        'ref_dof_pos': motion.q[:, order],
        'ref_dof_vel': motion.qd[:, order],
        'ref_global_translation': motion.body_p,
        'ref_global_rotation_quat': mat_to_quat(motion.body_R)[..., [1, 2, 3, 0]],
        'ref_global_velocity': motion.body_v,
        'ref_global_angular_velocity': motion.body_w,
    }
    if not all(torch.isfinite(value).all() for value in arrays.values()):
        raise ValueError('The resampled reference contains non-finite values.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as stream:
        np.savez_compressed(stream, **{key: value.numpy() for key, value in arrays.items()})
    print(f'{args.output}: {motion.num_frames} frames at 50 Hz')


if __name__ == '__main__':
    main()
