"""Export the G1 FK contract with the official MuJoCo Python model reader."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'learner/src')]


def export(path: Path) -> dict:
    import mujoco
    import numpy as np
    from instanttrack.kinematics_data import make_artifact, decode_artifact
    from instanttrack.robot import get_robot

    robot = get_robot('g1')
    model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    order = {name: i for i, name in enumerate(robot.joint_names)}
    bodies, parents, joints, axes, positions, quaternions = [], [], [], [], [], []
    mj_to_local = {}
    for body_id in range(1, model.nbody):
        name = model.body(body_id).name
        if model.body_jntnum[body_id] == 0:
            continue
        joint_id = model.body_jntadr[body_id]
        joint_type = model.jnt_type[joint_id]
        if joint_type == mujoco.mjtJoint.mjJNT_FREE:
            parent, joint = -1, -1
            if name != robot.tracked_bodies[0]:
                raise ValueError(f'Unexpected free body: {name}')
        elif joint_type == mujoco.mjtJoint.mjJNT_HINGE:
            joint_name = model.joint(joint_id).name
            if joint_name not in order:
                raise ValueError(f'Unmapped actuated joint: {joint_name}')
            parent_id = model.body_parentid[body_id]
            if parent_id not in mj_to_local:
                raise ValueError(f'Non-moving parent for {name}; export contract cannot represent it')
            parent, joint = mj_to_local[parent_id], order[joint_name]
        else:
            raise ValueError(f'Unsupported moving joint type on {name}: {joint_type}')
        mj_to_local[body_id] = len(bodies)
        bodies.append(name)
        parents.append(parent)
        joints.append(joint)
        axes.append(model.jnt_axis[joint_id].copy())
        positions.append(model.body_pos[body_id].copy())
        quaternions.append(model.body_quat[body_id].copy())

    lo, hi = np.zeros(robot.num_joints), np.zeros(robot.num_joints)
    seen = set()
    for jid in range(model.njnt):
        joint_type = model.jnt_type[jid]
        name = model.joint(jid).name
        if joint_type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        if name not in order:
            raise ValueError(f'Unexpected model joint: {name}')
        if name in seen:
            raise ValueError(f'Duplicate model joint: {name}')
        seen.add(name)
        if joint_type != mujoco.mjtJoint.mjJNT_HINGE or not model.jnt_limited[jid]:
            raise ValueError(f'G1 actuated joint must be limited hinge: {name}')
        lo[order[name]], hi[order[name]] = model.jnt_range[jid]
    if seen != set(robot.joint_names) or not set(robot.tracked_bodies).issubset(bodies):
        raise ValueError('MJCF joints or tracked bodies differ from G1 contract')
    values = (bodies, parents, joints, axes, positions, quaternions, lo, hi)
    artifact = make_artifact(robot, values, producer=f'mujoco-{mujoco.__version__}')
    decode_artifact(robot, artifact)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, indent=2) + '\n', encoding='utf-8')
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    from instanttrack.robot import get_robot

    robot = get_robot('g1')
    output = args.output or Path(robot.mjcf_path).with_suffix('.kinematics.json')
    artifact = export(output)
    print(json.dumps({'output': str(output), 'schema': artifact['schema'],
                      'producer': artifact['producer'], 'model_sha256': artifact['model_sha256'],
                      'bodies': len(artifact['body_names']), 'joints': len(artifact['joint_names'])}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
