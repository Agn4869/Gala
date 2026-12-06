"""Versioned, simulator-independent G1 forward-kinematics data contract."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = 1
CONVENTION = 'parent-local metres/wxyz; joint-local unit axis; radians'
FIELDS = ('body_names', 'parent', 'joint_idx', 'axes', 'offset_m', 'offset_wxyz', 'q_lo_rad', 'q_hi_rad')


def artifact_path(robot):
    return Path(robot.mjcf_path).with_suffix('.kinematics.json')


def model_sha256(robot):
    return hashlib.sha256(Path(robot.mjcf_path).read_bytes()).hexdigest()


def make_artifact(robot, values, *, producer):
    return dict(schema=SCHEMA, convention=CONVENTION, producer=producer,
                model_sha256=model_sha256(robot), robot=robot.name,
                joint_names=list(robot.joint_names),
                **{key: np.asarray(value).tolist() for key, value in zip(FIELDS, values, strict=True)})


def decode_artifact(robot, data):
    if (data['schema'], data['convention']) != (SCHEMA, CONVENTION):
        raise ValueError('Unsupported kinematics artifact format or coordinate convention')
    if data['robot'] != robot.name or data['joint_names'] != list(robot.joint_names):
        raise ValueError('Kinematics artifact robot or joint order mismatch')
    if data['model_sha256'] != model_sha256(robot):
        raise ValueError('Kinematics artifact is stale: the source MJCF has changed')
    bodies, parents, joints = (data[key] for key in FIELDS[:3])
    n, j = len(bodies), len(robot.joint_names)
    if (n != j + 1 or any(not isinstance(name, str) or not name for name in bodies)
            or len(set(bodies)) != n or not set(robot.tracked_bodies).issubset(bodies)
            or bodies[0] != robot.tracked_bodies[0]):
        raise ValueError('Invalid kinematics body names or root')
    if (len(parents) != n or len(joints) != n or parents[0] != -1 or joints[0] != -1
            or any(type(p) is not int or not 0 <= p < i for i, p in enumerate(parents[1:], 1))
            or any(type(k) is not int for k in joints) or sorted(joints[1:]) != list(range(j))):
        raise ValueError('Invalid kinematics parent tree or joint indices')
    arrays = []
    for key, shape in zip(FIELDS[3:], ((n, 3), (n, 3), (n, 4), (j,), (j,)), strict=True):
        value = np.asarray(data[key], dtype=np.float64)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f'Invalid kinematics field: {key}')
        arrays.append(value)
    axes, _, quat, lo, hi = arrays
    if (not np.allclose(np.linalg.norm(axes[1:], axis=1), 1, atol=1e-6, rtol=0)
            or not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-6, rtol=0)
            or np.any(lo >= hi)):
        raise ValueError('Invalid kinematics axes, quaternions or joint limits')
    return (bodies, [int(v) for v in parents], [int(v) for v in joints],
            *[value.astype(np.float64) for value in arrays])


def load_artifact(robot):
    path = artifact_path(robot)
    try:
        return decode_artifact(robot, json.loads(path.read_text(encoding='utf-8')))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f'{path}: {exc}. Regenerate with scripts/export_g1_kinematics.py.') from exc
