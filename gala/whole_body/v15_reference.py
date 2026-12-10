"""Validated G1 qpos and HoloDeploy 1.5 reference packet layout.

The packet follows upstream hd-core/heft_reference.rs at a fixed revision.
This module is not the complete HoloDeploy controller/runtime.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


OFFSETS = (1, 6, 11, 16)
DT = 0.02


@dataclass(frozen=True)
class QposTrajectory:
    times_s: np.ndarray
    qpos: np.ndarray  # root xyz, root wxyz, then 29 body joint radians
    joint_names: tuple[str, ...]
    frame_id: str
    source: str


def load_v15_joint_names(manifest_path: Path) -> tuple[str, ...]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "holodeploy.supermimic_heft/1" or manifest.get("control_hz") != 50:
        raise ValueError("unexpected HoloMotion-1.5 manifest")
    names = tuple(manifest["joint_names"])
    if len(names) != 29 or len(set(names)) != 29:
        raise ValueError("expected 29 unique G1 body joint names")
    return names


def validate_for_v15(traj: QposTrajectory, manifest_path: Path) -> None:
    expected = load_v15_joint_names(manifest_path)
    if traj.joint_names != expected:
        raise ValueError("joint ordering differs from HoloMotion-1.5 manifest")
    if traj.frame_id != "world" or not traj.source:
        raise ValueError("explicit world frame and source required")
    q = np.asarray(traj.qpos)
    t = np.asarray(traj.times_s)
    if q.ndim != 2 or q.shape[1] != 36 or t.shape != (len(q),) or len(t) < 17:
        raise ValueError("need at least 17 timestamped G1 qpos rows of shape (36,)")
    if not np.isfinite(q).all() or not np.isfinite(t).all() or not np.all(np.diff(t) > 0):
        raise ValueError("qpos and timestamps must be finite and ordered")
    if not np.allclose(np.diff(t), DT, rtol=0, atol=1e-4):
        raise ValueError("reference must be sampled at 50 Hz before HoloDeploy")
    norms = np.linalg.norm(q[:, 3:7], axis=1)
    if not np.allclose(norms, 1.0, rtol=0, atol=1e-3):
        raise ValueError("root wxyz quaternion must be normalized")
    if np.any(np.sum(q[1:, 3:7] * q[:-1, 3:7], axis=1) < 0):
        raise ValueError("root quaternion signs must be continuous")


def future_qpos(traj: QposTrajectory, frame: int, manifest_path: Path) -> np.ndarray:
    """Inspect required future references; official HoloDeploy packs its own packet."""
    validate_for_v15(traj, manifest_path)
    if frame < 0 or frame + max(OFFSETS) >= len(traj.qpos):
        raise IndexError("incomplete 320 ms lookahead")
    return np.asarray(traj.qpos)[[frame + offset for offset in OFFSETS]].copy()


def _quat_matrix(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def pack_reference(traj: QposTrajectory, frame: int, manifest_path: Path) -> np.ndarray:
    """Pack current root rotation and four 42-D lookahead records."""
    future = future_qpos(traj, frame, manifest_path)
    current = np.asarray(traj.qpos)[frame]
    rotation = _quat_matrix(current[3:7])
    packet = list(rotation.ravel())
    for target in future:
        delta = rotation.T @ (target[:3] - current[:3])
        packet.extend(delta)
        packet.extend(_quat_matrix(target[3:7]).ravel())
        packet.extend(target[7:36])
        packet.append(target[2])
    result = np.asarray(packet, dtype=np.float32)
    if result.shape != (177,) or not np.isfinite(result).all():
        raise ValueError("invalid HoloMotion-1.5 reference packet")
    return result
