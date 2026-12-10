"""MuJoCo FK to Gala's V2 C225 five-point reference representation.

Matches the root-relative position and X/Z rotation columns in the pinned
HoloMotion holoboxing/evaluation/runtime/representation.py::encode_c.
"""

import mujoco
import numpy as np


LINKS = ("pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link",
         "left_ankle_roll_link", "right_ankle_roll_link")


def _poses(model: mujoco.MjModel, data: mujoco.MjData, qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    ids = [model.body(name).id for name in LINKS]
    return data.xpos[ids].copy(), data.xmat[ids].reshape(5, 3, 3).copy()


def encode_ik_preview(model: mujoco.MjModel, current_qpos: np.ndarray,
                      future_qpos: np.ndarray) -> np.ndarray:
    """Encode five future FK frames; does not assert dynamic feasibility."""
    current_qpos = np.asarray(current_qpos, dtype=float)
    future_qpos = np.asarray(future_qpos, dtype=float)
    if current_qpos.shape != (model.nq,) or future_qpos.shape != (5, model.nq):
        raise ValueError("expected current (nq,) and five future (5,nq) configurations")
    if not np.isfinite(current_qpos).all() or not np.isfinite(future_qpos).all():
        raise ValueError("non-finite IK configuration")
    data = mujoco.MjData(model)
    current_p, current_r = _poses(model, data, current_qpos)
    inverse_root = current_r[0].T
    out = np.empty((5, 5, 9), dtype=np.float32)
    for frame, q in enumerate(future_qpos):
        p, r = _poses(model, data, q)
        out[frame, :, :3] = ((inverse_root @ (p - current_p[0]).T).T).astype(np.float32)
        relative_r = np.einsum("ij,njk->nik", inverse_root, r)
        out[frame, :, 3:6] = relative_r[:, :, 0]
        out[frame, :, 6:9] = relative_r[:, :, 2]
    return out.reshape(225)
