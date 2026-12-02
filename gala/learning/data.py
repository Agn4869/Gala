"""Explicit C225 and measured-observation dataset contract."""
from pathlib import Path
import numpy as np
import torch

OBS_DIM = 75
REFERENCE_DIM = 225


def load_dataset(path, supervised=False):
    with np.load(Path(path),allow_pickle=False) as data:
        ref = np.asarray(data["reference"],dtype=np.float32)
        obs = np.asarray(data["obs"],dtype=np.float32) if supervised else None
    if ref.ndim != 2 or ref.shape[1] != REFERENCE_DIM or not len(ref) or not np.isfinite(ref).all():
        raise ValueError("reference must be nonempty finite [N,225]")
    axes = ref.reshape(-1,5,5,9)[...,3:]
    x,z = axes[...,:3],axes[...,3:]
    if (np.max(np.abs(np.linalg.norm(x,axis=-1)-1)) > .002
        or np.max(np.abs(np.linalg.norm(z,axis=-1)-1)) > .002
        or np.max(np.abs(np.sum(x*z,axis=-1))) > .002):
        raise ValueError("invalid X/Z rotation columns")
    if supervised and (obs.shape != (len(ref),OBS_DIM) or not np.isfinite(obs).all()):
        raise ValueError("obs must be finite [N,75]")
    return torch.from_numpy(ref), None if obs is None else torch.from_numpy(obs)


def pack_observation(q,qd,omega_b,gravity_b,goal_xy_b,yaw_error,wrist_goal_b,phase,velocity_b):
    """75 floats, all spatial commands in current full pelvis frame.

    q: joint offsets from nominal in ONNX order. Phase 0 approach, 1 reach.
    yaw_error: wrapped target heading minus measured heading (radians).
    """
    if phase not in (0,1):
        raise ValueError("phase must be 0 or 1")
    arrays = [q,qd,omega_b,gravity_b,goal_xy_b,
              [np.sin(yaw_error),np.cos(yaw_error)],wrist_goal_b,[phase],velocity_b]
    sizes = (29,29,3,3,2,2,3,1,3)
    parts = [np.asarray(a,dtype=np.float32).reshape(-1) for a in arrays]
    if tuple(map(len,parts)) != sizes:
        raise ValueError("invalid observation component shapes")
    out = np.concatenate(parts)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite observation")
    return out
