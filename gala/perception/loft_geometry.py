"""Read official LoFT geometry without silently treating its scale as metres.

LoFT supplies geometry, not fridge/can semantic labels or hinge parameters.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class LoftGeometry:
    camera_poses_c2w: np.ndarray
    intrinsics: np.ndarray
    depth: np.ndarray
    scale_m_per_unit: float | None = None

    @classmethod
    def from_npz(cls, path: Path, scale_m_per_unit: float | None = None) -> "LoftGeometry":
        with np.load(path, allow_pickle=False) as output:
            geometry = cls(np.asarray(output["camera_poses"]),
                           np.asarray(output["intrinsics"]),
                           np.asarray(output["depth"]), scale_m_per_unit)
        geometry.validate()
        return geometry

    def validate(self) -> None:
        poses, intrinsics, depth = self.camera_poses_c2w, self.intrinsics, self.depth
        if depth.ndim != 3 or poses.shape != (len(depth), 4, 4) or intrinsics.shape != (len(depth), 3, 3):
            raise ValueError("LoFT output has inconsistent camera/depth shapes")
        if not (np.isfinite(depth).all() and np.isfinite(poses).all() and np.isfinite(intrinsics).all()):
            raise ValueError("LoFT geometry has non-finite values")
        if self.scale_m_per_unit is not None and (
            not np.isfinite(self.scale_m_per_unit) or self.scale_m_per_unit <= 0
        ):
            raise ValueError("metric scale must be finite and positive")

    def metric_depth(self) -> np.ndarray:
        if self.scale_m_per_unit is None:
            raise ValueError("LoFT depth has unknown clip scale; calibrate before metric use")
        return self.depth * self.scale_m_per_unit
