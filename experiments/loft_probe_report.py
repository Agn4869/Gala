"""Offline LoFT vs MuJoCo geometry diagnostic; GT scale is evaluation-only."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from gala.perception.loft_geometry import LoftGeometry


def run(loft_npz: Path, truth_npz: Path) -> dict:
    geometry = LoftGeometry.from_npz(loft_npz)
    with np.load(loft_npz, allow_pickle=False) as output:
        confidence = output["depth_conf"]
        point_count = len(output["point_cloud_points"])
    with np.load(truth_npz, allow_pickle=False) as truth:
        gt_positions = truth["camera_positions_m"]
        gt_depth = truth["depth_m"]
    predicted_positions = geometry.camera_poses_c2w[:, :3, 3]
    if len(predicted_positions) != len(gt_positions):
        raise ValueError("frame counts differ")
    pairs = list(combinations(range(len(gt_positions)), 2))
    measured = np.array([np.linalg.norm(gt_positions[i] - gt_positions[j]) for i, j in pairs])
    predicted = np.array([np.linalg.norm(predicted_positions[i] - predicted_positions[j])
                          for i, j in pairs])
    scale = float(np.dot(measured, predicted) / np.dot(predicted, predicted))
    metric_depth = LoftGeometry(geometry.camera_poses_c2w, geometry.intrinsics,
                                geometry.depth, scale).metric_depth()
    height, width = metric_depth.shape[1:]
    aligned_truth = np.stack([np.asarray(Image.fromarray(frame).resize((width, height), Image.Resampling.BILINEAR))
                              for frame in gt_depth])
    valid = np.isfinite(aligned_truth) & (aligned_truth > 0.1) & (aligned_truth < 20)
    depth_error = np.abs(metric_depth[valid] - aligned_truth[valid])
    return {
        "kind": "offline_gt_calibrated_diagnostic_not_online_perception",
        "frames": len(metric_depth),
        "loft_depth_shape": list(geometry.depth.shape),
        "loft_camera_poses_shape": list(geometry.camera_poses_c2w.shape),
        "point_cloud_points": point_count,
        "gt_pairwise_camera_distances_m": measured.tolist(),
        "loft_pairwise_camera_distances_unscaled": predicted.tolist(),
        "gt_fitted_scale_m_per_loft_unit": scale,
        "camera_pairwise_distance_rmse_m": float(np.sqrt(np.mean((scale * predicted - measured) ** 2))),
        "depth_eval_pixels": int(valid.sum()),
        "depth_mae_m_after_gt_scale_and_approx_resize": float(depth_error.mean()),
        "depth_median_ae_m_after_gt_scale_and_approx_resize": float(np.median(depth_error)),
        "depth_confidence_p10_p50_p90": np.percentile(confidence, [10, 50, 90]).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loft-npz", type=Path, required=True)
    parser.add_argument("--truth-npz", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.loft_npz, args.truth_npz)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
