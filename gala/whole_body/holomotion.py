"""Thin construction boundary for the inspected HoloBoxing controller.

Importing Gala does not require CUDA or the external HoloMotion checkout.
This adapter is not a hardware driver or a gait generator.
"""
from pathlib import Path
from typing import Sequence

UPSTREAM_COMMIT = "ecbbf2d3cc1ceac9776416778658489907a73565"


def create_sim_controller(
    *,
    config_path: str | Path,
    onnx_path: str | Path,
    robot_file_path: str | Path,
    scene_joint_names: Sequence[str],
    cache_directory: str | Path,
    device: str = "cuda:0",
    batch_size: int = 1,
):
    """Build the upstream frozen controller in a configured GPU environment."""
    if not device.startswith("cuda"):
        raise ValueError("the inspected HoloBoxing lower requires CUDA")
    if batch_size < 1 or len(scene_joint_names) != 29 or len(set(scene_joint_names)) != 29:
        raise ValueError("expected positive batch size and 29 unique joint names")
    config = Path(config_path).resolve(strict=True)
    model = Path(onnx_path).resolve(strict=True)
    robot = Path(robot_file_path).resolve(strict=True)
    from holoboxing.training.envs.control import FrozenHoloMotionV2Controller
    from holoboxing.training.envs.onnx_lower import OnnxLower

    session = OnnxLower(model, batch_size, device, Path(cache_directory))
    return FrozenHoloMotionV2Controller(
        config_path=config,
        lower_session=session,
        robot_file_path=robot,
        batch_size=batch_size,
        scene_joint_names=scene_joint_names,
        device=device,
    )
