import pytest

from gala.whole_body.holomotion import create_sim_controller


def test_cpu_rejected_before_importing_upstream():
    with pytest.raises(ValueError, match="CUDA"):
        create_sim_controller(
            config_path="config.yaml", onnx_path="model.onnx",
            robot_file_path="robot.xml", scene_joint_names=[],
            cache_directory="cache", device="cpu",
        )
