"""Offline v1.4 policy runtime test with synthetic observations and no ROS node."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("holomotion", type=Path, help="patched official checkout")
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.holomotion / "deployment/unitree_g1_ros2_29dof/src"))
    from humanoid_policy.onnx_policy import read_onnx_metadata
    from humanoid_policy.policy_runtime import PolicyRuntime

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(args.model), sess_options=options, providers=["CPUExecutionProvider"])
    port = SimpleNamespace(motion_policy_session=session, motion_input_name="obs",
                           motion_output_name="actions", use_kv_cache=False)
    runtime = PolicyRuntime(port)
    runtime.configure_motion_history(session)
    if runtime.motion_history is None:
        raise ValueError("Expected a Joint Attention motion model")
    runtime.state.current_policy_mode = "motion"
    metadata = read_onnx_metadata(str(args.model))
    # Use a non-identity fixture to detect applying the scale or permutation twice.
    permutation = np.random.default_rng(17).permutation(29)
    scale = metadata["action_scale"]
    default = metadata["default_joint_pos"]
    rng = np.random.default_rng(42)
    sample = np.empty((1, 604), np.float32)
    for length in (14, 1, 12):
        runtime.reset_counters()
        frames = []
        for _ in range(length):
            sample[:] = rng.normal(size=sample.shape)
            frames.append(sample.copy())
            raw = runtime._run_current_policy(sample)[0]
            expected_window = ([frames[0]] * 9 + frames)[-10:]
            expected = session.run(["actions"], {"obs": np.stack(expected_window, axis=1)})[0]
            np.testing.assert_allclose(raw, expected, atol=1e-6, rtol=1e-6)
            target = runtime.apply_policy_output(raw, action_scale=scale, default_angles=default,
                                                 onnx_to_real=permutation, is_motion=True)
            np.testing.assert_allclose(target, (expected[0] * scale + default)[permutation],
                                       atol=1e-6, rtol=1e-6)
    print("Passed 27 offline policy calls, including reset and joint target mapping.")


if __name__ == "__main__":
    main()
