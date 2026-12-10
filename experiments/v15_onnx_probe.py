"""Verify official 1.5 ONNX and run one synthetic CPU tensor interface smoke."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(model_path: Path, manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = sha256(model_path)
    if digest != manifest["model_sha256"]:
        raise ValueError("official ONNX SHA256 mismatch")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    start = perf_counter()
    session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
    load_s = perf_counter() - start
    inputs = {item.name: item for item in session.get_inputs()}
    expected = {"proprio": [1, 65], "reference": [1, 177], "previous_action": [1, 29],
                "memory": manifest["memory_shape"], "step": [1]}
    if set(inputs) != set(expected) or any(inputs[name].shape != shape for name, shape in expected.items()):
        raise ValueError("unexpected official 1.5 ONNX input contract")
    synthetic = {name: np.zeros(shape, dtype=np.int64 if name == "step" else np.float32)
                 for name, shape in expected.items()}
    start = perf_counter()
    actions, memory, observation = session.run(None, synthetic)
    run_s = perf_counter() - start
    if actions.shape != (1, 29) or memory.shape != tuple(manifest["memory_shape"]) or observation.shape != (1, 383):
        raise ValueError("unexpected official 1.5 ONNX output contract")
    if not all(np.isfinite(a).all() for a in (actions, memory, observation)):
        raise FloatingPointError("non-finite model output")
    return {
        "kind": "synthetic_tensor_smoke_not_robot_control",
        "model_sha256": digest,
        "onnxruntime_version": ort.__version__,
        "provider": session.get_providers()[0],
        "inputs": {name: item.shape for name, item in inputs.items()},
        "outputs": {item.name: item.shape for item in session.get_outputs()},
        "session_load_s": load_s,
        "single_run_s": run_s,
        "actions_first_five": actions[0, :5].tolist(),
        "all_outputs_finite": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.model, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
