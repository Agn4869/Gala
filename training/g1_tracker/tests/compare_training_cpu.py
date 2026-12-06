"""Record deterministic learner outputs, pre-clip gradients and optimizer state on CPU."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy
import sys
import tempfile
from types import ModuleType
from unittest.mock import patch

import torch
from test_joint_attention import ROOT, ReferenceTransitions


def tensor_digest(value) -> str:
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            digest.update(str((tuple(item.shape), item.dtype)).encode())
            digest.update(item.detach().contiguous().numpy().tobytes())
        elif isinstance(item, dict):
            for key, element in item.items():
                digest.update(repr(key).encode())
                visit(element)
        elif isinstance(item, (list, tuple)):
            for element in item:
                visit(element)
        else:
            digest.update(repr(item).encode())

    visit(value)
    return digest.hexdigest()


def measure(actor: str, microbatch: int, directory: Path) -> dict:
    # The fixture provides transitions only. World model, FK, replay, BPTT,
    # optimizer, EMA and checkpoint serialization use the production learner.
    flags = [
        "train",
        "--sim_backend",
        "phyzoic",
        "--policy_profile",
        "holomotion-v1.4.0",
        "--device",
        "cpu",
        "--amp",
        "none",
        "--no_compile",
        "--no_sync",
        "--fk_layered",
        "--fused_rot",
        "--contact_reward",
        ".25",
        "--num_envs",
        "3",
        "--pi_batch",
        "5",
        "--pi_microbatch",
        str(microbatch),
        "--horizon",
        "32",
        "--wm_batch",
        "8",
        "--wm_hidden",
        "32,32",
        "--enc_hidden",
        "32,32",
        "--dec_hidden",
        "32,32",
        "--wm_batches",
        "1",
        "--warmup_steps",
        "40",
        "--buffer_steps",
        "40",
        "--iterations",
        "2",
        "--wm_only_iters",
        "0",
        "--log_every",
        "1",
        "--seed",
        "7",
        "--ref_residual",
        "1",
        "--pi_ema",
        ".995",
        "--critic_epochs",
        "1",
        "--critic_minibatches",
        "2",
        "--motion_dir",
        str(ROOT / "evaluation/walk"),
        "--log_dir",
        str(directory),
    ]
    if actor != "mlp":
        flags.append("--holomotion_" + actor)
    gradients = []
    clip = torch.nn.utils.clip_grad_norm_

    def record_then_clip(parameters, *args, **kwargs):
        parameters = list(parameters)
        gradients.append(tensor_digest([p.grad for p in parameters]))
        return clip(parameters, *args, **kwargs)

    with patch.object(sys, "argv", flags), patch.object(torch.nn.utils, "clip_grad_norm_", record_then_clip):
        runpy.run_module("instanttrack.train", run_name="__main__")
    checkpoint = torch.load(directory / "last.pt", weights_only=True, map_location="cpu")
    with (directory / "train_log.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    return dict(
        state={
            k: tensor_digest(checkpoint[k])
            for k in ("wm", "pi", "pi_live", "critic", "opt_pi", "opt_wm", "opt_v")
        },
        gradients_before_clip=gradients,
        scalars=[{k: v for k, v in row.items() if k not in ("wall_h", "it_per_s")} for row in rows],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    backend = ModuleType("phyzoic_instanttrack.env")
    backend.TrackingSim = ReferenceTransitions
    backend.PHYSICS_DT = 0.005
    backend.make_sim = lambda robot: None
    sys.modules[backend.__name__] = backend
    with tempfile.TemporaryDirectory() as temporary:
        results = {
            f"{actor}-{chunk}": measure(actor, chunk, Path(temporary) / f"{actor}-{chunk}")
            for actor, chunk in [("temporal", 2), ("joint", 2), ("joint", 5), ("mlp", 5)]
        }
    if args.write:
        args.write.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.compare:
        expected = json.loads(args.compare.read_text(encoding="utf-8"))
        for name, values in results.items():
            for field, value in values.items():
                if value != expected[name][field]:
                    raise AssertionError(f"{name}: different {field}")
        print("Four CPU configurations exactly match the recorded baseline.")


if __name__ == "__main__":
    main()
