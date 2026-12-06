"""Export a trusted local HoloMotion-profile checkpoint and verify CPU ONNX parity."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'learner/src'),
                str(ROOT / 'deployment/holomotion_v14')]

import onnx
import onnxruntime as ort
import torch
from instanttrack.g1.g1_constants import G1_JOINT_NAMES
from phyzoic_instanttrack.holomotion_v14 import (
    make_holomotion_policy, METADATA, OBS_DIM, OnnxActor, PROFILE, checkpoint_hash,
)

from phyzoic_instanttrack.holomotion_temporal import (
    CACHE_SHAPE, CONTEXT, TemporalOnnxActor, stamp_observation,
)


from phyzoic_instanttrack.holomotion_joint import HISTORY, JointOnnxActor
from fixed_history import FixedHistory


def verify_joint(policy, session):
    generator = torch.Generator().manual_seed(320)
    adapter = FixedHistory.from_session(session)
    errors = []
    for length in (HISTORY + 3, 1, HISTORY + 7):
        history = None
        adapter.reset()
        for _ in range(length):
            obs = torch.randn(1, OBS_DIM, generator=generator)
            token = obs.unsqueeze(1)
            history = (token.expand(-1, HISTORY, -1) if history is None else
                       torch.cat((history[:, 1:], token), dim=1))
            feed = adapter.append(obs.numpy())
            torch.testing.assert_close(torch.from_numpy(feed), history, atol=0, rtol=0)
            expected = policy(history).clamp(-20, 20)[:, policy.to_official]
            actual = torch.from_numpy(session.run(['actions'], {'obs': feed})[0])
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            errors.append((actual - expected).abs().max().item())
    return errors


def verify_temporal(policy, session):
    rng = torch.Generator().manual_seed(0)
    errors, cache_errors = [], []
    # Start two episodes from empty caches, both long enough to wrap step_idx.
    for length in (2 * CONTEXT + 3, CONTEXT + 3):
        cache = torch.zeros(CACHE_SHAPE)
        ort_cache = cache.numpy().copy()
        history = None
        for idx in range(length):
            obs = torch.randn(1, OBS_DIM, generator=rng)
            step = torch.tensor([idx])
            token = stamp_observation(obs, step)[:, None]
            history = token.expand(1, CONTEXT, -1) if history is None else torch.cat((history[:, 1:], token), dim=1)
            # Compare the training window, PyTorch cache and ONNX cache on
            # the same observations, then carry each runtime cache forward.
            expected = policy(history).clamp(-20, 20)[:, policy.to_official]
            cached, cache = policy.cached_step(obs, cache, step)
            torch.testing.assert_close(cached.clamp(-20, 20)[:, policy.to_official], expected, atol=1e-5, rtol=1e-5)
            result, ort_cache = session.run(None, {
                "obs": obs.numpy(), "past_key_values": ort_cache, "step_idx": step.remainder(CONTEXT).numpy(),
            })
            actual = torch.from_numpy(result)
            actual_cache = torch.from_numpy(ort_cache)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(actual_cache, cache, atol=1e-5, rtol=1e-5)
            errors.append((actual - expected).abs().max().item())
            cache_errors.append((actual_cache - cache).abs().max().item())
    return errors, cache_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.suffix != '.onnx' or args.output.exists():
        parser.error('Choose a new .onnx output path.')
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    cfg = ck['args']
    if cfg.get('policy_profile') != PROFILE:
        parser.error(f'Expected a {PROFILE} training checkpoint.')
    torch.set_num_threads(1)
    temporal = cfg.get('holomotion_temporal', False)
    joint = cfg.get('holomotion_joint', False)
    policy = make_holomotion_policy(G1_JOINT_NAMES, cfg)
    policy.load_state_dict(ck['pi'])
    wrapper = JointOnnxActor if joint else TemporalOnnxActor if temporal else OnnxActor
    actor = wrapper(policy).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        candidate = Path(tmp) / args.output.name
        example = torch.zeros(1, HISTORY, OBS_DIM) if joint else torch.zeros(1, OBS_DIM)
        inputs, input_names, output_names = (example,), ['obs'], ['actions']
        if temporal:
            inputs += (torch.zeros(CACHE_SHAPE), torch.zeros(1, dtype=torch.long))
            input_names += ['past_key_values', 'step_idx']
            output_names += ['present_key_values']
        torch.onnx.export(actor, inputs, str(candidate), input_names=input_names,
                          output_names=output_names, opset_version=13 if joint else 17, dynamo=False)
        model = onnx.load(candidate)
        metadata = dict(METADATA, policy_profile=PROFILE,
                        checkpoint_sha256=checkpoint_hash(args.checkpoint))
        if joint:
            metadata['history_window'] = FixedHistory.metadata_value
        if temporal:
            metadata['holomotion_temporal'] = 'true'
        onnx.helper.set_model_props(model, metadata)
        onnx.checker.check_model(model)
        onnx.save(model, candidate)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(candidate), sess_options=options,
                                       providers=['CPUExecutionProvider'])
        persisted = session.get_modelmeta().custom_metadata_map
        if any(persisted.get(key) != value for key, value in metadata.items()):
            raise ValueError('Exported ONNX metadata changed during serialization.')
        generator = torch.Generator().manual_seed(0)
        samples = [example, *torch.randn(16, 1, OBS_DIM, generator=generator).unbind()]
        errors = []
        cache_errors = []
        with torch.inference_mode():
            if joint:
                errors = verify_joint(policy, session)
            elif temporal:
                errors, cache_errors = verify_temporal(policy, session)
            else:
                for sample in samples:
                    expected = actor(sample)
                    result, = session.run(['actions'], {'obs': sample.numpy()})
                    actual = torch.from_numpy(result)
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
                    errors.append((actual - expected).abs().max().item())
        del session
        candidate.rename(args.output)
    print(json.dumps(dict(output=str(args.output), iteration=ck['iteration'],
                          samples=len(errors), max_abs_action_error=max(errors),
                          max_abs_cache_error=max(cache_errors) if temporal else None)))


if __name__ == '__main__':
    main()
