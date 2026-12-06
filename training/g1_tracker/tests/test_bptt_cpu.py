"""Probe the production Joint rollout and optimizer inputs with a CPU reference-transition fixture."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import torch

from test_joint_attention import ReferenceTransitions
from compare_training_cpu import measure
from instanttrack.training.policy_update import PolicyUpdate


class ActorGradients(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def run_fixture(self, chunk):
        gradients, policy = [], []
        clip = torch.nn.utils.clip_grad_norm_
        init_policy = PolicyUpdate.__init__

        def capture_policy(obj, *args):
            init_policy(obj, *args)
            policy.append(obj)

        def before_clip(parameters, *args, **kwargs):
            parameters = list(parameters)
            if policy and parameters[0] is next(policy[0].system.pi.parameters()):
                gradients.append(torch.cat([p.grad.detach().flatten() for p in parameters]))
            return clip(parameters, *args, **kwargs)

        backend = ModuleType("phyzoic_instanttrack.env")
        backend.TrackingSim, backend.PHYSICS_DT = ReferenceTransitions, 0.005
        backend.make_sim = lambda robot: None
        original = sys.modules.get(backend.__name__)
        sys.modules[backend.__name__] = backend
        if original is None:
            self.addCleanup(sys.modules.pop, backend.__name__, None)
        else:
            self.addCleanup(sys.modules.__setitem__, backend.__name__, original)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(PolicyUpdate, "__init__", capture_policy),
            patch.object(torch.nn.utils, "clip_grad_norm_", before_clip),
        ):
            measure("joint", chunk, Path(directory))
        return policy[0], gradients

    def test_preclip_over_unequal_chunks(self):
        _, full = self.run_fixture(5)
        _, split = self.run_fixture(2)
        # Only iteration 1 starts with identical weights. Later Adam steps can magnify rounding.
        torch.testing.assert_close(full[0], split[0], rtol=1e-5, atol=1e-8)
        diff = full[0] - split[0]
        print(
            f"preclip B=5 vs 2+2+1: {diff.numel()} entries, max={diff.abs().max():.4g}, relative L2={diff.norm()/full[0].norm():.4g}"
        )

    def test_full_window_bptt_against_compact(self):
        update, _ = self.run_fixture(5)
        system, imagination = update.system, update.imagination
        start, history = update.starts.sample(2)
        initial = system.mdp.obs(
            system.unpack_state(history["s"]), history["a_prev"], history["xi"], history["f"]
        )
        probe = torch.randn(2, 29)

        def rollout(compact):
            obs = initial.detach().clone().requires_grad_()
            window = (obs[..., :134], obs[:, -1, 134:]) if compact else obs
            state = system.unpack_state(start["s"])
            frame, previous, xi = start["f"], start["a_prev"], start["xi"]
            normalized = system.layout.normalize(xi)
            actions = []
            for _ in range(32):
                if compact:
                    state, action, window, frame, _, _ = imagination.policy_step(
                        state, window, previous, frame, xi, normalized, None
                    )
                else:
                    action = system.pi(window)
                    state = system.wm.step_full(state, action, previous, normalized)[0]
                    frame = torch.minimum(frame + 1, system.motion.clip_end[system.motion.clip_id[frame]])
                    next_obs = system.mdp.obs(state, action, xi, frame)
                    window = torch.cat((window[:, 1:], next_obs[:, None]), 1)
                previous = action
                actions.append(action)
            terminal = ((state[4] + actions[-1]) * probe).sum()
            grad_input, grad_first = torch.autograd.grad(terminal, (obs, actions[0]))
            return torch.stack(actions), grad_input, grad_first

        compact, full = rollout(True), rollout(False)
        for left, right in zip(compact, full, strict=True):
            torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-7)
        self.assertGreater(full[-1].norm().item(), 0.0)
        print(
            "32 steps, max differences (action, input VJP, first-action VJP):",
            [(l - r).abs().max().item() for l, r in zip(compact, full)],
            "first-action VJP norm:",
            full[-1].norm().item(),
        )


if __name__ == "__main__":
    unittest.main()
