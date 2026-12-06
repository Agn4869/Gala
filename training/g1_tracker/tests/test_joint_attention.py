"""CPU contract tests. The learner test supplies recorded-reference transitions in place of physics."""
import csv
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'learner/src'), str(ROOT / 'deployment/holomotion_v14')]
os.environ['INSTANTTRACK_DATA_DIR'] = str(ROOT / 'data')

import numpy as np
import torch
from fixed_history import FixedHistory
from instanttrack.buffer import ReplayBuffer
from instanttrack.dr import XiLayout
from instanttrack.g1.g1_constants import G1_JOINT_NAMES
from instanttrack.mdp import flatten_state
from phyzoic_instanttrack.holomotion_joint import future_tokens, FUTURE_WIDTHS
from phyzoic_instanttrack.holomotion_v14 import make_holomotion_policy, load_onnx_actor, PROFILE


class ReferenceTransitions:
    """Feeds known states into collection, with asynchronous episode resets."""
    def __init__(self, cfg, n, robot, motion, mdp, device, **kwargs):
        self.motion, self.mdp = motion, mdp
        self.start = 12 * torch.arange(n)
        self.f = self.start.clone()
        self.ep_step = torch.zeros_like(self.f, dtype=torch.int32)
        self.period = 11 + torch.arange(n)
        self.xi = XiLayout(robot, device).center.repeat(n, 1)
        self.a_prev = torch.zeros(n, robot.num_joints)

    def observe(self):
        return self.mdp.obs(self.motion.ref_state(self.f), self.a_prev, self.xi, self.f)

    def step(self, action):
        f = self.f + 1
        done = self.ep_step + 1 == self.period
        out = dict(s=flatten_state(self.motion.ref_state(self.f)), s1=flatten_state(self.motion.ref_state(f)),
                   a=action, a_prev=self.a_prev, xi=self.xi, f=self.f, ep_step=self.ep_step,
                   done=done, cut=done, r=torch.zeros_like(self.f).float())
        self.ep_step = torch.where(done, 0, self.ep_step + 1)
        self.f = torch.where(done, self.start, f)
        self.a_prev = torch.where(done[:, None], 0., action)
        return out


class JointContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(123)

    def test_fields_latest_only_and_history_gradient(self):
        reference = torch.arange(470.).reshape(1, 10, 47)
        flat = torch.cat([field.flatten(1) for field in reference.split(FUTURE_WIDTHS, -1)], -1)
        torch.testing.assert_close(future_tokens(flat), reference)
        policy = make_holomotion_policy(G1_JOINT_NAMES, {'holomotion_joint': True})
        obs = torch.randn(2, 10, 604, requires_grad=True)
        action = policy(obs)
        self.assertEqual(tuple(action.shape), (2, 29))
        torch.testing.assert_close(action, policy((obs[..., :134], obs[:, -1, 134:])))
        action.sum().backward()
        self.assertEqual(obs.grad[:, :-1, 134:].count_nonzero().item(), 0)
        self.assertTrue((obs.grad[:, :, :134].abs().sum(-1) > 0).all())
        self.assertTrue((obs.grad[:, -1, 134:].abs().sum(-1) > 0).all())

    def test_wrapped_replay_and_deployment_reset(self):
        replay = ReplayBuffer(16, 2, 'cpu', 29, 1)
        adapters = [FixedHistory(), FixedHistory()]
        expected = {}
        frame = np.zeros((1, 604), np.float32)
        for t in range(40):
            ep = torch.tensor([t % 12, t % 7], dtype=torch.int32)
            refs = torch.tensor([t, 100 + t])
            tr = {k: torch.zeros_like(v[0]) for k, v in replay.data.items()}
            replay.add(dict(tr, ep_step=ep, f=refs))
            for e, adapter in enumerate(adapters):
                if ep[e] == 0:
                    adapter.reset()
                frame.fill(int(refs[e]))
                expected[int(refs[e])] = adapter.append(frame)[0, :, 0].copy().tolist()
        start, hist = replay.sample_starts(256, 10, complete_history=True)
        self.assertEqual(hist['f'].tolist(), [expected[f] for f in start['f'].tolist()])

    def test_full_and_micro_32_step_update_and_export(self):
        env_module = ModuleType('phyzoic_instanttrack.env')
        env_module.TrackingSim = ReferenceTransitions
        env_module.PHYSICS_DT = .005
        env_module.make_sim = lambda robot: None
        key = 'phyzoic_instanttrack.env'
        previous = sys.modules.get(key)
        sys.modules[key] = env_module
        if previous is None:
            self.addCleanup(sys.modules.pop, key)
        else:
            self.addCleanup(sys.modules.__setitem__, key, previous)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoints = []
            for chunk in [3, 2]:
                run = Path(tmp) / str(chunk)
                flags = ['train', '--sim_backend', 'phyzoic', '--policy_profile', PROFILE, '--holomotion_joint',
                         '--device', 'cpu', '--amp', 'none', '--no_compile', '--no_sync', '--fk_layered',
                         '--motion_dir', str(ROOT / 'evaluation/walk'), '--num_envs', '2', '--pi_batch', '3',
                         '--pi_microbatch', str(chunk), '--horizon', '32', '--wm_batch', '3', '--wm_hidden', '16,16',
                         '--fused_rot', '--contact_reward', '.25', '--wm_batches', '1', '--iterations', '1', '--warmup_steps', '16', '--buffer_steps', '16',
                         '--lr', '.0001', '--wm_only_iters', '0', '--critic_epochs', '1', '--critic_minibatches', '1',
                         '--log_every', '1', '--pi_ema', '.995', '--ref_residual', '1', '--log_dir', str(run)]
                with patch.object(sys, 'argv', flags):
                    runpy.run_module('instanttrack.train', run_name='__main__')
                ck = torch.load(run / 'last.pt', map_location='cpu', weights_only=True)
                with (run / 'train_log.csv').open() as log:
                    row = next(csv.DictReader(log))
                self.assertGreater(float(row['pi_gradnorm']), 0)
                self.assertTrue(np.isfinite(float(row['wm_err8'])))
                self.assertTrue(all(state['step'].item() == 1 for state in ck['opt_pi']['state'].values()))
                checkpoints.append(ck)
            for key in ('wm', 'pi_live'):
                for name, value in checkpoints[0][key].items():
                    torch.testing.assert_close(value, checkpoints[1][key][name], atol=2e-5, rtol=1e-4,
                                               msg=lambda m: f'{key}/{name}: {m}')
            flags[flags.index('--iterations') + 1] = '2'
            with patch.object(sys, 'argv', [*flags, '--resume', str(run / 'last.pt')]):
                runpy.run_module('instanttrack.train', run_name='__main__')
            ck = torch.load(run / 'last.pt', map_location='cpu', weights_only=True)
            self.assertEqual(ck['iteration'], 2)
            self.assertTrue(all(state['step'].item() == 2 for state in ck['opt_pi']['state'].values()))
            path = run / 'actor.onnx'
            subprocess.run([sys.executable, str(ROOT / 'scripts/export_holomotion_v14.py'),
                            str(run / 'last.pt'), str(path)], check=True)
            policy = make_holomotion_policy(G1_JOINT_NAMES, ck['args'])
            policy.load_state_dict(ck['pi'])
            session = load_onnx_actor(path, run / 'last.pt', policy.to_native, joint=True)
            obs = torch.randn(1, 10, 604) * .1
            torch.testing.assert_close(session(obs, None), policy(obs).clamp(-20, 20), atol=1e-5, rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
