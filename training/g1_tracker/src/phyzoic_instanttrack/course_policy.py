"""Switch trained policies at reference phase boundaries without changing physical state or history."""
import json
from pathlib import Path

import torch
from instanttrack.networks import Policy


class CoursePolicy:
    def __init__(self, manifest, terrain, env, motion, history_length, goal_frames, device):
        entries = json.loads(manifest.read_text(encoding='utf-8'))
        if len(entries) != 3:
            raise ValueError('A parkour course needs hurdle, climb and gate policies in order.')
        self.transitions = [(a*50/30,b*50/30) for a,b in terrain['control_transitions_30hz']]
        self.models = []
        self.sources = []
        for filename in entries:
            path = (manifest.parent/filename).resolve()
            ck = torch.load(path,map_location=device,weights_only=False)
            cfg = ck['args']
            if (cfg['hist'],cfg['goal_frames']) != (history_length,goal_frames):
                raise ValueError(f'Incompatible goal or history length in {path}')
            size = len(ck['pi']['obs_norm.mean'])
            widths = lambda key: tuple(map(int,cfg[key].split(',')))
            model = Policy(size,motion.goal_dim(goal_frames),env.J,hist=history_length,
                           enc_hidden=widths('enc_hidden'),dec_hidden=widths('dec_hidden'),
                           ref_residual=cfg.get('ref_residual',0.),experts=cfg.get('pi_experts',1),
                           simba_arch=cfg.get('pi_simba','')).to(device)
            model.load_state_dict(ck['pi'])
            self.models.append((model.eval(),size))
            self.sources.append(dict(file=str(path),iteration=ck['iteration']))

    def __call__(self,history,goal,step):
        def action(i):
            model,size = self.models[i]
            return model(history[...,:size],goal)
        for i,(start,end) in enumerate(self.transitions):
            if step<=start:
                return action(i)
            if step<end:
                t=(step-start)/(end-start)
                return torch.lerp(action(i),action(i+1),t*t*(3-2*t))
        return action(2)
