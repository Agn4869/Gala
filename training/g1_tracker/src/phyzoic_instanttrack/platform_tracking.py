"""Terrain-conditioned SuperMimic dynamics and root feedback for platform climbing."""
import json
import math
import os
from pathlib import Path

import torch
import numpy as np
from instanttrack.mdp import MDP
from instanttrack.networks import WorldModel


def active():
    path = os.environ.get('PHYZOIC_IT_TERRAIN')
    if not path:
        return False
    terrain = json.loads(Path(path).read_text())
    return bool(terrain.get('platform_feedback') or terrain.get('route_heightmap'))


class CourseHeights(torch.nn.Module):
    """Bilinear height probes over the fixed course, rotated with the pelvis."""
    def __init__(self, terrain):
        super().__init__()
        self.resolution = .025
        boxes = terrain['obstacles']
        origin = np.min([np.array(b['center'][:2])-np.array(b['size'][:2])/2 for b in boxes], axis=0)-1
        upper = np.max([np.array(b['center'][:2])+np.array(b['size'][:2])/2 for b in boxes], axis=0)+1
        shape = np.ceil((upper-origin)/self.resolution).astype(int)+1
        x,y = np.mgrid[:shape[0],:shape[1]] * self.resolution + origin[:,None,None]
        grid = np.zeros(shape, dtype=np.float32)
        for b in boxes:
            cx,cy,cz = b['center']
            sx,sy,sz = np.array(b['size'])/2
            pitch = b.get('pitch',0.)
            yaw = b.get('yaw',0.)
            c,s = math.cos(yaw),math.sin(yaw)
            dx = (x-cx)*c + (y-cy)*s - sz*math.sin(pitch)
            dy = -(x-cx)*s+(y-cy)*c
            top = cz + sz*math.cos(pitch) - dx*math.tan(pitch)
            inside = (abs(dx)<=sx*math.cos(pitch)) & (abs(dy)<=sy)
            grid = np.maximum(grid,np.where(inside,top,0)).astype(np.float32)
        self.register_buffer('grid',torch.from_numpy(grid),persistent=False)
        self.register_buffer('origin',torch.tensor(origin,dtype=torch.float32),persistent=False)
        offsets=[[0.,.10],[0.,-.10],[.22,.11],[.22,-.11],[.42,0.]]
        offsets.extend(terrain.get('foothold_probes',[]))
        self.register_buffer('offset',torch.tensor(offsets),persistent=False)

    def forward(self, state):
        p, rotation = state[:2]
        xy = p[...,None,:2] + self.offset @ rotation[...,:2,:2].transpose(-2,-1)
        uv = (xy-self.origin)/self.resolution
        x,y = uv.unbind(-1)
        x = x.clamp(0,self.grid.shape[0]-1.001)
        y = y.clamp(0,self.grid.shape[1]-1.001)
        i,j = x.long(), y.long()
        a,b = x-i, y-j
        h = (1-a)*((1-b)*self.grid[i,j]+b*self.grid[i,j+1])+a*((1-b)*self.grid[i+1,j]+b*self.grid[i+1,j+1])
        return p[...,2:3]-h


class PlatformDynamics(WorldModel):
    def __init__(self, *args, **kwargs):
        terrain = json.loads(Path(os.environ['PHYZOIC_IT_TERRAIN']).read_text())
        super().__init__(*args, **kwargs, extra_input=5+len(terrain.get('foothold_probes',[])))
        self.course = CourseHeights(terrain) if terrain.get('route_heightmap') else None
        if self.course is not None:
            return
        deck = next(item for item in terrain['obstacles'] if item['name']=='platform')
        x,y,z = deck['center']
        self.register_buffer('deck_origin',torch.tensor([x,y,z+deck['size'][2]/2]),persistent=False)
        c,s = math.cos(deck['yaw']),math.sin(deck['yaw'])
        self.register_buffer('deck_axes',torch.tensor([[c,-s],[s,c]]),persistent=False)

    def inputs(self, state, action, previous, context):
        if self.course is not None:
            return torch.cat((super().inputs(state,action,previous,context),self.course(state)),-1)
        position, rotation = state[:2]
        delta = position - self.deck_origin
        return torch.cat((super().inputs(state, action, previous, context),
                          delta[...,:2] @ self.deck_axes, delta[...,2:3],
                          rotation[...,:2,0] @ self.deck_axes),-1)


class PlatformMDP(MDP):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        terrain = json.loads(Path(os.environ['PHYZOIC_IT_TERRAIN']).read_text())
        self.course = CourseHeights(terrain).to(self.default_q.device) if terrain.get('route_heightmap') else None
        extra = 6+len(terrain.get('foothold_probes',[])) if self.course is not None else 3
        self.obs_dim += extra
        self.obs_noise = torch.cat((self.obs_noise,self.obs_noise.new_full((extra,),.006)))
        self.obs_scale = torch.cat((self.obs_scale,self.obs_scale.new_ones(extra)))

    def obs(self, state, previous, context, frame):
        error = self.motion.root_p[frame] - state[0]
        local_error = (state[1].transpose(-1,-2) @ error.unsqueeze(-1)).squeeze(-1)
        parts = [super().obs(state,previous,context,frame), local_error]
        if self.course is not None:
            parts.append(self.course(state)[...,2:])
        return torch.cat(parts,-1)

    def reward(self, state, frame, action, previous, terms=False, **kwargs):
        base = super().reward(state,frame,action,previous,terms=terms,**kwargs)
        weight = getattr(self,'course_foothold_weight',0.)
        if self.course is None or weight==0. or kwargs.get('w_contact',0.)<=0:
            return base
        # Absolute footholds matter on small separated stones. The flat-ground
        # tracker re-anchors its body-position targets to the observed pelvis XY.
        positions,_,velocity,_ = self.kin.forward(*state[:6])
        foot = positions[...,self.feet,:]
        target = self.motion.body_p[frame][...,self.feet,:]
        support = torch.exp(-self.motion.body_v[frame][...,self.feet,:].square().sum(-1)/.25)
        error = torch.nn.functional.smooth_l1_loss(foot,target,reduction='none',beta=.035)
        slip = velocity[...,self.feet,:2].square().sum(-1).clamp(max=2.)
        root = torch.nn.functional.smooth_l1_loss(state[0][...,:2],self.motion.root_p[frame][...,:2],
                                                 reduction='none',beta=.04).sum(-1)
        cost = 6*root + ((3+5*support)*error.sum(-1) + .35*support*slip).mean(-1)
        reward = (base[0] if terms else base)-weight*.02*cost
        return (reward,base[1]) if terms else reward


def transfer_weights(dynamics, policy, source):
    """Introduce the five dynamics and three per-history feedback channels at zero weight."""
    wm, pi = source['wm'], source['pi']
    if (wm['net.0.weight'].shape == dynamics.net[0].weight.shape
            and pi['obs_norm.mean'].numel() == policy.obs_norm.mean.numel()):
        dynamics.load_state_dict(wm)
        policy.load_state_dict(pi)
        return
    old_obs = pi['obs_norm.mean'].numel()
    extra_pi = policy.obs_norm.mean.numel()-old_obs
    extra_wm = dynamics.net[0].weight.shape[1]-wm['net.0.weight'].shape[1]
    for weights, key, count in ((wm,'in_norm',extra_wm),(pi,'obs_norm',extra_pi)):
        for name,initial in [('mean',0.),('var',1.)]:
            v = weights[key+'.'+name]
            weights[key+'.'+name] = torch.cat((v,v.new_full((count,),initial)))
        weights[key+'.count'].clamp_(max=20000)
    first = wm['net.0.weight']
    wm['net.0.weight'] = torch.nn.functional.pad(first,(0,extra_wm))
    first = pi['dec.0.weight']
    latent = first.shape[1]-policy.hist*old_obs
    history = first[:,latent:].reshape(len(first),policy.hist,old_obs)
    pi['dec.0.weight'] = torch.cat((first[:,:latent],torch.nn.functional.pad(history,(0,extra_pi)).flatten(1)),1)
    dynamics.load_state_dict(wm)
    policy.load_state_dict(pi)
