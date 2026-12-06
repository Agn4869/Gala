"""Optional differentiable sole clearance and support objective for athletic jumps."""
import json
import os
from pathlib import Path

import torch
from torch.nn.functional import smooth_l1_loss


def configure_sole_tracking(mdp):
    scene = json.loads(Path(os.environ['PHYZOIC_IT_TERRAIN']).read_text(encoding='utf-8'))
    if not scene.get('track_sole_contacts'):
        return
    feet = mdp.feet
    # Local collision-sphere centres and radii from the G1 MJCF used for both feet.
    corners = mdp.default_q.new_tensor([[-.05,.025,-.03],[-.05,-.025,-.03],
                                        [.12,.03,-.03],[.12,-.03,-.03]])
    def clearance(position, rotation):
        return position[...,2] + (rotation[...,2,:] @ corners.T).amin(-1) - .005
    reference = clearance(mdp.motion.body_p[:,feet],mdp.motion.body_R[:,feet])
    guard = torch.zeros_like(reference)
    for start,end,swing_leg,*margin in scene.get('single_support_windows',[]):
        guard[start:end,swing_leg] = margin[0] if margin else .13
    guard_gain = scene.get('sole_guard_gain',65.)
    def loss(position, rotation, velocity, frame):
        actual = clearance(position[...,feet,:],rotation[...,feet,:,:])
        target = reference[frame]
        swing = target>.045
        desired = torch.where(swing,target.clamp(max=.30),target.clamp(min=0))
        height_loss = smooth_l1_loss(actual,desired,reduction='none',beta=.035)
        # On a swinging foot an early ground strike changes the takeoff leg.
        missing_clearance = torch.relu(desired.clamp(max=.13)-actual)
        minimum = guard[frame]
        touch_cost = guard_gain*(minimum>0)*torch.relu(minimum-actual)
        return (12*height_loss + 20*swing*missing_clearance + touch_cost).mean(-1)
    mdp.sole_tracking = loss
