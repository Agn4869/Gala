"""Decode learned C225 output using the exact upstream geometry."""
def controller_reference(target, measured_positions, measured_quaternions, ground_z):
    import torch
    from holoboxing.training.tasks.combat.mdp.geometry import decode_output
    from holomotion.src.utils.torch_utils import quat_from_matrix
    from torch.nn.functional import normalize
    if target.shape != (1,225) or not torch.isfinite(target).all():
        raise ValueError("invalid upper target")
    if measured_positions.shape != (1,5,3) or measured_quaternions.shape != (1,5,4):
        raise ValueError("invalid measured keypoints")
    pos,rot=decode_output(measured_positions,measured_quaternions,target)
    quat=normalize(quat_from_matrix(rot),dim=-1)
    anchor=measured_positions[:,0]
    return dict(reference_position_w=pos,reference_quaternion_wxyz=quat,
                current_reference_root_position_w=anchor,
                reference_root_height=anchor[:,2:3]-ground_z)
