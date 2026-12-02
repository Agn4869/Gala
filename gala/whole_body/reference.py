"""Convert five world-frame poses to the verified HoloBoxing lower contract."""
from gala.whole_body.gait import HORIZON, LINK_NAMES, LinkPose


def lower_reference(frames, measured_pelvis: LinkPose, ground_z: float, *, device="cuda:0"):
    """Return keyword tensors for FrozenHoloMotionV2Controller, batch size 1.

    The measured pelvis supplies the root anchor, matching CommonLower.
    The caller must supply measured root quaternion, body angular velocity
    and joint positions/velocities separately, in verified joint order.
    """
    from math import isfinite
    if len(frames) != HORIZON or any(len(f) != len(LINK_NAMES) for f in frames):
        raise ValueError("expected five future frames of five keypoints")
    if not isfinite(ground_z):
        raise ValueError("nonfinite ground height")
    import torch

    def tensor(values):
        return torch.tensor(values, dtype=torch.float32, device=device)

    return {
        "reference_position_w": tensor([[ [p.position for p in f] for f in frames ]]),
        "reference_quaternion_wxyz": tensor([[ [p.quaternion for p in f] for f in frames ]]),
        "current_reference_root_position_w": tensor([measured_pelvis.position]),
        "reference_root_height": tensor([[measured_pelvis.position[2]-ground_z]]),
    }
