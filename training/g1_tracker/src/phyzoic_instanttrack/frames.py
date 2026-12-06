"""Explicit basis changes; upstream learner stays in Z-up, WXYZ coordinates."""
import torch
from instanttrack.rotations import mat_to_quat, quat_to_mat


def basis(device, dtype=torch.float32):
    from .settings import z_up_host
    if z_up_host():
        return torch.eye(3,device=device,dtype=dtype)
    return torch.tensor(((1., 0., 0.), (0., 0., 1.), (0., -1., 0.)), device=device, dtype=dtype)


def to_native_state(state, origins):
    p, R, v, w, q, qd = state
    B = basis(p.device, p.dtype)
    rotate = lambda x: x @ B.T
    quat = mat_to_quat(B @ R)
    root = torch.cat((rotate(p) + origins, quat[:, (1, 2, 3, 0)], rotate(v), rotate(w)), -1)
    return root.contiguous(), q.contiguous(), qd.contiguous()


def from_native_state(root, q, qd, origins):
    B = basis(root.device, root.dtype)
    R = B.T @ quat_to_mat(root[:, (6, 3, 4, 5)])
    return ((root[:, :3] - origins) @ B, R,
            root[:, 7:10] @ B, root[:, 10:13] @ B, q.clone(), qd.clone())
