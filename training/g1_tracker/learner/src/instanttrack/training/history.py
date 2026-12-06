"""Functional history updates shared by collection, imagination and evaluation."""

import torch


def append_observation(
    history: torch.Tensor, frame: torch.Tensor, fresh: torch.Tensor | None = None
) -> torch.Tensor:
    """[B,T,F] and [B,F] -> [B,T,F], ordered oldest to newest."""
    # BPTT 可能还要读取旧窗口。创建新张量，避免覆盖 autograd 保存的历史。
    advanced = torch.cat((history[:, 1:], frame.unsqueeze(1)), 1)
    if fresh is None:
        return advanced
    return torch.where(fresh[:, None, None], frame.unsqueeze(1).expand_as(history), advanced)


def stamped(obs: torch.Tensor, step: torch.Tensor, temporal: bool) -> torch.Tensor:
    if temporal:
        from phyzoic_instanttrack.holomotion_temporal import stamp_observation

        return stamp_observation(obs, step)
    return obs
