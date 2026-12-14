"""Shared one-frame specialization, used by both SPDiff training and rollout."""

import torch


def heading(v):
    if v.ndim not in (3, 4) or v.size(-3) != 1:
        raise ValueError("A single simulation frame is required")
    length = torch.norm(v, p=2, dim=-1, keepdim=True)
    return v / torch.where(length == 0, 0.1, length)
