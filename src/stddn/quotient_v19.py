"""History interface compilation. No fitting in compile_heads; never invert W_h."""
from contextlib import contextmanager
import torch
from torch import nn


def block(net):
    w = net.lstm_output.out_features
    offset = 0 if hasattr(net, "has_obstacles") else net.config.context_dim - w
    return offset, net.concat_ped1.weight[:, offset : offset + w].detach().contiguous()


def affine(w, b):
    layer = nn.Linear(w.size(1), w.size(0), device=w.device, dtype=w.dtype)
    layer.requires_grad_(False)
    layer.weight.copy_(w)
    layer.bias.copy_(b)
    return layer.eval()


def project(wh, layer):
    return affine(wh @ layer.weight, wh @ layer.bias)


@torch.no_grad()
def compile_heads(net):
    off, wh = block(net)
    fc = net.concat_ped1
    q = wh.size(0)
    new = torch.cat(
        [
            fc.weight[:, :off],
            torch.eye(q, device=wh.device, dtype=wh.dtype),
            fc.weight[:, off + wh.size(1) :],
        ],
        1,
    )
    return project(wh, net.lstm_output), affine(new, fc.bias)


@contextmanager
def use_heads(net, heads):
    old = net.lstm_output, net.concat_ped1
    try:
        net.lstm_output, net.concat_ped1 = heads
        yield
    finally:
        net.lstm_output, net.concat_ped1 = old
