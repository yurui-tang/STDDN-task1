"""Conditional node response with edge sums held fixed. No autograd at inference."""

import torch
from torch.nn.functional import linear
from message_v10 import Messages


def initial_tangents(g):
    w = g.emb.weight
    nv = g.encode_v.out_features
    na = g.encode_a.out_features
    return torch.cat(
        (w[:, :nv] @ g.encode_v.weight, w[:, nv : nv + na] @ g.encode_a.weight), 1
    ).T.contiguous()


class Tangent:
    """Propagate two input tangents through the receiver's residual MLPs."""

    def __init__(self, g):
        self.handles = []
        self.initial = initial_tangents(g)
        self.jac = None
        for i, layer in enumerate(g.gnn):
            left, act, right = layer.f_h
            assert isinstance(act, torch.nn.SiLU)

            def observe(module, args, i=i, left=left, right=right):
                x = args[0]
                sig = x.sigmoid()
                grad = sig * (1 + x * (1 - sig))
                j = self.initial if i == 0 else self.jac
                a = linear(j, left.weight[:, : g.hid_dim])
                self.jac = j + linear(a * grad.unsqueeze(-2), right.weight)

            self.handles.append(act.register_forward_pre_hook(observe))

    def close(self):
        for h in self.handles:
            h.remove()


def state_norms(v, a):
    return torch.cat((v.norm(dim=-1, keepdim=True), a.norm(dim=-1, keepdim=True)), -1)


class Response:
    def __init__(self, net, n, like, mode, proxy):
        self.first = hasattr(net, "has_obstacles")
        self.proxy = proxy
        self.nodes = [Tangent(net.egnn)]
        if getattr(net, "has_obstacles", False):
            self.nodes.append(Tangent(net.egnn_obs))
        d = sum(b.initial.shape[-1] for b in self.nodes)
        self.y = like.new_empty(1, n, d)
        self.J = like.new_empty(1, n, 2, d)
        self.s = like.new_empty(1, n, 2)
        self.h = like.new_empty(1, n, net.lstm_output.out_features)
        self.base = torch.empty_like(self.h)

    def close(self):
        for b in self.nodes:
            b.close()

    def anchor(self, rep, history, v, a):
        self.s.copy_(state_norms(v, a))
        self.y.copy_(
            torch.cat([x for x in rep[1:-1] if x is not None], -1)
            if self.first
            else rep[0]
        )
        self.J.copy_(torch.cat([b.jac for b in self.nodes], -1))
        self.h.copy_(rep[0] if self.first else rep[1])
        self.base.copy_(self.proxy(history.flatten(-2)))

    def current(self, history, v, a, time, static):
        delta = state_norms(v, a) - self.s
        y = (
            self.y
            + self.J[..., 0, :] * delta[..., :1]
            + self.J[..., 1, :] * delta[..., 1:]
        )
        h = self.h + (self.proxy(history.flatten(-2)) - self.base)
        return torch.cat((h, y) if self.first else (y, h), -1)


class Zero(Messages):
    """Leave refresh steps unchanged but remove messages on every reuse step."""

    def __init__(self, net, n, like, mode, proxy):
        super().__init__(net, n, like, "joint", proxy)
        self.close()
