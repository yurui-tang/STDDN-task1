"""Frozen EGNN response at each *discrete* neighbor count, no fitted parameters.
The continuous coordinates are local moments of a homogeneous computation tree.
"""

import math
import torch


MODES = ("count", "atlas", "plain", "locked", "retain", "linear", "degree", "radial")


def tree(g, degree, x, obstacle=False):
    # degree is a tensor [B,1], same convention for fractional sender degree.
    def embed(s, a):
        return g.emb(
            torch.cat([g.encode_v(s), g.encode_a(a), s * 0, s * 0, s * 0 + 1], -1)
        )

    def step(layer, h, j, radius, k):
        args = [h, radius] if j is None else [h, j, radius]
        msg = k * layer.f_e(torch.cat(args, -1))
        return h + layer.f_h(torch.cat([h, msg], -1))

    speed, acc, dist, vs, acs, d2, ks = x.split(1, -1)
    hi = embed(speed, acc)
    if obstacle:
        assert len(g.gnn) == 1
        return step(g.gnn[0], hi, None, dist, degree)
    assert len(g.gnn) == 2
    hj = embed(vs, acs)
    # Receiver and its neighbors share a second-hop background at the expansion point.
    base = embed(vs * 0 + 1.2, acs * 0 + 0.4)
    first = step(g.gnn[0], hi, hj, dist, degree)
    sender = step(g.gnn[0], hj, base, dist * 0 + 2, ks)
    return step(g.gnn[1], first, sender, d2, degree)


def compile_chart(g, k, obstacle=False):
    """Central differences on frozen fp64 CPU copies once, independent of inputs."""
    import copy

    w = g.emb.weight
    probe = copy.deepcopy(g).cpu().double().eval()
    x = torch.tensor([1.2, 0.4, 2.0, 1.2, 0.4, 2.2, 2.0], dtype=torch.double)
    points = torch.cat(
        [
            x[None],
            x + 1.0e-4 * torch.eye(7, dtype=x.dtype),
            x - 1.0e-4 * torch.eye(7, dtype=x.dtype),
        ]
    )
    degrees = torch.arange(k + 1, dtype=x.dtype).repeat_interleave(len(points))[:, None]
    y = tree(probe, degrees, points.repeat(k + 1, 1), obstacle).reshape(
        k + 1, len(points), -1
    )
    slopes = (y[:, 1:8] - y[:, 8:]) / 2.0e-4
    intercept = y[:, :1] - (x[None, :, None] * slopes).sum(1, keepdim=True)
    return torch.cat([intercept, slopes], 1).to(w).contiguous()


def compile_tables(net, cfg):
    return [
        (compile_chart(g, k, obs), k, math.cos(3.14 * angle / 180.0), radius)
        for g, k, angle, radius, obs in [
            (net.egnn, cfg.topk_ped, cfg.sight_angle_ped, cfg.dist_threshold_ped, False)
        ]
        + (
            [
                (
                    net.egnn_obs,
                    cfg.topk_obs,
                    cfg.sight_angle_obs,
                    cfg.dist_threshold_obs,
                    True,
                )
            ]
            if getattr(net, "has_obstacles", False)
            else []
        )
    ]


class LocalGraph:
    def __init__(self, net, cfg, p, obs, mode):
        from chart_kernel import chart

        self.kernel = chart
        self.mode = mode
        self.first = hasattr(net, "has_obstacles")
        self.proxy = cfg.proxy
        self.tables = cfg.charts
        self.refs = [p, obs.contiguous()]
        self.base = p.new_empty(1, p.shape[1], net.lstm_output.out_features)
        self.residual = [
            p.new_empty(1, p.shape[1], c.shape[-1]) for c, *_ in self.tables
        ]
        self.keys = [
            torch.empty(p.shape[1], dtype=torch.int32, device=p.device)
            for _ in self.tables
        ]

    def spatial(self, p, v, a, i, exact=None):
        return self.kernel(
            p,
            v,
            a,
            self.refs[i],
            self.tables[i],
            i == 1,
            self.residual[i],
            self.keys[i],
            self.mode,
            exact,
        )

    def anchor(self, rep, history, p, v, a):
        self.base.copy_(
            (rep[0] if self.first else rep[1]) - self.proxy(history.flatten(-2))
        )
        if self.mode != "plain":
            for i in range(len(self.tables)):
                self.spatial(p, v, a, i, rep[i + int(self.first)].contiguous())

    def current(self, history, p, v, a):
        y = [self.spatial(p, v, a, i) for i in range(len(self.tables))]
        h = self.proxy(history.flatten(-2)) + self.base
        return torch.cat(([h] + y if self.first else y + [h]), -1)

    def close(self):
        pass
