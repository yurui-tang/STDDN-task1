"""Compile degree-specific quadratic invariants of a permutation-symmetric EGNN tree."""

import copy
import itertools
import torch
from chart_v12 import LocalGraph

CENTER = (1.2, 0.4, 2.0, 1.2, 0.4, 2.2, 2.0)
PAIRS = tuple(itertools.combinations_with_replacement(range(7), 2))
COV = tuple(itertools.combinations_with_replacement(range(5), 2))


def expanded(g, k, own, z):
    """z[..., j, :] = radius, speed, acceleration, interlayer radius, sender degree.
    k may differ from the number of representatives. All representatives have weight k/m.
    """

    def embed(x):
        s, a = x.split(1, -1)
        return g.emb(
            torch.cat((g.encode_v(s), g.encode_a(a), s * 0, s * 0, s * 0 + 1), -1)
        )

    def message(layer, h, j, radius):
        return layer.f_e(torch.cat((h, j, radius), -1))

    def update(layer, h, msg):
        return h + layer.f_h(torch.cat((h, msg), -1))

    first, last = g.gnn
    h = embed(own)
    u = embed(z[..., 1:3])
    center = embed(torch.ones_like(z[..., 1:3]) * z.new_tensor([1.2, 0.4]))
    m = message(first, h.unsqueeze(-2).expand_as(u), u, z[..., 0:1])
    h = update(first, h, k * m.mean(-2))
    u = update(
        first,
        u,
        z[..., 4:5] * message(first, u, center, torch.full_like(z[..., 0:1], 2.0)),
    )
    m = message(last, h.unsqueeze(-2).expand_as(u), u, z[..., 3:4])
    return update(last, h, k * m.mean(-2))


@torch.no_grad()
def compile_poly(g, kmax, center=CENTER, eps=0.001):
    """Antithetic representatives isolate the contrast Hessian, including odd k."""
    probe = copy.deepcopy(g).cpu().double().eval()
    c = torch.tensor(center, dtype=torch.float64)
    e = eps * torch.eye(12, dtype=c.dtype)
    pairs = PAIRS + tuple((i + 7, j + 7) for i, j in COV)
    directions = torch.cat([e, torch.stack([e[i] + e[j] for i, j in pairs])])
    u = torch.cat([e[:1] * 0, directions, -directions])
    x = c + u[:, :7]
    z = torch.stack([x[:, 2:] + u[:, 7:], x[:, 2:] - u[:, 7:]], 1)
    k = torch.arange(kmax + 1, dtype=c.dtype)[:, None, None]
    y = expanded(
        probe,
        k,
        x[None, :, :2].expand(len(k), -1, -1),
        z[None].expand(len(k), -1, -1, -1),
    )
    plus, minus = y[:, 1:].chunk(2, 1)
    slope = (plus[:, :7] - minus[:, :7]) / (2 * eps)
    sec = (plus + minus - 2 * y[:, :1]) / (2 * eps**2)
    coeff = torch.stack(
        [
            sec[:, i] if i == j else sec[:, 12 + t] - sec[:, i] - sec[:, j]
            for t, (i, j) in enumerate(pairs)
        ],
        1,
    )
    coeff[:2, 28:] = 0  # no neighbor contrasts with fewer than two neighbors
    return torch.cat([y[:, :1], slope, coeff], 1).to(g.emb.weight).contiguous()


def restrict(tab, variant):
    x = tab.clone()
    if variant == "curvature":
        x[:, 36:] = 0
    elif variant == "spread":
        x[:, 8:36] = 0
    elif variant == "diagonal":
        for t, (i, j) in enumerate(PAIRS + COV):
            if i != j:
                x[:, 8 + t] = 0
    elif variant == "variance":
        for t, (i, j) in enumerate(COV):
            if i != j:
                x[:, 36 + t] = 0
    elif variant == "first":
        x[:, 8:] = 0
    elif variant not in ("quad", "unanchored"):
        raise ValueError(variant)
    return x


class Polynomial(LocalGraph):
    def __init__(self, net, cfg, p, obs, mode):
        super().__init__(net, cfg, p, obs, mode)
        self.table, self.center, self.variant = cfg.poly

    def spatial(self, p, v, a, i, exact=None):
        if i:
            return super().spatial(p, v, a, i, exact)
        from kernel_v14 import evaluate

        return evaluate(
            p,
            v,
            a,
            self.tables[0],
            self.table,
            self.center,
            self.residual[0],
            exact,
            self.variant != "unanchored",
        )
