"""Independent diagnostics on dense STDDN rollouts. Does not affect the simulator."""
import argparse
import copy
import json
from pathlib import Path
import torch
from benchmark_topology import execute
from benchmark_clock_v6 import load, sha
from benchmark_state_v7 import digest
from chart_v12 import compile_tables, tree
from check_chart import reference


def explicit_star(g, x, branches):
    """Expand the homogeneous-background tree, allowing *different* first-hop branches.

    Post-update radius is an independent input, not differentiated through dynamics.
    Each sender has a continuous multiplicity on an identical background message.
    """

    def emb(s, a):
        return g.emb(
            torch.cat((g.encode_v(s), g.encode_a(a), s * 0, s * 0, s * 0 + 1), -1)
        )

    def messages(layer, h, other, r):
        return layer.f_e(torch.cat((h.expand_as(other), other, r), -1))

    def update(layer, h, m):
        return h + layer.f_h(torch.cat((h, m), -1))

    a, b = g.gnn
    d, s, c, r, k = branches.split(1, -1)
    h = emb(x[:, :1], x[:, 1:2])[:, None]
    j = emb(s, c)
    back = emb(s * 0 + 1.2, c * 0 + 0.4)
    first = update(a, h, messages(a, h, j, d).sum(1, keepdim=True))
    sender = update(a, j, k * messages(a, j, back, d * 0 + 2))
    return update(b, first, messages(b, first, sender, r).sum(1, keepdim=True))[:, 0]


def symmetry(model, topk):
    g = copy.deepcopy(model).cpu().double().eval()
    x = torch.tensor([[1.2, 0.4, 2.0, 1.2, 0.4, 2.2, 2.0]], dtype=torch.float64)
    rng = torch.Generator().manual_seed(81)
    out = {}
    for degree in range(2, topk + 1):
        mid = x[:, None, 2:].expand(1, degree, -1)
        center = explicit_star(g, x, mid)
        torch.testing.assert_close(
            center, tree(g, x[:, :1] * 0 + degree, x), atol=1e-12, rtol=1e-12
        )
        z = torch.randn((64, degree, 5), dtype=x.dtype, generator=rng)
        z = z - z.mean(1, keepdim=True)
        z = z / z.abs().amax((1, 2), keepdim=True)
        z[:, :, 2] *= 0.4

        def f(eps):
            return explicit_star(g, x.expand(64, -1), mid + eps * z)

        slope = ((f(1e-5) - f(-1e-5)) / 2e-5).abs().max().item()
        assert slope < 1e-8
        errors = [
            (f(t) - center).norm(dim=-1).mean().item() for t in (0.2, 0.1, 0.05, 0.025)
        ]
        out[degree] = dict(max_slope=slope, mean_error=errors)
    return out


def analyze(err, degree, neighbors, live, lag):
    valid = live.unfold(0, lag + 1, 1).all(-1)
    change = degree[lag:] != degree[:-lag]
    swap = (neighbors[lag:] != neighbors[:-lag]).any(-1) & ~change
    ans = {}
    for label, group in [
        ("change", change),
        ("swap", swap),
        ("same", ~change & ~swap),
        ("all", valid),
    ]:
        select = valid & group
        prev, curr = err[:-lag][select].double(), err[lag:][select].double()
        prev2 = prev.square().sum(-1)
        dot = (curr * prev).sum(-1)
        reset = curr.square().sum(-1)
        keep = (curr - prev).square().sum(-1)
        torch.testing.assert_close(
            reset - keep, 2 * dot - prev2, rtol=1e-10, atol=1e-13
        )
        ans[label] = dict(
            n=len(curr),
            prev2=prev2.sum().item(),
            dot=dot.sum().item(),
            keep=keep.sum().item(),
            reset=reset.sum().item(),
            wins=int((keep < reset).sum()),
        )
    return ans


@torch.inference_mode()
def run(name, folder):
    tr, scene, start = load(name)
    tr.injection = "window"
    traj, _, _, _ = execute(tr, scene, start, "live", 12)
    net = tr.model.pre_model
    params = compile_tables(net, tr.model.config)[0]
    blocks = []
    for pos, vel, acc in zip(
        *(
            x[start:].split(16)
            for x in (traj.position, traj.velocity, traj.acceleration)
        )
    ):
        chart, _, deg, ix, mask = reference(pos, vel, acc, pos, params)
        t = pos.new_zeros((*pos.shape[:-1], 3))
        t[..., 2] = 1
        exact = net.egnn(
            [torch.cat((pos, vel, acc), -1), mask, ix], t, trim_terminal=True
        )
        ids = ix.masked_fill(~mask.bool(), -1).sort(-1).values
        live = pos.isfinite().all(-1)
        assert (chart - exact)[live].isfinite().all()
        blocks.append((exact - chart, deg, ids, live))
    arrays = [torch.cat(parts) for parts in zip(*blocks)]
    output = dict(
        dataset=name,
        scene=digest(scene),
        start=start,
        source={
            k: sha(k)
            for k in [
                "residual_v12.py",
                "models/egnn.py",
                "chart_v12.py",
                "check_chart.py",
                "topology_v9.py",
            ]
        },
        lags={lag: analyze(*arrays, lag) for lag in (1, 4, 8, 12, 24, 48)},
        symmetry=symmetry(net.egnn, params[1]),
    )
    with (folder / f"{name}.json").open("x") as fh:
        json.dump(output, fh, indent=1, allow_nan=False)
    print(name, output["lags"][12])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    run(args.dataset, args.folder)
