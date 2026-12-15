"""Keep every marginal fixed, change the assignment of acceleration to distance."""

import argparse
import json
from pathlib import Path
import torch
from benchmark_clock_v6 import load, sha
from chart_v12 import compile_tables
from poly_v14 import compile_poly, restrict
from check_v14 import states


@torch.inference_mode()
def swap(d, out):
    torch.set_num_threads(1)
    tr, _, _ = load(d)
    net, cfg = tr.model.pre_model, tr.model.config
    params = compile_tables(net, cfg)[0]
    tab = compile_poly(net.egnn, cfg.topk_ped)
    simple = restrict(tab, "variance")
    grid = torch.cartesian_prod(
        tab.new_tensor([0.05, 0.1, 0.25, 0.5, 0.75, 1.0]),
        tab.new_tensor([0.02, 0.05, 0.1, 0.2, 0.3]),
    )
    r, b = grid.T
    p = tab.new_zeros(len(r), 6, 2)
    p[:, 3:] = float("nan")
    p[:, 1:3, 0] = 0.8
    p[:, 1, 1] = ((2 - r) ** 2 - 0.64).sqrt()
    p[:, 2, 1] = -((2 + r) ** 2 - 0.64).sqrt()
    v = torch.zeros_like(p)
    v[..., 0] = 1.2
    time = p.new_zeros(len(r), 6, 3)
    time[..., 2] = 1.0

    def eval_env(sign):
        a = v / 3
        a[:, 1, 0] += sign * b
        a[:, 2, 0] -= sign * b
        old, x, k, ix, mask = states(p, v, a, params)
        assert (k[:, 0] == 2).all() and (k[:, 1:] == 0).all()
        h = net.egnn([torch.cat((p, v, a), -1), mask, ix], time, trim_terminal=True)
        return [h[:, 0], old[:, 0], x[:, 0] @ simple[2], x[:, 0] @ tab[2]]

    y = eval_env(1)
    z = eval_env(-1)
    dh, old, diag, new = [t - s for t, s in zip(y, z)]
    assert old.abs().max() < 1e-6 and diag.abs().max() < 1e-6
    errs = torch.stack(
        [
            dh.norm(dim=-1),
            (dh - old).norm(dim=-1),
            (dh - diag).norm(dim=-1),
            (dh - new).norm(dim=-1),
        ],
        1,
    )
    record = dict(
        checkpoint=sha(f"experiments/{cfg.exp_name}/train/best_model.pth"),
        source={
            f: sha(f)
            for f in ["swap_v14.py", "check_v14.py", "poly_v14.py", "test_poly_v14.py"]
        },
        columns=[
            "radius_delta",
            "accel_delta",
            "signal",
            "v12",
            "diagonal_cov",
            "quad",
        ],
        rows=torch.cat([grid, errs], 1).tolist(),
    )
    with (out / f"{d}.json").open("x") as f:
        json.dump(record, f, allow_nan=False)
    print("SWAP", d, errs.mean(0).tolist(), int((errs[:, 3] < errs[:, 2]).sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    swap(a.dataset, a.out)
