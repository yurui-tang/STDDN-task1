"""Stronger spatial baselines. Closed-form ridge using the original training split only."""

from pathlib import Path
import time
import torch
import yaml
from benchmark_clock_v6 import sha
from check_v14 import states
from data.data import RawData


@torch.no_grad()
def calibrate(net, cfg, prior):
    torch.cuda.synchronize()
    begin = time.perf_counter()
    split = yaml.safe_load(Path(cfg.data_config).read_text())
    assert not set(split["train"]) & set(split["valid"])
    info = dict(
        files={p: sha(p) for p in split["train"]},
        split=sha(cfg.data_config),
        ridge=1.0,
        stride=5,
    )
    gram = torch.zeros(len(prior), 51, 51 + prior.size(-1), dtype=torch.float64)
    for name in split["train"]:
        d = RawData()
        d.load_trajectory_data(name, cfg.grid_size)
        for b in range(0, len(d.position), 80):
            p, v, a = [
                u[b : b + 80 : 5].cuda()
                for u in (d.position, d.velocity, d.acceleration)
            ]
            if p.size(1) < cfg.topk_ped:
                continue
            _, x, k, ids, mask = states(p, v, a, cfg.charts[0])
            t = p.new_zeros((*p.shape[:2], 3))
            t[..., 2] = 1.0
            y = net.egnn([torch.cat([p, v, a], -1), mask, ids], t, trim_terminal=True)
            valid = (
                torch.isfinite(x).all(-1)
                & torch.isfinite(y).all(-1)
                & torch.isfinite(p).all(-1)
            )
            h = torch.cat([x, y], -1)[valid].cpu().double()
            groups = k[valid].cpu()
            for j in range(len(prior)):
                z = h[groups == j]
                gram[j] += z[:, :51].T @ z
    tables = {}
    info["samples"] = gram[:, 0, 0].int().tolist()
    assert sum(info["samples"]) > 0
    for kind, size in [("linearfit", 8), ("meanfit", 36), ("fit", 51), ("hybrid", 51)]:
        base = prior.detach().cpu().double()
        if kind != "hybrid":
            base.zero_()
        h = gram[:, :size, :size] + torch.eye(size)[None] * info["ridge"]
        rhs = gram[:, :size, 51:] + base[:, :size] * info["ridge"]
        w = torch.linalg.solve(h, rhs)
        base[:, :size] = w
        table = torch.where(gram[:, 0, 0, None, None] > 0, base, prior.cpu().double())
        assert torch.isfinite(table).all()
        tables[kind] = table.to(prior).contiguous()
    torch.cuda.synchronize()
    info["seconds"] = time.perf_counter() - begin
    return tables, info
