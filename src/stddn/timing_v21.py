"""Paired timing supplement on the existing ETH development clip, not external data."""

import argparse, sys, torch
from pathlib import Path
import bench_v18 as core
from quotient_v19 import compile_heads, use_heads


def measure(root, rep, protocol):
    old, meta = core.run_method, core.metadata
    tables = {}

    def record(*a):
        m = meta(*a)
        for file in ["timing_v21.py", "quotient_v19.py", "lift_v20.py", "learn_v19.py"]:
            m["source"][file] = core.sha(file)
        return m

    def method(tr, scene, start, k, models):
        if k in ("base", "live"):
            return old(tr, scene, start, k, models)
        net = tr.model.pre_model
        if net not in tables:
            tables[net] = compile_heads(net)
        with use_heads(net, tables[net]):
            return old(tr, scene, start, k, models)

    try:
        core.run_method, core.metadata = method, record
        core.bench(
            argparse.Namespace(
                d="eth",
                root=str(root / "late"),
                phase="timed_" + protocol,
                rep=rep,
                seed=1901,
                protocol=protocol,
                external=None,
                methods=["live", "base", "lift", "pool", "birth"],
                rounds=1,
            )
        )
    finally:
        core.run_method, core.metadata = old, meta


if __name__ == "__main__":
    torch.set_num_threads(1)
    measure(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
