"""V20. Reuse the frozen V18 harness and swap compiled projections only outside timing."""
import argparse
import torch
import bench_v18 as core
from quotient_v19 import compile_heads, use_heads

METHODS = "live features_8 base plain wide thin orbit lift lift-delta-16".split()


def run(args):
    original, meta = core.run_method, core.metadata
    tables = {}

    def record(*a):
        obj = meta(*a)
        for f in ("bench_v20.py", "lift_v20.py", "quotient_v19.py"):
            obj["source"][f] = core.sha(f)
        return obj

    def method(tr, scene, start, m, models):
        if m.startswith("old-"):
            from benchmark_clock_v6 import run as classic

            cfg = core.setup(tr, tr.model.config.dataset, "old", tr.injection)
            assert (
                cfg.graph_risk_weight == cfg.safety_risk_weight == 0
                and cfg.position_error_budget == 0.5
            )
            if "dense" in m:
                cfg.risk_check_interval = max(1, cfg.risk_check_interval // 4)
            if "off" in m:
                # Remove only the comparison with the kinematic score; keep events and ageing.
                cfg.position_error_budget = 1e30
            out, st, sec, arr = classic(tr, scene, start)
            ticks = st["history_frames"]
            return out, arr, sec, ticks, st["spatial_frames"], []
        if m.startswith("lift"):
            assert m in ("lift", "lift-delta-16")
        if m.split("-")[0] not in ("fold", "orbit", "thin", "lift"):
            return original(tr, scene, start, m, models)
        net = tr.model.pre_model
        if net not in tables:
            tables[net] = compile_heads(net)
        with use_heads(net, tables[net]):
            return original(tr, scene, start, m, models)

    try:
        core.run_method, core.metadata = method, record
        core.bench(args)
    finally:
        core.run_method, core.metadata = original, meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("d")
    p.add_argument("root")
    p.add_argument("phase")
    p.add_argument("--rep", type=int, default=0)
    p.add_argument("--seed", type=int, default=1901)
    p.add_argument("--protocol", choices=["entry", "window"], default="window")
    p.add_argument("--external", nargs="+")
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--rounds", type=int, default=1)
    torch.set_num_threads(1)
    run(p.parse_args())
