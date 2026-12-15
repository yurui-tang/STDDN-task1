"""Factor out the trained history student. All methods use the frozen LSTM every step."""
import argparse
from pathlib import Path
import json
import torch
from benchmark_topology import execute
from benchmark_clock_v6 import load, setup, metadata, sha
from benchmark_depth_v5 import fresh_batch
from benchmark_state_v7 import score, digest, verify_injected
from benchmark_v8 import near_metrics
from chart_v12 import compile_tables
from models.st_model import _observation_flags, _new_pedestrian_flags


class ExactHistory:
    """Use the same LSTM output already produced on anchor frames, recompute otherwise."""

    def __init__(self, net):
        self.net = net
        self.ready = None

        def cache(module, inputs, out):
            assert self.ready is None
            self.ready = out

        self.hook = net.lstm_output.register_forward_hook(cache)

    def __call__(self, flat):
        if self.ready is not None:
            out = self.ready
            self.ready = None
            return out
        net = self.net
        h = flat.unflatten(-1, (-1, net.history_encoder.in_features))
        x = net.dropout1(net.relu1(net.history_encoder(h)))
        _, (last, _) = net.history_LSTM(x.flatten(0, 1))
        # Calling forward directly avoids the anchor-only output hook.
        return net.lstm_output.forward(last.view(*h.shape[:2], -1))

    def close(self):
        self.hook.remove()
        assert self.ready is None


@torch.inference_mode()
def experiment(args):
    tr, scene, start = load(args.dataset)
    tr.injection = "window"
    cfg = setup(tr, args.dataset, "fixed", "window", 12)
    data = fresh_batch(tr, scene)
    inj = _observation_flags(data, cfg, _new_pedestrian_flags(data))[0].bool()
    inj[: start + 1] = False
    net = tr.model.pre_model
    cfg.charts = compile_tables(net, cfg)
    meta = metadata(tr, scene, start, args)
    meta.update(
        digest=digest(scene), dt=scene.time_unit, history="original LSTM every frame"
    )
    for f in [
        "exact_history_v12.py",
        "benchmark_topology.py",
        "chart_kernel.py",
        "chart_v12.py",
        "topology_v9.py",
        "response_v11.py",
        "benchmark_state_v7.py",
        "benchmark_v8.py",
    ]:
        meta["source"][f] = sha(f)
    methods = [
        "live",
        "response_12",
        "degree_12",
        "linear_12",
        "retain_12",
        "retain_24",
        "plain_12",
    ]
    refs = {}
    times = {m: [] for m in methods}
    paths = {}
    for rep in (-1, 0, 1):
        shift = (rep + 2 * args.rep) % len(methods)
        for m in methods[shift:] + methods[:shift]:
            if m != "live":
                cfg.proxy = ExactHistory(net)
            try:
                traj, st, sec, arr = execute(tr, scene, start, m, 12)
            finally:
                if m != "live":
                    cfg.proxy.close()
            verify_injected(scene, arr, inj)
            times[m].append(sec)
            if rep == -1:
                refs[m] = (traj.position.clone(), traj.mask_p.clone())
                paths[m] = st["neighbor_updates"]
            else:
                assert paths[m] == st["neighbor_updates"]
                for a, b in zip(refs[m], (traj.position, traj.mask_p)):
                    torch.testing.assert_close(a, b, atol=0, rtol=0, equal_nan=True)
    refs["full"] = refs["live"]
    metrics = score(scene, start, refs)
    near_metrics(scene, start, refs, metrics)
    for m in methods:
        print(m, times[m], metrics[m]["drift"] * 100, flush=True)
    with (Path(args.output) / f"{args.dataset}_{args.rep}.json").open("x") as f:
        json.dump(
            dict(meta=meta, paths=paths, seconds=times, metrics=metrics),
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("output")
    p.add_argument("rep", type=int)
    experiment(p.parse_args())
