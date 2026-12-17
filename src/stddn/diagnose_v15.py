"""Replay the worst common point and the first discrete transition, outside timing."""

from pathlib import Path
import sys
import json
import torch
from benchmark_clock_v6 import load, setup
from interventions_v8 import load_clip
from benchmark_topology import execute
from poly_v14 import CENTER, Polynomial, compile_poly
from controls_v14 import FreeGraph
from chart_v12 import LocalGraph, compile_tables
from exact_history_v12 import ExactHistory
from topology_v9 import nearest
from transport_v8 import restore
from benchmark_state_v7 import score


@torch.inference_mode()
def main(out):
    torch.set_num_threads(1)
    tr, _, _ = load("gc")
    scene, start = load_clip(tr, "gc", 2040)
    tr.injection = "window"
    cfg = setup(tr, "gc", "fixed", "window", 12)
    net = tr.model.pre_model
    cfg.charts = compile_tables(net, cfg)
    cfg.poly = (
        compile_poly(net.egnn, cfg.topk_ped),
        torch.tensor(CENTER, device="cuda"),
        "quad",
    )
    proxy = restore("records/gc_830.pt")
    results = {}
    saved = {}
    valid = scene.mask_p_pred.bool().clone()
    valid[: start + 1] = False

    def graph(x):
        p = x["pos"]
        v = x["vel"]
        idx = []
        for b, w in zip(p.split(16), v.split(16)):
            ii, m = nearest(
                b, b, w, cfg.topk_ped, cfg.sight_angle_ped, cfg.dist_threshold_ped
            )
            idx.append(ii.masked_fill(~m.bool(), -1).sort(-1).values)
        return torch.cat(idx)

    for name in [
        "live",
        "retain",
        "quad",
        "free",
        "retainX",
        "quadX",
        "freeX",
        "free8",
        "fullSpace",
    ]:
        cfg.spatial_cls = {"retain": LocalGraph, "quad": Polynomial}.get(
            name.rstrip("X"), FreeGraph
        )
        cfg.direct_lstm = name.endswith("X")
        cfg.proxy = ExactHistory(net) if cfg.direct_lstm else proxy
        if name == "fullSpace":
            # Pair the same history student with an exact spatial encoder each step.

            cfg.spatial_cls = Spatial
        try:
            _, _, _, x = execute(
                tr,
                scene,
                start,
                "live"
                if name == "live"
                else "retain_" + ("8" if name == "free8" else "12"),
                12,
            )
        finally:
            if cfg.direct_lstm:
                cfg.proxy.close()
        if name == "live":
            ref = x
            gi = graph(ref)
        saved[name] = {k: w.cpu() for k, w in x.items()}
        gj = graph(x)
        diff = lambda k: (ref[k] - x[k]).norm(dim=-1)
        d = diff("pos") * 1000
        e = diff("acc")
        vv = diff("vel")
        ok = valid & d.isfinite()
        d = d.masked_fill(~ok, -1)
        i, j = divmod(int(d.argmax()), d.size(1))
        changes = ok & (gi != gj).any(-1)
        jj = changes[: i + 1, j].nonzero().flatten().tolist()

        def state(t):
            return [
                t,
                round(float(d[t, j]), 6),
                round(float(vv[t, j]), 7),
                round(float(e[t, j]), 7),
                gi[t, j].tolist(),
                gj[t, j].tolist(),
            ]

        event = int(e[: i + 1, j].nan_to_num().argmax())
        m = score(
            scene,
            start,
            {"full": (ref["pos"], ref["mask"]), name: (x["pos"], x["mask"])},
        )[name]
        results[name] = dict(
            mm=m["drift"] * 1000,
            peak=float(d[i, j]),
            t=i,
            j=j,
            graph_change_all=int(changes.sum()),
            changes=jj,
            peak_acc_t=event,
            trace=[
                state(t)
                for t in range(max(start, event - 8), min(event + 7, len(d)))
                if ok[t, j]
            ],
        )
        print(name, list(results[name].values())[:8], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gc2040.json").write_text(json.dumps(results, indent=1, allow_nan=False))
    torch.save(saved, out / "gc2040.pt")


class Spatial(FreeGraph):
    def __init__(self, net, cfg, p, obs, mode):
        super().__init__(net, cfg, p, obs, mode)
        self.cfg = cfg
        self.t = p.new_zeros(1, p.shape[1], 3)
        self.t[..., 2] = 1

    def spatial(self, p, v, a, i, exact=None):
        cfg = self.cfg
        ix, mask = nearest(
            p, p, v, cfg.topk_ped, cfg.sight_angle_ped, cfg.dist_threshold_ped
        )
        return self.net.egnn(
            [torch.cat([p, v, a], -1), mask, ix], self.t, trim_terminal=True
        )

    def advance(self, history, p, v, a, refresh):
        y = self.spatial(p, v, a, 0)
        if len(self.tables) > 1:
            obs = self.refs[1]
            cfg = self.cfg
            oi, om = nearest(
                p, obs, v, cfg.topk_obs, cfg.sight_angle_obs, cfg.dist_threshold_obs
            )
            ob = self.net.egnn_obs(
                [torch.cat([p, v, a], -1), obs, om, oi], self.t, trim_terminal=True
            )
            y = torch.cat((y, ob), -1)
        estimate = self.proxy(history.flatten(-2))
        if refresh:
            net = self.net
            z = net.dropout1(net.relu1(net.history_encoder(history)))
            _, (last, _) = net.history_LSTM(z.flatten(0, 1))
            h = net.lstm_output(last.view(*history.shape[:2], -1))
            self.base.copy_(h - estimate)
        else:
            h = estimate + self.base
        return torch.cat((h, y) if self.first else (y, h), -1)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
