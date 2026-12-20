from pathlib import Path
from statistics import median
import sys, numpy as np
from audit_v20 import read, dump, check_paths, audit


def check(root, out):
    late = root / "late"
    rows = []
    summary = []
    events = []
    proof = []
    labels = ["live", "base", "lift", "pool", "birth"]
    for mode in ["entry", "window"]:
        ref = "lmain" if mode == "window" else "entry"
        prior = read(root / ref / "eth_0.json")
        ph = "timed_" + mode
        times = {k: [] for k in labels}
        for rep in range(5):
            p = late / ph / f"eth_{rep}.json"
            v = read(p)
            meta = v["meta"]
            args = meta["settings"]
            assert (
                meta["digest"] == prior["meta"]["digest"]
                and meta["checkpoint"] == prior["meta"]["checkpoint"]
            )
            assert (
                meta["student"]
                == read(late / (mode + "1901") / "lategate_0.json")["meta"]["student"]
            )
            assert (
                args["protocol"] == mode
                and args["seed"] == 1901
                and args["rep"] == rep
                and args["phase"] == ph
                and args["external"] is None
            )
            assert (
                len(v["samples"]) == 10
                and args["rounds"] == 1
                and meta["record"] == "eth"
            )
            check_paths(v)
            if rep == 0:
                stats = v["metrics"]
                src = meta["source"]
                paths = v["paths"]
                with (
                    np.load(p.with_suffix(".npz")) as tr,
                    np.load(root / ref / "eth_0.npz") as prev,
                ):
                    audit(root, ph, "eth", tr, v, events, proof, None)
                    for k in ["live", "base", "valid", "injection", "label"] + (
                        ["lift"] if mode == "window" else []
                    ):
                        assert np.array_equal(tr[k], prev[k], equal_nan=True), k
            assert (
                v["metrics"] == stats and meta["source"] == src and v["paths"] == paths
            )
            for rnd in (-1, 0):
                actual = [x for x in v["samples"] if x[0] == rnd]
                assert {x[2] for x in actual} == set(labels)
                order = labels if (rep + rnd) % 2 == 0 else labels[::-1]
                i = (rep * 3 + 1 + rnd) % 5
                assert [x[2] for x in actual] == order[i:] + order[:i]
                for r, rank, k, t in actual:
                    assert t > 0
                    rows.append(
                        dict(
                            protocol=mode,
                            rep=rep,
                            round=r,
                            rank=rank,
                            method=k,
                            seconds=t,
                        )
                    )
                    if rnd == 0:
                        times[k].append(1000 * t)
        for k in labels:
            s = stats[k]
            u = times[k]
            m = median(u)
            summary.append(
                dict(
                    protocol=mode,
                    method=k,
                    ms=m,
                    min_ms=min(u),
                    max_ms=max(u),
                    mm=s["drift"] * 1000,
                    mae=s["mae"],
                    peak=s["peak_mm"],
                    calls=len(paths[k]["history"]),
                    speedup=median(times["live"]) / m,
                    vs_base_pct=100 * (m / median(times["base"]) - 1),
                    wins_base=sum(x < y for x, y in zip(u, times["base"])),
                    wins_live=sum(x < y for x, y in zip(u, times["live"])),
                )
            )
            print(
                mode,
                k,
                round(m, 3),
                round(summary[-1]["speedup"], 3),
                round(summary[-1]["mm"], 4),
                summary[-1]["wins_base"],
                flush=True,
            )
    assert len(rows) == 100 and len(summary) == 10
    out.mkdir(exist_ok=True, parents=True)
    for n, v in [
        ("timing_eth", summary),
        ("timing_eth_samples", rows),
        ("timing_eth_events", events),
    ]:
        dump(out, n, v)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
