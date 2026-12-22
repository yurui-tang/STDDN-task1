"""Recompute exploratory guard metrics, and audit matched decisions at a fixed count."""
from pathlib import Path
import argparse
from statistics import mean, median
import numpy as np
from check_x23 import SCENES, SEEDS, FIELDS, read, emit


def verify(root, out, traces):
    out.mkdir(exist_ok=True, parents=True)
    results = []
    all_times = []
    raw = []
    summary = []
    sources = set()
    for arch in ("tf", "sl"):
        for scene in SCENES:
            key = f"{arch}_{scene}"
            runs = [read(root / f"guard_{key}_{i}.json") for i in range(5)]
            q = runs[0]["quality"]
            assert len(q) == 15
            events = runs[0]["events"]
            assert events[0]
            starts = np.flatnonzero(events).tolist() + [len(events)]
            if traces:
                z = np.load(root / f"risk_{key}.npz")
                tr = np.load(root / f"traces_{key}.npz")
                truth = tr["truth"]
                valid = tr["valid"]
            for i, x in enumerate(runs):
                sources.add(x["src"])
                assert x["events"] == events and x["rep"] == i
                assert (
                    len(x["timing"]) == 8 and x["arch"] == arch and x["scene"] == scene
                )
                for j, r in enumerate(x["timing"]):
                    assert r["ms"] > 0 and bool(r["warm"]) == (j < 4)
                    all_times.append(
                        dict(
                            arch=arch,
                            scene=scene,
                            rep=i,
                            ordinal=j,
                            **{
                                f: r[f]
                                for f in [
                                    "tag",
                                    "ms",
                                    "warm",
                                    "trials",
                                    "calls",
                                    "rejected",
                                ]
                            },
                        )
                    )
                    if r["tag"] in ["5", "15"]:
                        assert r["trials"] - r["rejected"] + r["calls"] == len(events)
                        assert r["clock"] == next(
                            s["clock"]
                            for s in q
                            if s["seed"] == 2301 and s["tag"] == r["tag"]
                        )
                    if not r["warm"] and r["tag"] != "live":
                        qs = next(
                            s for s in q if s["seed"] == 2301 and s["tag"] == r["tag"]
                        )
                        assert r["calls"] == qs["calls"]
                        np.testing.assert_allclose(
                            [r[f] for f in FIELDS],
                            [qs[f] for f in FIELDS],
                            rtol=1e-5,
                            atol=0.001,
                        )
            for r in q:
                tag = r["tag"]
                seed = r["seed"]
                if tag != "base":
                    bits = r["clock"]
                    assert sum(bits) == r["calls"] and len(bits) == len(events)
                    assert (
                        max(np.diff(np.flatnonzero(bits).tolist() + [len(bits)])) <= 4
                    )
                    for u, v in zip(starts, starts[1:]):
                        assert bits[u]
                        if tag.startswith("even"):
                            peer = next(
                                s
                                for s in q
                                if s["tag"] == tag[4:] and s["seed"] == seed
                            )
                            count = sum(peer["clock"][u:v])
                            assert sum(bits[u:v]) == count
                            assert np.flatnonzero(bits[u:v]).tolist() == [
                                k * (v - u) // count for k in range(count)
                            ]
                if traces:
                    a = z[f"{tag}_{seed}"]
                    assert np.array_equal(a[~valid], truth[~valid])
                    if tag == "base":
                        np.testing.assert_array_equal(a, tr[f"phase_4_{seed}"])
                    d = (
                        np.linalg.norm(a[valid, :2] - tr["ref"][valid, :2], axis=1)
                        * 1000
                    )
                    vid = np.linalg.norm(a[valid, :2] - truth[valid, :2], axis=1).mean()
                    np.testing.assert_allclose(
                        [d.mean(), *np.percentile(d, [95, 99, 100]), vid],
                        [r[f] for f in FIELDS],
                        rtol=3e-5,
                        atol=0.002,
                    )
                raw.append(
                    dict(
                        arch=arch,
                        scene=scene,
                        **{
                            f: r[f]
                            for f in [
                                "tag",
                                "seed",
                                "calls",
                                "trials",
                                "rejected",
                                *FIELDS,
                            ]
                        },
                    )
                )
            if traces:
                z.close()
                tr.close()

            def lat(tag):
                return [
                    r["ms"]
                    for x in runs
                    for r in x["timing"]
                    if not r["warm"] and r["tag"] == tag
                ]

            live = lat("live")
            assert len(live) == 5
            for tag in ("base", "5", "even5", "15", "even15"):
                samples = lat(tag)
                timed = not tag.startswith("even")
                assert len(samples) == (5 if timed else 0)
                ms = median(samples) if timed else None
                ts = [s for s in q if s["tag"] == tag]
                assert sorted(s["seed"] for s in ts) == list(SEEDS)
                results.append(
                    dict(
                        arch=arch,
                        scene=scene,
                        tag=tag,
                        live_ms=median(live),
                        ms=ms,
                        speed=median(live) / ms if timed else None,
                        wins=sum(a < b for a, b in zip(samples, live))
                        if timed
                        else None,
                        **{f: mean(s[f] for s in ts) for f in ["calls", *FIELDS]},
                        worst_mm=max(s["max_mm"] for s in ts),
                    )
                )
        for tag in ("base", "5", "even5", "15", "even15"):
            g = [s for s in results if s["arch"] == arch and s["tag"] == tag]
            full = mean(s["live_ms"] for s in g)
            timed = not tag.startswith("even")
            ms = mean(s["ms"] for s in g) if timed else None
            rec = dict(
                arch=arch,
                tag=tag,
                live_ms=full,
                ms=ms,
                speed=full / ms if timed else None,
                wins=sum(s["wins"] for s in g) if timed else None,
                calls=sum(s["calls"] for s in g),
                **{f: mean(s[f] for s in g) for f in FIELDS},
                worst_mm=max(s["worst_mm"] for s in g),
            )
            summary.append(rec)
            print(
                arch,
                tag,
                *(
                    round(rec[k], 3) if rec[k] != None else "-"
                    for k in [
                        "live_ms",
                        "ms",
                        "speed",
                        "calls",
                        "mm",
                        "p99_mm",
                        "worst_mm",
                        "video_m",
                    ]
                ),
            )
    assert len(sources) == 1 and len(all_times) == 320 and len(raw) == 120
    for name, records in [
        ("guard_macro", summary),
        ("guard_scenes", results),
        ("guard_runs", raw),
        ("guard_times", all_times),
    ]:
        emit(out / f"{name}.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--traces", action="store_true")
    args = p.parse_args()
    verify(args.root, args.out, args.traces)
