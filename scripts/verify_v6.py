"""Check V6 raw evidence offline with Python's standard library. Run without -O."""

import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1] / "docs" / "measured_results"
CLOCKS = {}


def read(folder, name):
    p = ROOT / folder / (name + ".json")
    d = json.loads(p.read_text(encoding="utf-8"))

    def check(x):
        if isinstance(x, float):
            assert isfinite(x), p
        if isinstance(x, list):
            for y in x:
                check(y)
        if isinstance(x, dict):
            for y in x.values():
                check(y)

    check(d)
    return d


def same_count(rows, names):
    assert len({rows[k]["calls"] for k in names}) == 1


def check_scene(d, period):
    jobs = {}
    for name in ["approach", "controls", "distance", "legacy", "phases", "screen"]:
        data = read("v6", f"{d}_{name}")
        meta = data["meta"]
        cfg = meta["settings"]
        assert cfg["dataset"] == d and cfg["mode"] == (
            "entry" if name == "legacy" else "window"
        )
        rows = data["samples"]
        assert len(rows) == len(cfg["methods"]) * (cfg["rounds"] + cfg["warmup"])
        assert {(r["round"], r["method"]) for r in rows} == {
            (i, m) for i in range(-cfg["warmup"], cfg["rounds"]) for m in cfg["methods"]
        }
        assert all(
            r["seconds"] > 0 and (r["round"] < 0 or r["missing_after"] == 0)
            for r in rows
        )
        jobs[name] = data
    assert len({j["meta"]["checkpoint"] for j in jobs.values()}) == 1
    controls = jobs["controls"]["comparisons"]
    for pair in ["old__reference", "dense__reference_dense"]:
        assert len(controls[pair]) == 6 and all(
            v["exact"] for v in controls[pair].values()
        )
    assert controls["full__baseline"]["pos"]["exact"]
    assert all(
        v["exact"] for v in jobs["screen"]["comparisons"]["old__corrected"].values()
    )
    main = jobs["approach"]
    CLOCKS[d] = main["meta"]["source"]["refresh_clock.py"]
    rows = {r["method"]: r for r in main["samples"] if r["round"] == 0}
    same_count(rows, ["fixed", "budget", "approach"])
    phases = jobs["phases"]["samples"]
    assert len(phases) == period and {r["method"] for r in phases} == {
        f"phase{i}" for i in range(period)
    }
    assert phases[0]["mae"] == rows["fixed"]["mae"]
    for k in ["fixed", "budget", "approach"]:
        r = rows[k]
        assert r["calls"] == len(r["refresh_frames"]) and r["period"] == period
        assert all(
            s["mae"] == r["mae"] and s["calls"] == r["calls"]
            for s in main["samples"]
            if s["method"] == k and s["round"] == 1
        )
        tied = [p for p in phases if p["calls"] == r["calls"]]

        def beats(group):
            return sum(r["mae"] < p["mae"] for p in group)

        gap = jobs["distance"]["comparisons"][k + "__teacher_distance"]["mean"]
        print(
            f"{d} {k} calls={r['calls']} MAE={r['mae']:.6f} FDE={r['fde']:.6f} collision={r['collision']:.0f} vs full={gap:.6f} beats {beats(phases)}/{period} phases ({beats(tied)}/{len(tied)} tied)"
        )
    if d == "eth":
        assert (
            rows["budget"]["refresh_frames"]
            == rows["fixed"]["refresh_frames"]
            == rows["approach"]["refresh_frames"]
        )
        return
    branches = read("v6", f"{d}_trials")
    assert branches["meta"]["checkpoint"] == main["meta"]["checkpoint"]
    trials = branches["trials"]
    assert len(trials) == len({r["t"] for r in trials}) == 12
    for trial in trials:
        c = trial["calls"]
        assert (
            trial["t"] < trial["next_tick"]
            and c["fixed"] == c["move"] == c["extra"] - 1
        )
    for group in ["new", "neighbor", "all"]:
        valid = [
            t["horizons"]["24"][group] for t in trials if group in t["horizons"]["24"]
        ]
        x, y = [mean(v[k]["mae"] for v in valid) for k in ("fixed", "move")]
        print(f"  {group} n={len(valid)} MAE {x:.6f} -> {y:.6f}")


def check_tradeoff(d):
    split = read("v6", d + "_split")
    sweep = read("v6", d + "_tradeoff")
    assert (
        sweep["meta"]["checkpoint"]
        == split["meta"]["checkpoint"]
        == read("v6", d + "_approach")["meta"]["checkpoint"]
    )
    rows = {r["method"]: r for r in split["samples"]}
    same_count(rows, ["fixed", "graph1", "graph4", "graph8", "budget", "budget_graph1"])
    assert rows["budget"]["refresh_frames"] == rows["budget_graph1"]["refresh_frames"]
    assert len(sweep["samples"]) == 36
    by_method = {}
    for name in sweep["meta"]["settings"]["methods"]:
        samples = [r for r in sweep["samples"] if r["method"] == name]
        assert [v["round"] for v in samples] == [-1, 0, 1, 2]
        warm, *timed = samples
        assert all(
            v["seconds"] > 0 and v["missing_after"] == 0 and v["mae"] == timed[0]["mae"]
            for v in timed
        )
        gap = sweep["comparisons"][name + "__teacher_distance"]["mean"]
        if name in rows:
            assert rows[name]["mae"] == timed[0]["mae"]
            assert gap == split["comparisons"][name + "__teacher_distance"]["mean"]
        by_method[name] = (median(r["seconds"] for r in timed), gap, timed[0]["mae"])
    for name in ["graph1", "graph4", "graph8"]:
        assert rows[name]["refresh_frames"] == rows["fixed"]["refresh_frames"]
        assert rows[name]["history_calls"] > rows["fixed"]["history_calls"]
        t, gap, mae = by_method[name]
        feasible = {
            k: v for k, v in by_method.items() if k.startswith("fixed") and v[0] <= t
        }
        best = min(feasible, key=lambda k: feasible[k][1]) if feasible else None
        print(
            d,
            name,
            "seconds,shift,MAE",
            *[round(x, 6) for x in (t, gap, mae)],
            "best fixed shift within time",
            best,
            feasible.get(best),
        )


def check_training(d):
    ckpt = read("v6", f"{d}_approach")["meta"]["checkpoint"]
    for job, steps in [("joint", 3), ("sequence", 10)]:
        data = read("v6", f"{d}_{job}")
        assert data["checkpoint"] == ckpt and data["settings"]["dataset"] == d
        assert [r["round"] for r in data["samples"]] == list(range(-1, steps))
        timed = data["samples"][1:]
        modes = ["original", "direct", "grid"] + (
            ["repeat"] if job == "sequence" else []
        )
        for i, r in enumerate(timed):
            m = r["methods"]
            assert set(m) == set(modes) and r["shape"][:2] == [2, 10]
            assert (
                m["grid"]["grid"]["requests"] > m["grid"]["grid"]["projections"] == 21
            )
            for k in modes:
                assert m[k]["seconds"] > 0
                if job == "sequence":
                    assert m[k]["adam_step"] == i + 1
                    assert m[k]["loss"] == m["original"]["loss"]
                else:
                    assert m[k]["loss"] == m["original"]["loss"]
        reduce = median if job == "joint" else sum
        times = {k: reduce(r["methods"][k]["seconds"] for r in timed) for k in modes}
        print(
            d,
            job,
            "times",
            {k: round(v, 5) for k, v in times.items()},
            "speedup",
            round(times["original"] / times["grid"], 4),
            "vs direct",
            round(times["direct"] / times["grid"], 4),
        )
        for k in modes[1:]:
            delta = [r["methods"][k]["delta"] for r in timed]
            loss = [
                abs(
                    r["methods"][k]["loss"]["loss"]
                    - r["methods"]["original"]["loss"]["loss"]
                )
                / max(1e-12, abs(r["methods"]["original"]["loss"]["loss"]))
                for r in timed
            ]
            print(
                "  ",
                k,
                "max relative loss/grad/param, max abs param",
                *[
                    "%.3g" % v
                    for v in (
                        max(loss),
                        max(z["grad"]["relative_l2"] for z in delta),
                        max(z["param"]["relative_l2"] for z in delta),
                        max(z["param"]["max_abs"] for z in delta),
                    )
                ],
            )


def check_spdiff(d, frames, people, steps, confirm=True):
    def load(job):
        a = read("spdiff", f"{d}_{job}")
        assert a["args"]["dataset"] == d and len(a["checkpoint"]) == 64
        if job != "train":
            assert a["steps"] == steps and a["shape"] == [frames, people, 2]
        return a

    s = load("sample")
    tr = load("train")
    assert (
        tr["source"] == s["checkpoint"]
        and len(s["train_loss"]) == 150
        and len(tr["loss_sum"]) == 300
    )
    assert tr["frames"] == 10 and len(set(tr["train"])) == 3
    pairs = tr["paired"]
    assert [p["round"] for p in pairs] == [-1, 0, 1, 2]
    assert all(
        0 < p["matching_gradients"] <= p["matching_parameters"]
        and p["shape"][:2] == [8, 10]
        for p in pairs
    )
    a, b = [median(z[k] for z in pairs[1:]) for k in ["original", "direct"]]
    print(f"{d} SPDiff training median seconds {a:.5f} -> {b:.5f}, ratio {a / b:.3f}")
    assert len(s["samples"]) == 72
    frameset = {z["frame"] for z in s["samples"]}
    assert len(frameset) == 6
    for m in ("original", "history", "serial", "batched"):
        ss = [z for z in s["samples"] if z["method"] == m]
        assert {(z["frame"], z["round"]) for z in ss} == {
            (f, i) for f in frameset for i in range(3)
        }
        assert all(
            z["finite_diff"] == 0 and z["compared"] > 0 and z["valid_max"] < 1e-4
            for z in ss
        )
        print(f"  {m} median ms {median(z['seconds'] for z in ss) * 1000:.4f}")
    groups = {}
    jobs = ["transfer", "extended"] + (["seed778", "seed779"] if confirm else [])
    for job in jobs:
        data = load(job)
        assert data["files"]["refresh_clock.py"] == CLOCKS[d]
        assert data["checkpoint"] == (s if job == "transfer" else tr)["checkpoint"]
        assert data["seed"] == (int(job[4:]) if job.startswith("seed") else 777)
        rows = {r["method"]: r for r in data["samples"]}
        assert len(rows) == len(data["samples"]) == (9 if job == "extended" else 4)
        assert rows["full"]["calls"] == frames - data["start"]
        assert len({x["scored"] for x in rows.values()}) == 1
        for k, r in rows.items():
            assert 0 < r["coverage"] <= 1 and r["seconds"] > 0
            if k not in ("full", "heading_control"):
                assert (
                    len(set(r["refresh_frames"])) == r["calls"]
                    and r["refresh_frames"][0] == data["start"]
                )
        if job in ("transfer", "extended"):
            same_count(rows, ["fixed", "budget", "approach"])
        if job != "transfer":
            same_count(rows, ["fixed", "graph24", "graph_budget"])
            assert rows["graph24"]["refresh_frames"] == rows["fixed"]["refresh_frames"]
        if job == "extended":
            assert (
                rows["heading_control"]["mean_shift"]
                == rows["heading_control"]["mask_changes"]
                == 0
            )
            assert (
                rows["budget"]["refresh_frames"]
                == rows["graph_budget"]["refresh_frames"]
            )
            assert rows["fixed4"]["refresh_frames"] == rows["graph4"]["refresh_frames"]
        groups[job] = rows
    for run, job in [("rollout", "transfer"), ("reverse", "extended")]:
        report = load(run)
        assert report["checkpoint"] == (s if run == "rollout" else tr)["checkpoint"]
        assert [z["round"] for z in report["samples"]] == [-1, 0]
        r = report["samples"][1]
        assert r["order"] == (
            ["original", "batched"] if run == "rollout" else ["batched", "original"]
        )
        assert isclose(r["speedup"], r["original"]["seconds"] / r["batched"]["seconds"])
        assert r["batched"]["mae"] == groups[job]["full"]["mae"]
        assert (
            r["original"]["scored"]
            == r["batched"]["scored"]
            == groups[job]["full"]["scored"]
        )
        print(
            f"  {run} {r['speedup']:.3f}x, delta MAE {r['batched']['mae'] - r['original']['mae']:.7g}, mean shift {r['mean_position_difference']:.7g}, mask diff {r['mask_diff']}"
        )
    tests = [rows for name, rows in groups.items() if name != "transfer"]
    for k in ("full", "fixed", "graph24", "graph_budget"):
        print(
            " ",
            k,
            "mean MAE, shift, coverage, median seconds",
            *[
                round(mean(row[k][v] for row in tests), 6)
                for v in ("mae", "mean_shift", "coverage")
            ],
            round(median(row[k]["seconds"] for row in tests), 4),
        )
    print(
        "  graph24 closer than fixed:",
        sum(r["graph24"]["mean_shift"] < r["fixed"]["mean_shift"] for r in tests),
        "/",
        len(tests),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    for scene, period in [("gc", 24), ("ucy", 24), ("eth", 16), ("hotel", 64)]:
        check_scene(scene, period)
        check_training(scene)
        check_tradeoff(scene)
    check_spdiff("gc", 750, 166, 10)
    check_spdiff("ucy", 676, 107, 50)
    print("All archived checks passed")
