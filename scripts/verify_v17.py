"""Audit V17 from JSON and optionally first-process raw coordinates. Python 3.10+, numpy for --traces."""

from pathlib import Path
import argparse
import csv
import json
import math
import statistics as st

ROOT = Path(__file__).resolve().parents[1]
SCENES = ["gc", "ucy", "eth", "hotel"]
MAIN = "full paper risk early live fixed old spatial both_8 both_12".split()
SAME = "live features_8 both_8 features_12 both_12 features_4 old".split()
VERSIONS = [
    "e0b14c0c47956bbd4335f5e4484537304293507a655db8016f97cfec852649b1",
    "b9abbee7a511a905fcc8e70571c7749b5e029db9ac0e88236552ce72a52d34a3",
]


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def check(x, y, tol=3e-6):
    if not math.isclose(float(x), float(y), rel_tol=1e-5, abs_tol=tol):
        raise AssertionError((x, y))


def identical(x, y):
    import numpy as np

    assert np.array_equal(x, y, equal_nan=True)


def audit_arrays(path, j, kind):
    import numpy as np

    with np.load(path, allow_pickle=False) as f:
        a = dict(f)
    ref = "live" if kind == "matched" else "full"
    valid = a["valid"]
    label = a["label"]
    assert valid.dtype == bool
    assert (
        list(label.shape) == j["meta"]["shape"]
        and not valid[: j["meta"]["start"] + 1].any()
    )
    if kind != "matched":
        if kind == "main":
            assert not (valid & a["injection"]).any()
        assert a["injection"].sum() == j["meta"]["injected"]
        for k, other in [("full", "live"), ("full", "early"), ("risk", "old")]:
            identical(a[k], a[other])
            identical(a[k + "_mask"], a[other + "_mask"])
        if kind == "main":
            identical(a["old"], a["fixed"])
    else:
        with np.load(
            path.parent.parent / "main" / path.name.replace("_0_0", "_0")
        ) as main:
            for k in ["live", "both_8", "both_12", "old", "valid", "label"]:
                identical(a[k], main[k])

    def live(x):
        return np.isfinite(x).all(-1)

    common = valid.copy()
    for k in j["metrics"]:
        common &= live(a[k])
    t = np.arange(len(valid))[:, None]
    last = valid & (t == (valid * t).max(0))

    def norm(v):
        return np.linalg.norm(v, axis=-1)

    # All-method intersection: re-score only co-present people, one count for each unordered pair/frame.
    tt, ii, jj = [], [], []
    for fr in np.where(common.any(axis=1))[0]:
        ids = np.where(common[fr])[0]
        r, c = np.triu_indices(len(ids), 1)
        tt.extend([fr] * len(r))
        ii.extend(ids[r])
        jj.extend(ids[c])
    t1 = np.array(tt)
    i1 = np.array(ii)
    j1 = np.array(jj)

    def near(x):
        return ((x[t1, i1] - x[t1, j1]) ** 2).sum(-1) < 0.25

    truth = near(label)
    for k, m in j["metrics"].items():
        x = a[k]
        p = valid & live(x)
        q = p & live(a[ref])
        assert p.sum() > 0
        assert (int(valid.sum()), int(q.sum()), int(common.sum())) == (
            m["n"],
            m["common_n"],
            m["matched_n"],
        )
        check(p.sum() / valid.sum(), m["coverage"])
        dist = norm(x[q] - a[ref][q])
        check(dist.mean(), m["common_drift"])
        for u, v in zip(np.quantile(dist, [0.5, 0.95, 0.99, 1]) * 1000, m["tail_mm"]):
            check(u, v, 0.002)
        check(norm(x[common] - label[common]).mean(), m["matched_mae"])
        check(norm(x[common] - a[ref][common]).mean(), m["matched_drift"])
        pred = near(x)
        assert (
            int((truth & pred).sum()),
            int((~truth & pred).sum()),
            int((truth & ~pred).sum()),
        ) == (m["tp"], m["fp"], m["fn"])
        if kind != "matched":
            y = a[k + "_filled"]
            mask = a[k + "_mask"]
            identical(x[valid & mask], y[valid & mask])
            assert np.isfinite(y[valid]).all()
            check(norm(y[valid] - label[valid]).mean(), m["mae"])
            check(norm(y[last] - label[last]).mean(), m["fde"])
            check(norm(y[valid] - a[ref + "_filled"][valid]).mean(), m["drift"])
            assert (valid & (mask != a[ref + "_mask"])).sum() == m["mask_diff"]
    return len(j["metrics"])


def clean(v):
    return dict(
        mm=1000 * v["drift"],
        common_mm=1000 * v["common_drift"],
        matched_mm=1000 * v["matched_drift"],
        p99_mm=v["tail_mm"][2],
        peak_mm=v["tail_mm"][3],
        mae=v["mae"],
        fde=v["fde"],
        coverage=100 * v["coverage"],
        matched_mae=v["matched_mae"],
        mask_diff=v["mask_diff"],
        tp=v["tp"],
        fp=v["fp"],
        fn=v["fn"],
        n=v["n"],
        matched_n=v["matched_n"],
    )


def summarise(base, kind, traces=None, nrep=5):
    rounds = {"main": 1, "entry": 0, "matched": 2}[kind]
    reps = 1 if kind == "entry" else nrep
    keys = SAME if kind == "matched" else MAIN
    scenes = {}
    raw = []
    reviewed = 0
    meta = {}
    speeds = {}
    for s in SCENES:
        dataset = []
        times = {k: [] for k in keys}
        counts = {}
        for rep in range(reps):
            fn = f"{s}_0_{rep}" if kind == "matched" else f"{s}_{rep}"
            j = read(base / kind / (fn + ".json"))
            m = j["meta"]
            cfg = m["settings"]
            vals = j["metrics"]
            assert (
                cfg["dataset"],
                cfg["rep"],
                cfg["injection"],
                cfg["rounds"],
                cfg["methods"],
            ) == (s, rep, "entry" if kind == "entry" else "window", rounds, keys)
            assert set(vals) == set(keys) and m["dtype"] == "torch.float32"
            for info in vals.values():
                # The scorer also kept 96-step sums. Re-aggregate those separately from the means.
                blocks = info["blocks"]
                assert sum(v["n"] for v in blocks) == info["n"]
                check(sum(v["mae_sum"] for v in blocks) / info["n"], info["mae"])
                check(sum(v["drift_sum"] for v in blocks) / info["n"], info["drift"])
            if kind != "matched":
                assert m["source"]["unified_v17.py"] in VERSIONS
            desc = {
                i: m[i]
                for i in [
                    "shape",
                    "start",
                    "seed",
                    "dt",
                    "obstacles",
                    "gpu",
                    "torch",
                    "cuda",
                    "triton",
                    "dtype",
                    "checkpoint",
                    "student",
                    "digest",
                ]
            }
            if rep == 0:
                meta[s] = desc
            else:
                assert desc == meta[s]
            if kind != "main":
                prev = read(base / "main" / (s + "_0.json"))
                assert all(desc[i] == prev["meta"][i] for i in desc)
            if kind != "matched":
                assert m["steps"] == m["shape"][0] - m["start"]
                for k in ["full", "live", "early"]:
                    assert vals[k]["drift"] == 0 and vals[k]["mask_diff"] == 0
                assert vals["old"] == vals["risk"]
            if kind == "matched":
                for n in [8, 12]:
                    assert j["paths"][f"features_{n}"] == j["paths"][f"both_{n}"]
                for k in ["live", "old", "both_8", "both_12"]:
                    for field in ["mae", "fde", "drift", "coverage", "tail_mm"]:
                        assert vals[k][field] == prev["metrics"][k][field]
            if rep:
                assert (
                    vals == dataset[0]["metrics"] and j["paths"] == dataset[0]["paths"]
                )
            dataset.append(j)
            if rep == 0 and traces is not None:
                reviewed += audit_arrays(traces / kind / (fn + ".npz"), j, kind)
            assert len(j["samples"]) == (rounds + 1) * len(keys)
            for r in range(-1, rounds):
                shift = (r + rep * 2 + (kind != "matched")) % len(keys)
                batch = [q for q in j["samples"] if q["round"] == r]
                assert [q["method"] for q in batch] == keys[shift:] + keys[:shift]
                for idx, q in enumerate(batch):
                    k = q["method"]
                    t = q["seconds"]
                    assert t > 0 and math.isfinite(t)
                    if kind == "matched":
                        n = m["shape"][0] - m["start"]
                        c = q["calls"]
                        ns = n if k.startswith("both") else c
                        nh = q["history"] if k.startswith("both") else c
                    else:
                        c = q["encoder_calls"]
                        ns = q["spatial_steps"]
                        nh = q["lstm_steps"]
                    if k.startswith("both") or k.startswith("features"):
                        interval = int(k.split("_")[-1])
                        assert nh == sum(
                            i == m["start"] or i % interval == 0
                            for i in range(m["start"], m["shape"][0])
                        )
                    row = dict(
                        phase=kind,
                        scene=s,
                        rep=rep,
                        round=r,
                        order=idx,
                        method=k,
                        seconds=t,
                        encoder_calls=c,
                        space=ns,
                        history=nh,
                    )
                    raw.append(row)
                    counts.setdefault(k, (ns, nh))
                    assert counts[k] == (ns, nh)
            for k in keys:
                if rounds:
                    times[k].append(
                        st.mean(
                            1000 * q["seconds"]
                            for q in j["samples"]
                            if q["round"] >= 0 and q["method"] == k
                        )
                    )
        scenes[s] = {}
        for k in keys:
            v = clean(dataset[0]["metrics"][k])
            v.update(space=counts[k][0], history=counts[k][1])
            if rounds:
                ts = times[k]
                v.update(ms=st.median(ts), lo=min(ts), hi=max(ts), times=ts)
            scenes[s][k] = v
    overall = {}
    for k in keys:
        v = {}
        for field in scenes["gc"][k]:
            if field in ["times", "lo", "hi"]:
                continue
            agg = (
                max
                if field == "peak_mm"
                else sum
                if field
                in ["mask_diff", "tp", "fp", "fn", "n", "matched_n", "space", "history"]
                else st.mean
            )
            v[field] = agg(scenes[s][k][field] for s in SCENES)
        overall[k] = v
    if rounds:
        for b in keys:
            for k in keys:

                def compare(u):
                    return dict(
                        speed=u[b]["ms"] / u[k]["ms"],
                        saved=100 * (1 - u[k]["ms"] / u[b]["ms"]),
                    )

                result = compare(overall)
                result["scene"] = {}
                for s in SCENES:
                    u = scenes[s]
                    result["scene"][s] = compare(u)
                    result["scene"][s]["wins"] = sum(
                        y < x for x, y in zip(u[b]["times"], u[k]["times"])
                    )
                result["wins"] = sum(o["wins"] for o in result["scene"].values())
                speeds[b + "-" + k] = result
    return (
        dict(
            scenes=scenes,
            meta=meta,
            overall=overall,
            compare=speeds,
            timed=sum(q["round"] >= 0 for q in raw),
            runs=len(raw),
        ),
        raw,
        reviewed,
    )


def write_csv(p, rows):
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


def sensitivity(v):
    rows = []
    for key in ["both_8", "both_12"]:
        for ref in ["full", "paper", "live", "old"]:
            for omit in ["none", *SCENES]:
                subset = [row for name, row in v["scenes"].items() if name != omit]
                baseline = st.mean(df[ref]["ms"] for df in subset)
                candidate = st.mean(df[key]["ms"] for df in subset)
                rows.append(
                    dict(
                        reference=ref,
                        candidate=key,
                        removed=omit,
                        baseline_ms=baseline,
                        candidate_ms=candidate,
                        speedup=baseline / candidate,
                        saved_pct=(1 - candidate / baseline) * 100,
                    )
                )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=ROOT / "docs/measured_results/v17")
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--save", action="store_true")
    a = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Requires assertions")
    result = {}
    raw = []
    stats = []
    pairs = []
    n = 0
    for phase in ["main", "entry", "matched"]:
        v, rows, checked = summarise(a.base, phase, a.traces)
        result[phase] = v
        raw += rows
        n += checked
        for s, methods in {**v["scenes"], "macro": v["overall"]}.items():
            for k, data in methods.items():
                stats.append(
                    dict(
                        phase=phase,
                        scene=s,
                        method=k,
                        **{x: y for x, y in data.items() if x != "times"},
                    )
                )
        for pair, cmp in v["compare"].items():
            b, k = pair.split("-")
            if b == k:
                continue
            for s, row in {**cmp["scene"], "macro": cmp}.items():
                pairs.append(
                    dict(
                        phase=phase,
                        scene=s,
                        ref=b,
                        candidate=k,
                        speedup=row["speed"],
                        saved_pct=row["saved"],
                        wins=row["wins"],
                        pairs=20 if s == "macro" else 5,
                    )
                )
    assert len(raw) == 860 and sum(q["round"] >= 0 for q in raw) == 480
    if a.traces:
        assert n == 108
    if a.save:
        write_csv(a.base / "sensitivity.csv", sensitivity(result["main"]))
        (a.base / "summary.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        for name, rows in [
            ("samples", raw),
            ("metrics", stats),
            ("comparisons", pairs),
        ]:
            write_csv(a.base / (name + ".csv"), rows)
    else:
        assert result == read(a.base / "summary.json")
    print("PASS: 44 processes, 860 runs, 480 timed,", n, "coordinate series checked")
    for k, v in result["main"]["overall"].items():
        print(k, round(v["ms"], 3), round(v["mm"], 6), round(v["mae"], 6))


if __name__ == "__main__":
    main()
