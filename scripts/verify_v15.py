"""Verify V15 outputs with Python's standard library, or recompute trace metrics with NumPy."""

import argparse
import csv
import hashlib
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "docs/measured_results/v15"
EXPECTED = dict(
    main=20,
    extra=10,
    zara=8,
    ablate=4,
    entry=4,
    exact=5,
    wall=10,
    wall_extra=10,
    direct=20,
    new=12,
    bridge=20,
    fair=20,
    fair_extra=30,
)


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def check_source(meta):
    for f, d in meta["source"].items():
        raw = (ROOT / "src/stddn" / f).read_bytes().replace(b"\r\n", b"\n")
        assert d in [
            hashlib.sha256(x).hexdigest() for x in (raw, raw.replace(b"\n", b"\r\n"))
        ], f


def trace(f, x):
    import numpy as np

    with np.load(f) as arrays:
        ref = arrays["live"]
        v = arrays["valid"]
        labels = arrays["label"]
        common = v.copy()
        pred = {}
        for name in x["metrics"]:
            p = arrays[name]
            alive = np.isfinite(p).all(-1)
            common &= alive
            pred[name] = p
        for name, m in x["metrics"].items():
            p = pred[name]
            d = np.linalg.norm(p - ref, axis=-1)
            q = d[v & np.isfinite(d)] * 1000
            assert len(q) == m["common_n"] and int(common.sum()) == m["matched_n"]
            np.testing.assert_allclose(
                np.quantile(q, [0.5, 0.95, 0.99, 1]),
                m["tail_mm"],
                rtol=1e-3,
                atol=0.004,
                err_msg=str(f) + name,
            )
            assert abs(float(d[common].mean()) - m["matched_drift"]) < 1e-6
            assert (
                abs(
                    float(np.linalg.norm(p - labels, axis=-1)[common].mean())
                    - m["matched_mae"]
                )
                < 1e-5
            )
            assert (
                int((v & (np.isfinite(ref[..., 0]) != np.isfinite(p[..., 0]))).sum())
                == m["mask_diff"]
            )


def validate(f, x, traces):
    meta = x["meta"]
    check_source(meta)
    args = meta["settings"]
    methods = args["methods"]
    a = meta["start"]
    b = meta["shape"][0]
    assert len(x["samples"]) == len(methods) * (1 + args["rounds"]) and len(
        methods
    ) == len(x["metrics"])
    for r in range(-1, args["rounds"]):
        samples = [s for s in x["samples"] if s["round"] == r]
        offset = (r + args["rep"] * 2) % len(methods)
        assert [s["method"] for s in samples] == methods[offset:] + methods[:offset]
        for s in samples:
            k = s["method"]
            m = x["metrics"][k]
            p = 1 if args["exact"] or k in ("live", "old") else int(k.split("_")[1])
            assert s["seconds"] > 0
            if k == "old":
                assert s["history"] == len(x["paths"][k])
            else:
                assert s["history"] == sum(i == a or i % p == 0 for i in range(a, b))
            assert m["n"] == sum(bb["n"] for bb in m["blocks"])
            for field in ["mae", "drift"]:
                assert math.isclose(
                    sum(bb[field + "_sum"] for bb in m["blocks"]) / m["n"],
                    m[field],
                    rel_tol=2e-5,
                    abs_tol=1e-7,
                )
            assert m["tail_mm"] == sorted(m["tail_mm"])
    assert x["metrics"]["live"]["drift"] == 0
    if traces and args["trace"]:
        trace(traces / f.parent.name / f.with_suffix(".npz").name, x)


def metrics(m):
    return dict(
        mm=1000 * m["drift"],
        mae_m=m["mae"],
        fde_m=m["fde"],
        common_mm=1000 * m["common_drift"],
        matched_mm=m["matched_drift"] * 1000,
        matched_mae_m=m["matched_mae"],
        coverage=m["coverage"],
        p50=m["tail_mm"][0],
        p95=m["tail_mm"][1],
        p99=m["tail_mm"][2],
        peak=m["tail_mm"][3],
        mask_diff=m["mask_diff"],
        n=m["n"],
        common_n=m["common_n"],
        tp=m["tp"],
        fp=m["fp"],
        fn=m["fn"],
        contacts=m["contacts"],
    )


def summary(items):
    res = {}
    for k in sorted(set.intersection(*(set(t["metrics"]) for t in items))):
        v = [metrics(x["metrics"][k]) for x in items]
        res[k] = {
            f: (
                sum
                if f in ["mask_diff", "n", "common_n", "tp", "fp", "fn", "contacts"]
                else st.mean
            )(y[f] for y in v)
            for f in v[0]
        }
        res[k]["peak_max"] = max(y["peak"] for y in v)
        for base in [
            "free_12",
            "retain_12",
            "fused_12",
            "guard_12",
            "retain_8",
            "free_8",
        ]:
            if base not in items[0]["metrics"]:
                continue
            u = [y["mm"] - x["metrics"][base]["drift"] * 1e3 for x, y in zip(items, v)]
            res[k]["vs_" + base] = dict(
                wins=sum(t < 0 for t in u),
                ties=u.count(0.0),
                mean_mm=st.mean(u),
                median_mm=st.median(u),
            )
    return res


def times(rows):
    res = {}
    sets = sorted({x["meta"]["settings"]["dataset"] for x in rows})
    for k in sorted(rows[0]["metrics"]):
        data = {d: [] for d in sets}
        diff = []
        ratios = []
        control = []
        for x in rows:

            def t(m):
                return (
                    st.mean(
                        s["seconds"]
                        for s in x["samples"]
                        if s["method"] == m and s["round"] >= 0
                    )
                    * 1000
                )

            base = t("retain_12" if "retain_12" in x["metrics"] else "live")
            dt = t(k)
            diff.append(base - dt)
            ratios.append(base / dt)
            control.append(t("live") - dt)
            data[x["meta"]["settings"]["dataset"]].append(dt)
        median = {d: st.median(y) for d, y in data.items()}
        assert all(len(y) == 5 for y in data.values())
        res[k] = dict(
            ms=st.mean(median.values()),
            by_scene=median,
            process_means=data,
            faster=sum(s > 0 for s in diff),
            faster_live=sum(s > 0 for s in control),
            median_gain=st.median(diff),
            ratio_range=[min(ratios), max(ratios)],
        )
    for k, v in res.items():
        v["speedup"] = res["live"]["ms"] / v["ms"]
    return res


def analyze(raw, traces=None, partial=False):
    items = {}
    samples = []
    records = []
    counts = {}
    checks = 0
    for phase, count in EXPECTED.items():
        files = sorted((raw / phase).glob("*.json"))
        if partial and len(files) != count:
            continue
        assert len(files) == count, (phase, len(files))
        items[phase] = []
        counts[phase] = len(files)
        for f in files:
            x = read(f)
            validate(f, x, traces)
            items[phase].append(x)
            a = x["meta"]["settings"]
            checks += int(a["trace"])
            ident = dict(
                phase=phase, dataset=a["dataset"], clip=x["meta"]["clip"], rep=a["rep"]
            )
            for s in x["samples"]:
                samples.append(dict(**ident, **s))
            for k, m in x["metrics"].items():
                records.append(dict(**ident, method=k, **metrics(m)))
    result = dict(
        files=counts,
        rollouts=len(samples),
        timed=sum(s["round"] >= 0 for s in samples),
        traces=checks,
        timing={},
        groups={},
    )

    def once(name):
        return [x for x in items[name] if x["meta"]["settings"]["rep"] == 0]

    for name in ["main", "wall", "direct", "bridge", "fair"]:
        if name not in items:
            continue
        result["timing"][name] = times(items[name])
        result["groups"][name] = summary(once(name))
        for x in once(name):
            for y in items[name]:
                if x["meta"]["digest"] == y["meta"]["digest"]:
                    for k in x["metrics"]:
                        assert math.isclose(
                            x["metrics"][k]["drift"],
                            y["metrics"][k]["drift"],
                            abs_tol=1.0e-7,
                        )
    for name in ["new", "extra", "zara", "entry", "ablate", "wall_extra", "exact"]:
        if name in items:
            result["groups"][name] = summary(once(name))
    if all(k in items for k in ["main", "extra", "zara", "ablate"]):
        all22 = once("main") + items["extra"] + items["zara"]
        result["groups"]["all22"] = summary(all22)
        result["groups"]["rest21"] = summary(
            [x for x in all22 if x["meta"]["clip"] != 2040]
        )
        result["groups"]["sensitivity22"] = summary(
            items["ablate"] + items["extra"] + items["zara"]
        )
        if "new" in items:
            result["groups"]["all34"] = summary(all22 + items["new"])
        if "wall_extra" in items:
            result["groups"]["obs12"] = summary(once("wall") + items["wall_extra"])

            # ETH/UCY do not instantiate the obstacle encoder. Map controls only on those weights.
            def enrich(x):
                z = dict(x, metrics=x["metrics"].copy())
                assert x["meta"]["settings"]["dataset"] in ["eth", "ucy"]
                for p in ["8", "12"]:
                    for k, src in [("both", "fused"), ("dual", "guard")]:
                        z["metrics"][k + "_" + p] = x["metrics"][src + "_" + p]
                z["metrics"]["wall_12"] = x["metrics"]["free_12"]
                return z

            mix = (
                once("wall")
                + items["wall_extra"]
                + [
                    enrich(x)
                    for x in all22
                    if x["meta"]["settings"]["dataset"] in ("eth", "ucy")
                ]
            )
            assert len(mix) == 22
            result["groups"]["mix22"] = summary(mix)
            result["groups"]["mix21"] = summary(
                [x for x in mix if x["meta"]["clip"] != 2040]
            )
            if "new" in items:
                result["groups"]["mix34"] = summary(
                    mix + [enrich(x) for x in items["new"]]
                )
    if "fair" in items and "fair_extra" in items:
        fair = once("fair") + items["fair_extra"]
        result["groups"]["fair34"] = summary(fair)
        result["groups"]["fair22"] = summary(
            [r for r in fair if r["meta"]["clip"] < 30000]
        )
        result["groups"]["fair12"] = summary(
            [r for r in fair if r["meta"]["clip"] >= 30000]
        )
        for i in [3, 4, 5]:
            result["groups"]["recording_" + str(i)] = summary(
                [r for r in fair if r["meta"]["clip"] // 10000 == i]
            )
        for m in ["both_8", "both_12", "retain_12"]:
            assert (
                abs(
                    result["groups"]["fair34"][m]["mm"]
                    - result["groups"]["mix34"][m]["mm"]
                )
                < 1.0e-5
            )
        for x in fair:
            if "script_fair" in x["meta"]["settings"]:
                check_source(
                    dict(
                        source={
                            "fair_v15.py": x["meta"]["settings"]["script_fair"],
                            "new_v15.py": x["meta"]["settings"]["script"],
                        }
                    )
                )
    if not partial:
        assert (
            len(list((raw / "scale").glob("*.json"))) == 6
            and len(list((raw / "audit").glob("*.json"))) == 4
        )
    scale = []
    agg = []
    for f in sorted((raw / "scale").glob("*.json")):
        z = read(f)
        check_source(z["meta"])
        assert len(z["cases"]) == 15
        for row in z["cases"]:
            assert all(len(a) == 7 and min(a) > 0 for a in row["samples_us"].values())
            scale.append(dict(dataset=z["meta"]["dataset"], **row))
    for ds, p, n in sorted(set((r["dataset"], r["pattern"], r["n"]) for r in scale)):
        a = [r for r in scale if (r["dataset"], r["pattern"], r["n"]) == (ds, p, n)]
        assert len(a) == 3
        t = {
            k: st.median(st.median(r["samples_us"][k]) for r in a)
            for k in a[0]["samples_us"]
        }
        e = {k + "_err": st.mean(r["errors"][k][0] for r in a) for k in a[0]["errors"]}
        mem = {
            k + "_bytes": max(r["peak_bytes"][k] for r in a) for k in a[0]["peak_bytes"]
        }
        agg.append(
            dict(
                dataset=ds,
                pattern=p,
                n=n,
                changed=sum(r["graph_diff"] for r in a),
                repair=st.mean(r["flags"][2] / n for r in a),
                **t,
                **e,
                **mem,
            )
        )
    result["scale"] = agg
    result["audit"] = {}
    for f in sorted((raw / "audit").glob("*.json")):
        x = read(f)
        check_source(x["meta"])
        rows = x["chain"]
        assert len(rows) == 36 and len(x["parity"]) == 16
        r = dict(
            ped_max=max(a["ped_max"] for a in x["parity"]),
            obs_max=max(a.get("obs_max", 0.0) for a in x["parity"]),
            targets=sum(a["guard_rows"][0] for a in rows),
            both=sum(a["guard"] < a["one"] for a in rows),
        )
        assert all(a["free_h"] == rows[0]["free_h"] for a in rows)
        for k in ["free", "self", "one", "guard", "phys", "fused"]:
            r[k] = st.mean(a[k] for a in rows)
        if "counts" in x:
            r["counts"] = {
                k: [sum(a[k][i] for a in x["counts"]) for i in range(4)]
                for k in ["one", "self", "guard", "phys", "half", "twice"]
            }
            r["n"] = sum(a["n"] for a in x["counts"])
            r["large"] = sum(a["large"] for a in x["counts"])
            r["event"] = next(
                a for a in x["points"] if a["t"] == 469 and a["fraction"] == 1.0
            )
        result["audit"][x["meta"]["dataset"]] = r
    return result, dict(samples=samples, metrics=records, scale=agg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=DEFAULT)
    p.add_argument("--traces", type=Path)
    p.add_argument("--save", action="store_true")
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    result, files = analyze(args.base / "raw", args.traces, args.partial)
    if args.save:
        for name, rows in files.items():
            if rows:
                with (args.base / (name + ".csv")).open(
                    "w", newline="", encoding="utf-8-sig"
                ) as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
        (args.base / "summary.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
    else:
        assert result == read(args.base / "summary.json")
    print(
        "Verified:",
        result["files"],
        result["rollouts"],
        "rollouts,",
        result["timed"],
        "timed,",
        len(result["scale"]),
        "scale cells",
    )


if __name__ == "__main__":
    main()
