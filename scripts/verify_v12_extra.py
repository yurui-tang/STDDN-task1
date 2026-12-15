"""Independent archive checks and sensitivity statistics without CUDA or torch."""
import argparse
from collections import Counter
import statistics as stats
import math
import json
import hashlib
from verify_v12 import BASE, SRC, sha, aggregate, section_data

NAMES = ("gc", "ucy", "eth", "hotel")


def load(path):
    return json.loads(path.read_bytes())


def check_hashes(obj):
    for name, digest in obj["source"].items():
        if "feedback_v13.py" in obj["source"] and name.startswith("configs/"):
            # The isolated V13 copy kept Windows newlines in configs only.
            raw = (
                (SRC / name)
                .read_bytes()
                .replace(b"\r\n", b"\n")
                .replace(b"\n", b"\r\n")
            )
            expected = hashlib.sha256(raw).hexdigest()
        else:
            expected = sha(name, current=True)
        assert expected == digest, (name, expected, digest)


def check_run(d, ref):
    m = d["meta"]
    check_hashes(m)
    for k in (
        "start",
        "shape",
        "checkpoint",
        "dt",
        "digest",
        "gpu",
        "dtype",
        "torch",
        "cuda",
    ):
        assert m[k] == ref[k], k
    assert d["metrics"]["live"]["drift"] == 0
    out = {}
    for k, path in d["paths"].items():
        times = d["seconds"][k]
        row = d["metrics"][k]
        assert len(times) == 3 and all(0 < t < 120 for t in times)
        assert row["n"] == sum(b["n"] for b in row["blocks"])
        for key in ("mae", "drift"):
            assert math.isclose(
                row[key],
                sum(b[key + "_sum"] for b in row["blocks"]) / row["n"],
                abs_tol=1e-8,
                rel_tol=1e-5,
            )
        if not k.startswith(("adaptive_", "even_")):
            step = 1 if k == "live" else int(k.split("_")[-1])
            assert path == [
                t
                for t in range(m["start"], m["shape"][0])
                if t == m["start"] or t % step == 0
            ]
        out[k] = dict(
            ms=1000 * stats.median(times[1:]),
            calls=len(path),
            **{s: v for s, v in row.items() if s != "blocks"},
        )
    return out


def clocks(d, ref):
    out = check_run(d, ref)
    m = d["meta"]
    assert m["weights"] == ref["weights"]
    start, end = m["start"], m["shape"][0]
    for eps in (500, 2000):
        key = f"adaptive_{eps}"
        t = start
        old = None
        events = d["events"][key]
        assert [ev[0] for ev in events] == d["paths"][key]
        for frame, err, h in events:
            assert t == frame and t < end and math.isfinite(err) and err >= 0
            candidates = []
            if old is not None:
                for size in [12, 16, 20, 24]:
                    delta = (
                        sum(i * (size - 1 - i) for i in range(size))
                        * m["dt"] ** 2
                        * err
                        / (t - old)
                    )
                    if delta <= eps * 1e-6:
                        candidates.append(size)
            else:
                assert err == 0
            assert h == max(candidates, default=12)
            old, t = t, t + h
        assert t >= end
        n = len(events)
        assert d["paths"][f"even_{eps}"] == [
            start + i * (end - start) // n for i in range(n)
        ]
        out[key]["h_counts"] = dict(Counter(str(h) for _, _, h in events))
    return out


def measures(rows):
    out = {}
    for m in sorted(set.intersection(*(set(x) for x in rows.values()))):
        out[m] = {
            k: stats.mean(r[m][k] for r in rows.values())
            for k in ("drift", "mae", "ms", "coverage", "matched_drift", "calls")
        }
    return out


def assess(rows, pairs):
    summary = [aggregate(rows, a, b) for a, b in pairs]
    for r in summary:
        print(
            r["before"],
            r["after"],
            *(round(x, 4) for x in r["drift_cm"] + r["ms"]),
            round(r["reduction_pct"], 2),
            round(r["time_saved_pct"], 2),
            r["drift_wins"],
            r["both"],
        )
    return dict(means=measures(rows), pairs=summary, rows=rows)


def diagnostics(data):
    all_turn = {}
    for key in ("change", "swap", "same", "all"):
        rows = [x[key] for x in data["turn"].values()]
        n = sum(x["n"] for x in rows)
        means = [sum(x["sum"][i] for x in rows) / n for i in range(3)]
        all_turn[key] = dict(
            n=n,
            win=sum(x["wins"] for x in rows),
            worse=sum(x["worse"] for x in rows),
            means=means,
            drop_pct=100 * (1 - means[2] / means[0]),
        )
    assert all_turn["all"]["n"] == sum(
        all_turn[k]["n"] for k in ("change", "swap", "same")
    )
    return all_turn


def residual(name, ref):
    d = load(BASE / "residual" / f"{name}.json")
    check_hashes(d)
    assert d["scene"] == ref["digest"] and d["start"] == ref["start"]
    summary = {}
    ratios = []
    for v in d["symmetry"].values():
        assert v["max_slope"] < 1e-8
        errs = v["mean_error"]
        ratios.extend(a / b for a, b in zip(errs, errs[1:]))
    for lag, parts in d["lags"].items():
        agg = parts["all"]
        for k in agg:
            assert math.isclose(
                agg[k],
                sum(parts[g][k] for g in ("change", "swap", "same")),
                abs_tol=1e-10,
            )
        for p in parts.values():
            assert math.isclose(
                p["reset"] - p["keep"], 2 * p["dot"] - p["prev2"], abs_tol=1e-10
            )
        summary[lag] = dict(
            wins=agg["wins"] / agg["n"], ratio=agg["keep"] / agg["reset"]
        )
    return dict(lags=summary, shrink_range=[min(ratios), max(ratios)])


def check_structure(frozen):
    rows = {}
    for name in NAMES:
        d = load(BASE / "structure" / f"{name}.json")
        meta = d["meta"]
        check_hashes(meta)
        orig = load(BASE / "exact" / f"{name}_0.json")["meta"]
        assert all(
            meta[k] == orig[k]
            for k in (
                "history",
                "start",
                "shape",
                "digest",
                "checkpoint",
                "dt",
                "gpu",
                "dtype",
            )
        )
        vals = d["metrics"]
        assert (
            vals["live"]["drift"] == 0
            and vals["retain"]["drift"] == frozen[name]["retain_12"]["drift"]
        )
        assert len({v["matched_n"] for v in vals.values()}) == 1
        rows[name] = {}
        for m in ("affine", "bias", "slope", "bilinear", "interaction", "retain"):
            v = vals[m]
            assert math.isclose(
                v["drift"],
                sum(t["drift_sum"] for t in v["blocks"]) / v["n"],
                abs_tol=1e-8,
                rel_tol=1.0e-5,
            )
            rows[name][m] = 100 * v["drift"]
    avg = {m: stats.mean(r[m] for r in rows.values()) for m in rows["gc"]}
    pct = {m: 100 * (1 - avg["retain"] / v) for m, v in avg.items()}
    print("Structure (cm)", avg, "reduction (%)", pct)
    return dict(rows_cm=rows, mean_cm=avg, reduction_pct=pct)


def verify(exact=True):
    data = load(BASE / "summary.json")
    clips = data["clips"]
    controls, _ = section_data("controls", BASE, {}, False)
    group = {**clips["main"], **clips["extra"]}
    grouped = {
        n: measures({k: v for k, v in group.items() if k.startswith(n + "_")})
        for n in NAMES
    }
    means = measures(grouped)
    primary = measures(group)
    print(
        "14", primary["live"]["ms"], primary["live"]["ms"] / primary["retain_12"]["ms"]
    )
    print(
        "Equal weight",
        [(k, round(v["drift"] * 100, 5), round(v["ms"], 2)) for k, v in means.items()],
    )
    feedback = {}
    frozen = {}
    res = {}
    for n in NAMES:
        ref = load(BASE / "main" / f"{n}_0_0.json")["meta"]
        for rep in range(3):
            ctrl = load(BASE / "controls" / f"{n}_0_{rep}.json")["meta"]
            assert all(
                ctrl[k] == ref[k]
                for k in ("digest", "start", "weights", "checkpoint", "shape", "dt")
            )
        for method in ("live", "response_12", "retain_12", "retain_24"):
            assert (
                controls[n + "_0"][method]["drift"]
                == clips["main"][n + "_0"][method]["drift"]
            )
        feedback[n] = clocks(load(BASE.parent / "v13" / f"{n}_0.json"), ref)
        res[n] = residual(n, ref)
        if exact:
            seq = []
            for rep in range(3):
                d = load(BASE / "exact" / f"{n}_{rep}.json")
                assert (
                    d["meta"]["history"] == "original LSTM every frame"
                    and d["meta"]["settings"]["rep"] == rep
                )
                seq.append(check_run(d, ref))
            frozen[n] = seq[0]
            for k in frozen[n]:
                assert all(
                    all(
                        r[k][field] == v
                        for field, v in frozen[n][k].items()
                        if field != "ms"
                    )
                    for r in seq
                )
                times = [r[k]["ms"] for r in seq]
                frozen[n][k].update(process_ms=times, ms=stats.median(times))
    pairs = [(k + "_12", "retain_12") for k in ["response", "linear", "degree"]]
    print("Controls")
    ctrl = assess(
        controls,
        pairs
        + [
            ("radial_12", "retain_12"),
            ("old", "retain_12"),
            ("old", "retain_16"),
            ("response_12", "retain_16"),
        ],
    )
    print("V13")
    f = assess(feedback, [(f"even_{e}", f"adaptive_{e}") for e in (500, 2000)])
    print("Exact LSTM")
    ex = (
        assess(
            frozen, pairs + [("plain_12", "retain_12"), ("response_12", "retain_24")]
        )
        if exact
        else None
    )
    return dict(
        controls=ctrl,
        feedback=f,
        exact=ex,
        structure=check_structure(frozen) if exact else None,
        by_dataset=grouped,
        equal=means,
        primary=primary,
        turn=diagnostics(data),
        residual=res,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    result = verify(not args.partial)
    dest = BASE / "sensitivity.json"
    if args.save:
        assert not args.partial
        dest.write_text(
            json.dumps(result, sort_keys=True, indent=1, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    if not args.partial:
        assert load(dest) == result
        print("PASS")
