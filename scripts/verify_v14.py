"""Recompute V14 tables from raw JSON and the actual Git blobs used in each phase."""

from collections import defaultdict
from functools import lru_cache
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics as stats
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "docs/measured_results/v14"
PHASES = dict(
    dev=(4, 1),
    main=(4, 5),
    entry=(4, 1),
    space=(4, 1),
    extra=(10, 1),
    zara=(4, 1),
    unseen=(4, 1),
    free=(4, 5),
    isolated=(4, 1),
    secant=(4, 1),
    free_extra=(10, 1),
    free_zara=(8, 1),
    free_entry=(4, 1),
    fit=(4, 1),
    fitfast=(4, 1),
    eight=(4, 1),
)
NAMES = ("gc", "eth", "hotel", "ucy")


@lru_cache(None)
def source(commit, name):
    path = ROOT / "src/stddn" / name
    assert path.resolve().is_relative_to((ROOT / "src/stddn").resolve())
    if name in [
        "study_v14.py",
        "topology_v9.py",
        "poly_v14.py",
        "test_poly_v14.py",
        "check_v14.py",
        "controls_v14.py",
        "kernel_v14.py",
    ]:
        raw = subprocess.check_output(
            ["git", "show", commit + ":src/stddn/" + name], cwd=ROOT
        )
    else:
        raw = path.read_bytes().replace(b"\r\n", b"\n")
    # The second runner used a Git archive produced on Windows (config files only).
    if name.startswith("configs/") and commit in ("f28093d", "da5a3e9"):
        raw = raw.replace(b"\n", b"\r\n")
    return hashlib.sha256(raw).hexdigest()


def validate(obj, phase, known):
    m = obj["meta"]
    a = m["settings"]
    d = a["dataset"]
    clip = m["clip"]
    commit = (
        "f28093d"
        if phase.startswith("free") or phase in ("isolated", "secant")
        else "6d8f9da"
    )
    if phase == "eight":
        commit = "da5a3e9"
    if phase in ("fit", "fitfast"):
        commit = "da5a3e9"
        cal = m["calibration"]
        assert cal["ridge"] == 1 and cal["stride"] == 5 and sum(cal["samples"]) > 0
        cfg = f"configs/data_configs/data_finetune_{d}.yaml"
        assert source(commit, cfg) == cal["split"]
        training = (ROOT / "src/stddn" / cfg).read_text().split("\nvalid:")[0]
        assert len(cal["files"]) == 3 and all(f in training for f in cal["files"])
    for name, cert in m["source"].items():
        assert source(commit, name) == cert, (name, phase, source(commit, name), cert)
    assert (
        m["dt"] == 0.08
        and m["dtype"] == "torch.float32"
        and m["gpu"] == "NVIDIA GeForce RTX 3090"
    )
    assert a["exact"] == (phase in ("space", "dev", "isolated", "fit"))
    assert a["injection"] == ("entry" if phase.endswith("entry") else "window")
    assert a["rounds"] == (
        2
        if phase in ("main", "free")
        else 0
        if phase.startswith("free_")
        or phase in ("isolated", "dev", "secant", "fit", "fitfast", "eight")
        else 1
    )
    v12 = known[d]
    assert m["checkpoint"] == v12["checkpoint"]
    if not a["exact"]:
        assert m["student"] == v12["weights"]
    if not clip:
        assert m["digest"] == v12["digest"]
    if phase in ("free_extra", "free_zara"):
        original = (
            "extra"
            if phase == "free_extra"
            else "zara"
            if clip % 10000 in (20, 200)
            else "unseen"
        )
        twin = json.loads((BASE / "raw" / original / f"{d}_{clip}_0.json").read_bytes())
        assert (
            m["digest"] == twin["meta"]["digest"]
            and obj["metrics"]["retain_12"]["drift"]
            == twin["metrics"]["retain_12"]["drift"]
        )
    if phase in ("zara", "unseen"):
        old = json.loads(
            (
                BASE.parent / "v12/zara" / f"eth_{10000 * (clip // 10000) + 20}_0.json"
            ).read_bytes()
        )["meta"]
        assert a["zara_sha"] == old["settings"]["source_hash"]
        assert (clip % 10000) in ((20, 200) if phase == "zara" else (100, 280))
    keys = a["methods"]
    refs = obj["metrics"]
    paths = obj["paths"]
    samples = obj["samples"]
    assert sorted(keys) == sorted(refs) == sorted(paths) and refs["live"]["drift"] == 0
    assert len(set(v["matched_n"] for v in refs.values())) == 1
    expected = []
    for r in range(-1, a["rounds"]):
        off = (r + 2 * a["rep"]) % len(keys)
        expected.extend((k, r) for k in keys[off:] + keys[:off])
    assert [(s["method"], s["round"]) for s in samples] == expected
    start, end = m["start"], m["shape"][0]
    out = {}
    for k in keys:
        free = k.startswith(("free", "linearfit_", "meanfit_", "fit_", "hybrid_"))
        period = 1 if k == "live" or (free and a["exact"]) else int(k.split("_")[-1])
        assert paths[k] == [
            t for t in range(start, end) if t == start or t % period == 0
        ], (phase, d, k)
        ss = [x for x in samples if x["method"] == k]
        calls = 0 if free else len(paths[k])
        assert all(x["calls"] == calls and 0 < x["seconds"] < 120 for x in ss)
        v = refs[k]
        assert v["n"] == sum(b["n"] for b in v["blocks"])
        for metric in ("mae", "drift"):
            val = sum(b[metric + "_sum"] for b in v["blocks"]) / v["n"]
            assert math.isclose(val, v[metric], rel_tol=1e-5, abs_tol=1e-8)
        assert v["tail_mm"] == sorted(v["tail_mm"]) and 0 <= v["coverage"] <= 1
        result = {
            name: v[name]
            for name in (
                "mae",
                "fde",
                "coverage",
                "mask_diff",
                "contacts",
                "tp",
                "fp",
                "fn",
            )
        }
        result.update(
            mm=v["drift"] * 1000,
            matched_mm=v["matched_drift"] * 1000,
            p99_mm=v["tail_mm"][2],
            max_mm=v["tail_mm"][3],
            spatial=calls,
        )
        if len(ss) > 1:
            result["ms"] = stats.mean(
                s["seconds"] * 1000 for s in ss if s["round"] >= 0
            )
        out[k] = result
    return (d, clip), a["rep"], m["digest"], out


def aggregate(phase, known):
    rows = defaultdict(dict)
    fingerprints = {}
    build = []
    folder = BASE if phase == "dev" else BASE / "raw"
    for path in sorted((folder / phase).glob("*.json")):
        obj = json.loads(path.read_bytes())
        key, rep, sig, values = validate(obj, phase, known)
        assert rep not in rows[key] and sig == fingerprints.setdefault(key, sig)
        rows[key][rep] = values
        build.append(obj["meta"]["poly_s"] * 1000)
    n, reps = PHASES[phase]
    assert len(rows) == n and len(set(fingerprints.values())) == n, (phase, len(rows))
    if n == 4 and phase not in ("zara", "unseen"):
        assert {k[0] for k in rows} == set(NAMES)
    by_clip = {}
    pairs = []
    for (d, clip), rr in rows.items():
        assert sorted(rr) == list(range(reps))
        med = {}
        for k, v in rr[0].items():
            med[k] = {}
            for name in v:
                samples = [r[k][name] for r in rr.values()]
                if name != "ms":
                    assert min(samples) == max(samples), (phase, k, name, samples)
                med[k][name] = stats.median(samples)
        by_clip[f"{d}_{clip}"] = med
        if phase in ("main", "free"):
            other = "quad_12" if phase == "main" else "free_12"
            pairs.extend([r[other]["ms"] / r["retain_12"]["ms"] for r in rr.values()])
    mean = {
        k: {name: stats.mean(row[k][name] for row in by_clip.values()) for name in v}
        for k, v in med.items()
    }
    note = dict(
        n=n, processes=reps, poly_build_ms=stats.mean(build), mean=mean, clips=by_clip
    )
    if pairs:
        note["timing_vs_retain12"] = dict(
            wins=sum(x < 1 for x in pairs), n=len(pairs), ratios=sorted(pairs)
        )
    return note


def diagnostics(known):
    folder = BASE / "raw/check"
    assert "Ran 25 tests" in (folder / "tests.txt").read_text() and (
        folder / "tests.txt"
    ).read_text().strip().endswith("OK")
    a = [json.loads((folder / f"{d}.json").read_bytes()) for d in NAMES]
    for d, r in zip(NAMES, a):
        for name, h in r["meta"]["source"].items():
            assert source("04ba533", name) == h, (d, name)
        assert (
            r["meta"]["digest"] == known[d]["digest"]
            and r["meta"]["checkpoint"] == known[d]["checkpoint"]
        )
        assert max(r["parity"]) < 2e-5
        for inj in ("entry", "window"):
            for mode in ("Polynomial", "FreeGraph"):
                x = r[inj + mode]
                assert (
                    x["changed"] > 0
                    and x["encoder_hook_seen"] == (mode == "Polynomial")
                    and x["period_one"]
                )
    turn = {}
    for label in ["all", "swap", "change", "stable"]:
        x = [r["turn"][label] for r in a]
        n = sum(y["n"] for y in x)
        turn[label] = dict(
            n=n,
            means=[sum(y["sums"][i] for y in x) / n for i in range(4)],
            wins=sum(y["wins"] for y in x),
            losses=sum(y["losses"] for y in x),
        )
    assert turn["all"]["n"] == 3429 and turn["swap"]["n"] == 316
    alias = {
        k: [stats.mean(x) for x in zip(*(r["alias"][k] for r in a))]
        for k in a[0]["alias"]
    }
    ratios = [
        [b[i] / c[i] for r in a for y in r["order"].values() for b, c in zip(y, y[1:])]
        for i in range(3)
    ]
    return dict(
        turn=turn,
        alias=alias,
        halving_factor=[[min(x), stats.median(x), max(x)] for x in ratios],
        max_gpu_error=max(max(r["parity"]) for r in a),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--partial", nargs="+")
    args = parser.parse_args()
    known = {
        d: json.loads((BASE.parent / f"v12/main/{d}_0_0.json").read_bytes())["meta"]
        for d in NAMES
    }
    result = {}
    for p in args.partial or PHASES:
        result[p] = aggregate(p, known)
        print(p, {k: round(v["mm"], 5) for k, v in result[p]["mean"].items()})
    if not args.partial:
        exchange = []
        for d in NAMES:
            item = json.loads((BASE / f"raw/swap/{d}.json").read_bytes())
            for name, h in item["source"].items():
                assert source("b4b166c", name) == h
            assert (
                item["checkpoint"] == known[d]["checkpoint"] and len(item["rows"]) == 30
            )
            for x in item["rows"]:
                assert (
                    len(x) == 6
                    and x[2] > 0
                    and math.isclose(x[3], x[2], abs_tol=1e-6)
                    and math.isclose(x[4], x[2], abs_tol=1e-6)
                )
            exchange.extend(item["rows"])
        result["swap"] = {
            "n": len(exchange),
            "mean": [stats.mean(y) for y in zip(*exchange)],
            "wins": sum(x[5] < x[4] for x in exchange),
        }
        combined = [
            row
            for phase in ["free", "free_extra", "free_zara"]
            for row in result[phase]["clips"].values()
        ]
        assert len(combined) == 22
        result["all22"] = {
            k: {
                "mm": stats.mean(row[k]["mm"] for row in combined),
                "wins_against_v12": sum(
                    row[k]["mm"] < row["retain_12"]["mm"] for row in combined
                ),
                "wins_against_freefirst": sum(
                    row[k]["mm"] < row["freefirst_12"]["mm"] for row in combined
                ),
                "within_1_2_5mm": [
                    sum(row[k]["mm"] <= tol for row in combined) for tol in (1, 2, 5)
                ],
            }
            for k in ["retain_12", "freefirst_12", "free_12", "free_8"]
        }
        result["checks"] = diagnostics(known)
        path = BASE / "summary.json"
        if args.save:
            path.write_text(
                json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
            )
        assert json.loads(path.read_bytes()) == result
        print("PASS")
