"""Recompute paired statistics from individual rolls without torch or a server."""

from collections import defaultdict
import argparse
from pathlib import Path
import statistics as stats
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/stddn"
BASE = ROOT / "docs/measured_results/v12"
SIZES = dict(main=4, extra=10, factors=4, entry=4, zara=4)


def sha(name, current=False):
    # V12 was measured before adding the optional feedback path. Pin the old blob.
    # The control and V13 runs used b6b5630 before the V14 spatial interface.
    if name == "topology_v9.py" and current:
        return "165480f655182bd42a5b4adf5914107234de35b261fcf94076dc738c6ab1af7f"
    if name == "topology_v9.py" and not current:
        return "a866665077e977b2e04b67f705810718d147055701d1b38681c7e0816c276447"

    return hashlib.sha256((SRC / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read(file, section):
    d = json.loads(file.read_bytes())
    meta = d["meta"]
    args = meta["settings"]
    assert meta["dt"] == 0.08 and meta["protocol"] == (
        "entry" if section == "entry" else "window"
    )
    assert meta["dtype"] == "torch.float32" and meta["gpu"] == "NVIDIA GeForce RTX 3090"
    assert (
        meta["reference"] == "live" and args["student"] == 830 and args["rounds"] == 2
    )
    for name, check in meta["source"].items():
        expected = sha(name, current=section == "controls")
        assert expected == check, (file.name, name, check, expected)
    if section == "zara":
        assert sha("zara_v12.py") == args["conversion"] and args["dataset"] == "eth"
        assert meta["clip"] == args["zara"] * 10000 + args["seconds"]
    assert len(args["methods"]) * 3 == len(d["samples"])
    assert d["metrics"]["live"]["drift"] == 0
    matched = set()
    result = {}
    for key in args["methods"]:
        samples = [s for s in d["samples"] if s["method"] == key]
        assert sorted(s["round"] for s in samples) == [-1, 0, 1]
        assert all(
            0 < s["seconds"] < 120 and s["calls"] == samples[0]["calls"]
            for s in samples
        )
        path = d["paths"][key]
        t0 = meta["start"]
        end = meta["shape"][0]
        if key != "old":
            period = 1 if key == "live" else int(key.split("_")[-1])
            assert path == [t for t in range(t0, end) if t == t0 or t % period == 0]
            assert samples[0]["calls"] == len(path)
        if key.startswith("retain_"):
            assert all(s["work"]["moment_calls"] == end - t0 for s in samples)
        score = d["metrics"][key]
        matched.add(score["matched_n"])
        assert score["n"] == sum(b["n"] for b in score["blocks"])
        for metric in ("mae", "drift"):
            val = sum(b[metric + "_sum"] for b in score["blocks"]) / score["n"]
            assert math.isclose(score[metric], val, rel_tol=1.0e-5, abs_tol=1.0e-8), (
                file,
                key,
                metric,
            )
        result[key] = {k: v for k, v in score.items() if k != "blocks"}
        result[key]["calls"] = samples[0]["calls"]
        result[key]["ms"] = 1000 * stats.median(
            s["seconds"] for s in samples if s["round"] >= 0
        )
    assert len(matched) == 1 and next(iter(matched)) > 0
    ident = (
        meta["digest"],
        meta["weights"],
        meta["checkpoint"],
        meta["start"],
        meta["dt"],
        meta["table_bytes"],
    )
    return (
        (args["dataset"], meta["clip"]),
        args["rep"],
        ident,
        result,
        1000 * meta["table_seconds"],
    )


def section_data(section, base, ids, partial):
    raw = defaultdict(dict)
    build = []
    for path in sorted((base / section).glob("*.json")):
        key, rep, ident, res, cost = read(path, section)
        assert ids.setdefault(key, ident) == ident and rep not in raw[key]
        raw[key][rep] = res
        build.append(cost)
    if not partial:
        assert len(raw) == (4 if section == "controls" else SIZES[section]), (
            section,
            len(raw),
        )
    combined = {}
    for (name, clip), runs in raw.items():
        if not partial:
            assert set(runs) == ({0} if section in ("factors", "entry") else {0, 1, 2})
        first = runs[min(runs)]
        for row in runs.values():
            assert first.keys() == row.keys()
            for method in first:
                for k, v in row[method].items():
                    if k != "ms":
                        assert math.isclose(
                            first[method][k], v, rel_tol=1.0e-6, abs_tol=1.0e-8
                        ), (section, clip, method, k, v)
        for m in first:
            times = [runs[i][m]["ms"] for i in sorted(runs)]
            first[m]["ms"] = stats.median(times)
            first[m]["process_ms"] = times
        label = (
            f"{name}_{clip}"
            if section != "zara"
            else f"zara{clip // 10000}_{clip % 10000}"
        )
        combined[label] = first
    return combined, build


def aggregate(group, a, b):
    rows = list(group.values())
    n = len(rows)

    def mean(m, k):
        return stats.mean(x[m][k] for x in rows)

    return dict(
        n=n,
        before=a,
        after=b,
        ms=[mean(k, "ms") for k in (a, b)],
        drift_cm=[100 * mean(k, "drift") for k in (a, b)],
        reduction_pct=100 * (1 - mean(b, "drift") / mean(a, "drift")),
        time_saved_pct=100 * (1 - mean(b, "ms") / mean(a, "ms")),
        drift_wins=sum(x[b]["drift"] < x[a]["drift"] for x in rows),
        faster=sum(x[b]["ms"] < x[a]["ms"] for x in rows),
        both=sum(
            x[b]["ms"] < x[a]["ms"] and x[b]["drift"] < x[a]["drift"] for x in rows
        ),
        common_wins=sum(x[b]["matched_drift"] < x[a]["matched_drift"] for x in rows),
        mae_cm=[100 * mean(k, "mae") for k in (a, b, "live")],
        max_abs_mae_delta_cm=100
        * max(abs(x[b]["mae"] - x["live"]["mae"]) for x in rows),
        max_abs_coverage_delta_pp=100
        * max(abs(x[b]["coverage"] - x["live"]["coverage"]) for x in rows),
        contacts=[
            [sum(x[m][k] for x in rows) for k in ("fp", "fn")] for m in (a, b, "live")
        ],
    )


def verify(base=BASE, partial=False):
    groups = {}
    ids = {}
    costs = {}
    checks = {}
    for section in SIZES:
        groups[section], times = section_data(section, base, ids, partial)
        if times:
            costs[section] = [min(times), stats.median(times), max(times)]
    groups["all14"] = {**groups["main"], **groups["extra"]}
    if not partial:
        assert len(groups["all14"]) == 14 and len(ids) == 18
        for k in ["gc", "eth", "ucy", "hotel"]:
            obj = json.loads((base / "check" / f"{k}.json").read_bytes())
            assert obj["scene"] == ids[(k, 0)][0]
            assert all(sha(n) == v for n, v in obj["source"].items())
            assert all(
                obj[q]["equal_period_one"] and obj[q]["changed_after"] > 0
                for q in ["window", "entry"]
            )
            assert max(obj["kernel_max_abs"]) < 1.0e-4
            checks[k] = obj["turn"]
    pairs = {
        "all14": [
            ("response_12", "retain_12"),
            ("response_12", "retain_24"),
            ("features_4", "retain_12"),
        ],
        "main": [("response_24", "retain_24"), ("joint_12", "retain_12")],
        "factors": [
            (m + "_12", "retain_12")
            for m in ["locked", "degree", "radial", "linear", "plain", "atlas"]
        ],
        "entry": [
            ("old", "retain_12"),
            ("old", "retain_24"),
            ("response_12", "retain_12"),
        ],
        "zara": [
            (a, "retain_12")
            for a in ["response_12", "linear_12", "degree_12", "features_4"]
        ]
        + [("response_12", "retain_24")],
    }
    results = {}
    for g, combos in pairs.items():
        if not groups[g]:
            continue
        results[g] = [aggregate(groups[g], a, b) for a, b in combos]
        for r in results[g]:
            print(
                g,
                r["before"],
                r["after"],
                *[round(x, 4) for x in r["drift_cm"] + r["ms"]],
                round(r["reduction_pct"], 2),
                round(r["time_saved_pct"], 2),
                r["drift_wins"],
                r["faster"],
                r["both"],
            )
    return dict(
        clips={k: groups[k] for k in SIZES},
        pairs=results,
        turn=checks,
        compile_ms=costs,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=BASE)
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    report = verify(a.input, a.partial)
    if a.save:
        assert not a.partial
        (a.input / "summary.json").write_text(
            json.dumps(
                report, ensure_ascii=False, allow_nan=False, indent=1, sort_keys=True
            )
            + "\n",
            encoding="utf8",
        )
    if not a.partial:
        assert json.loads((a.input / "summary.json").read_bytes()) == report
        print("PASS")
