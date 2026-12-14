"""Offline integrity checks on archived V7 runs. Requires a checkout with history."""

from pathlib import Path
from statistics import median
import hashlib
import json
import math
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "measured_results" / "v7"
sys.path.insert(0, str(ROOT / "src" / "stddn"))
from protocol_v7 import pool, frozen, select  # noqa: E402

SCENES = ("gc", "ucy", "eth", "hotel")


def read(d, stage):
    return json.loads((DATA / f"{d}_{stage}.json").read_bytes())


def seconds(jobs, k):
    def rows(x):
        if isinstance(x["samples"], dict):
            return x["samples"][k]
        return [r for r in x["samples"] if r["method"] == k]

    return median(r["seconds"] for x in jobs for r in rows(x) if r["round"] >= 0)


def sha(x):
    return hashlib.sha256(x).hexdigest()


def check_source(rec, rev):
    # Files copied from the original Windows archive include mixed EOLs. The
    # changed code uses LF. Validate hashes of the changed files at run time.
    for name, hash_ in rec["meta"]["source"].items():
        if "v7" in name or name == "models/depth.py":
            content = subprocess.check_output(
                ["git", "show", f"{rev}:src/stddn/{name}"], cwd=ROOT
            )
            assert sha(content) == hash_, (rev, name)


def check_scores(x):
    n = x["metrics"]["full"]["n"]
    assert x["metrics"]["full"]["drift"] == 0 and n > 0
    assert x["paths"].keys() == x["methods"].keys() == x["metrics"].keys()
    for k, m in x["metrics"].items():
        assert (
            m["n"] == n
            and 0 <= m["coverage"] <= 1
            and m["contacts"] <= m["pair_frames"]
        )
        assert 0 < m["common_n"] <= n and 0 <= m["common_drift"] and m["fde"] >= 0
        blocks = m["blocks"]
        assert sum(b["n"] for b in blocks) == n
        assert (
            blocks[0]["start"] == x["meta"]["start"] + 1
            and blocks[-1]["end"] == x["meta"]["shape"][0]
        )
        assert all(a["end"] == b["start"] for a, b in zip(blocks, blocks[1:]))
        for key in ("mae", "drift"):
            assert math.isclose(
                sum(b[key + "_sum"] for b in blocks) / n,
                m[key],
                rel_tol=2e-6,
                abs_tol=1e-8,
            ), k


def check_clock(x):
    assert x["meta"]["settings"]["rounds"] == 3 and x["meta"]["settings"]["warmup"] == 1
    for k, path in x["paths"].items():
        g, h = path["graph"], path["history"]
        assert g[0] == x["meta"]["start"] and set(g) <= set(h)
        assert (
            g == sorted(set(g))
            and h == sorted(set(h))
            and h[-1] < x["meta"]["shape"][0]
        )
        rows = [r for r in x["samples"] if r["method"] == k]
        assert [r["round"] for r in rows] == [-1, 0, 1, 2]
        assert all(
            r["g"] == len(g) and r["h"] == len(h) and r["seconds"] > 0 for r in rows
        )
        if "decisions" in path:
            assert [t for t, a, *_ in path["decisions"] if a == "joint"] == g
            assert [
                t for t, a, *_ in path["decisions"] if a in ("joint", "history")
            ] == h
        else:
            rule = x["methods"][k]
            assert all(t % rule["g"] == 0 for t in g[1:])
            assert all(t in g or (rule["h"] and t % rule["h"] == 0) for t in h)


def paired(a, b):
    for k in (
        "scene_sha",
        "source",
        "checkpoint",
        "start",
        "shape",
        "injected",
        "seed",
        "gpu",
        "torch",
        "cuda",
        "dtype",
    ):
        assert a["meta"][k] == b["meta"][k], k
    assert a["meta"]["settings"]["offset"] != b["meta"]["settings"]["offset"]
    for k in ("paths", "metrics", "methods"):
        assert a[k] == b[k], k


def verify_scene(d, stages):
    cal = read(d, "cal")
    p = cal["period"]
    check_source(cal, "f1d9fb7")
    assert cal["methods"] == pool(p) and select(cal) == cal["selection"]
    assert cal["meta"]["shape"][0] == cal["meta"]["split"]
    cal_sha = sha((DATA / f"{d}_cal.json").read_bytes())
    jobs = {}
    for stage in stages:
        x = jobs[stage] = read(d, stage)
        cfg = x["meta"]["settings"]
        assert (
            cfg["dataset"] == d
            and x["period"] == p
            and x["meta"]["checkpoint"] == cal["meta"]["checkpoint"]
        )
        check_scores(x)
        if stage.startswith(("risk_", "mild_")):
            mild = stage.startswith("mild_")
            check_source(x, "dd50a0f" if mild else "75cb8ec")
            assert x["methods"]["long"]["period"] == p * (9 if mild else 12) // 8
            assert (
                x["methods"]["long_center"]["period"] == x["methods"]["long"]["period"]
            )
            for old_name, new_name in [("fast", "center"), ("long", "long_center")]:
                assert (
                    x["methods"][new_name]["center"] == "history"
                    and x["methods"][old_name]["center"] == "off"
                )
            if mild:
                for k in ("full", "fast", "center"):
                    assert x["metrics"][k] == jobs["risk_0"]["metrics"][k]
            assert (
                x["meta"]["observation"] == "entry"
                and x["meta"]["start"] == cal["meta"]["initial"]
            )
            v5 = json.loads(
                next((DATA.parent / "v5").glob(f"{d}_expiry*.json")).read_bytes()
            )
            old = next(
                r for r in v5["samples"] if r["round"] == 0 and r["method"] == "fast"
            )
            assert v5["meta"]["checkpoint"] == x["meta"]["checkpoint"]
            for key in ("mae", "fde", "collision", "labels"):
                assert old[key] == x["legacy"]["fast"][key], (
                    d,
                    key,
                    old[key],
                    x["legacy"]["fast"][key],
                )
            assert old["stats"]["model_calls"] == len(x["paths"]["fast"])
            for k, rows in x["samples"].items():
                assert [r["round"] for r in rows] == list(
                    range(-1, 1 if k == "full" else 4)
                )
                assert all(
                    r["g"] == len(x["paths"][k]) and r["seconds"] > 0 for r in rows
                )
                assert all(
                    t % x["methods"][k]["period"] == 0 for t in x["paths"][k][1:]
                )
            continue
        check_clock(x)
        if stage == "cal":
            continue
        assert (
            x["meta"]["calibration_sha"] == cal_sha
            and x["meta"]["split"] == cal["meta"]["split"]
        )
        if stage.endswith("whole"):
            assert x["meta"]["start"] == cal["meta"]["initial"]
        else:
            assert x["meta"]["start"] >= cal["meta"]["split"] and cfg["phase"] == "eval"
        if stage.startswith("interval_"):
            check_source(x, "46abae6")
            for arm in ("fixed", "dual", "original_period"):
                selected = (
                    cal["selection"]["choices"][arm]["name"]
                    if arm != "original_period"
                    else f"fixed{p}"
                )
                base = cal["methods"][selected]
                for variant in (
                    ["off", "graph", "both"]
                    if arm == "original_period"
                    else ["off", "graph", "history", "both"]
                ):
                    assert x["methods"][arm + "_" + variant] == dict(
                        base, center=variant
                    )
                if not stage.endswith("whole"):
                    assert (
                        x["metrics"][arm + "_off"] == jobs["eval"]["metrics"][selected]
                    )
                    assert x["paths"][arm + "_off"] == jobs["eval"]["paths"][selected]
        else:
            assert (
                x["methods"] == frozen(cal)
                and x["meta"]["source"] == cal["meta"]["source"]
            )
    for a, b in [
        ("eval", "repeat"),
        ("interval_eval", "interval_repeat"),
        ("risk_0", "risk_2"),
        ("mild_0", "mild_2"),
    ]:
        if b in jobs:
            paired(jobs[a], jobs[b])
    print(d, len(jobs), "records verified")


def verify_transfer(d, seed):
    x = read(d, f"transfer_{seed}")
    old = "extended" if seed == 777 else "seed" + str(seed)
    v6 = json.loads((DATA.parent / "spdiff" / f"{d}_{old}.json").read_bytes())
    assert x["args"]["centered"] and x["args"]["dataset"] == d and x["seed"] == seed
    assert (
        x["rng_verified"]
        and x["checkpoint"] == v6["checkpoint"]
        and x["shape"] == v6["shape"]
    )
    for file, digest in v6["files"].items():
        if file != "transfer_clock.py":
            assert x["files"][file] == digest, file
    for source in ("stddn/interval_v7.py", "transfer/transfer_clock.py"):
        body = subprocess.check_output(
            ["git", "show", f"283561e:src/{source}"], cwd=ROOT
        )
        assert sha(body) == x["files"][Path(source).name]
    rows = {r["method"]: r for r in x["samples"]}
    assert set(rows) == {"full", "fixed", "center", "graph24"}
    assert (
        rows["center"]["refresh_frames"]
        == rows["fixed"]["refresh_frames"]
        == rows["graph24"]["refresh_frames"]
    )
    assert len({r["common_n"] for r in rows.values()}) == 1
    for k, r in rows.items():
        assert r["common_n"] > 0 and r["seconds"] > 0 and 0 < r["coverage"] <= 1
        if k != "center":
            base = next(z for z in v6["samples"] if z["method"] == k)
            for field in ("mean_shift", "mae", "coverage", "calls", "scored"):
                assert base[field] == r[field], (d, seed, k, field)
    print(d, seed, "transfer verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    stages = [
        "cal",
        "eval",
        "repeat",
        "interval_eval",
        "interval_repeat",
        "interval_whole",
        "risk_0",
        "risk_2",
        "mild_0",
        "mild_2",
    ]
    for scene in SCENES:
        verify_scene(scene, stages)
    for scene in SCENES[:2]:
        for seed in (777, 778, 779):
            verify_transfer(scene, seed)
