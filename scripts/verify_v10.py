"""Offline evidence audit. Requires standard Python and a clone including Git history."""

from pathlib import Path
from collections import defaultdict
from statistics import median, mean
from functools import lru_cache
import json, hashlib, subprocess, math, sys

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "docs/measured_results/v10"
DATA = ("gc", "ucy", "eth", "hotel")
PERIOD = dict(zip(DATA, (24, 24, 16, 64)))
EXTRA = [("gc", c) for c in (1000, 1560, 760, 1100, 1280, 1880, 1976, 2040, 2284)] + [
    ("hotel", 5418)
]


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def digest(x):
    return hashlib.sha256(x).hexdigest()


@lru_cache(None)
def verify_source(ref, p, expected):
    if p == "transport_v8.py" and not ref.startswith("spdiff"):
        ref = "e9a66a4"
    folder = "stddn"
    if ref.startswith("spdiff"):
        ref = "d899aa9" if ref == "spdiff" else "4470eb6"
        if p not in (
            "response_v11.py",
            "interval_v7.py",
            "message_v10.py",
            "refresh_clock.py",
            "transport_v8.py",
        ):
            folder = "transfer"
    b = subprocess.check_output(["git", "show", f"{ref}:src/{folder}/{p}"], cwd=ROOT)
    lf = b.replace(b"\r\n", b"\n")
    cr = lf.replace(b"\n", b"\r\n")
    # Server's restored configs have one LF line after toggling dataset rebuild.
    options = [
        b,
        lf,
        cr,
        cr.replace(b"rebuild_dataset: False\r\n", b"rebuild_dataset: False\n"),
    ]
    assert expected in map(digest, options), (ref, p, expected)


def check(path):
    x = read(path)
    m = x["meta"]
    cfg = m["settings"]
    d = cfg["dataset"]
    tag = path.parent.name
    pilot = tag == "pilot"
    s = cfg.get("student", 830)
    assert path.name == f"{d}_{m['clip']}_{cfg['rep']}.json"
    assert (
        m["protocol"] == ("entry" if tag in ("entry", "cold") else "window")
        and m["dtype"] == "torch.float32"
    )
    fit = read(
        STORE.parent / "v8" / f"{d}_830.pt.json"
        if s == 830
        else STORE / "fits" / f"{d}_{s}.pt.json"
    )
    assert fit["weight"] == m["weights"] and fit["seed"] == s and fit["steps"] == 2400
    assert (
        m["checkpoint"] == read(STORE / "pilot" / f"{d}_0_0.json")["meta"]["checkpoint"]
    )
    for name, h in m["source"].items():
        verify_source(
            {
                "pilot": "fba6a6f",
                "tangent": "2920d72",
                "fixed12": "2920d72",
                "cold": "4707dbc",
            }.get(tag, "d899aa9"),
            name,
            h,
        )
    names = set(cfg["methods"])
    rows = x["samples"]
    v = x["metrics"]
    paths = x["paths"]
    assert (
        set(v) == names | {"full"} and set(paths) == names and v["live"]["drift"] == 0
    )
    assert len(rows) == len(names) * 3 and set(
        (r["round"], r["method"]) for r in rows
    ) == {(i, k) for i in (-1, 0, 1) for k in names}
    if pilot:
        for k in ("pos", "mask"):
            assert m["equivalence"][k] == {"max_abs": 0.0, "mismatch": 0}
    else:
        assert m["reference"] == "live"
    end = m["shape"][0]
    start = m["start"]
    steps = end - start
    for row in rows:
        k = row["method"]
        base = k.split("_")[0]
        a = v[k]
        assert math.isfinite(row["seconds"]) and row["seconds"] > 0
        assert (
            a["n"] == v["live"]["n"]
            and a["matched_n"] == v["live"]["matched_n"]
            and 0 < a["coverage"] <= 1
        )
        for metric in ("mae", "drift", "fde", "matched_drift", "matched_mae"):
            assert math.isfinite(a[metric]) and a[metric] >= 0
        for col in ("mae", "drift"):
            assert math.isclose(
                sum(b[col + "_sum"] for b in a["blocks"]) / a["n"],
                a[col],
                rel_tol=2e-5,
                abs_tol=1.0e-8,
            )
        if base in ("old", "full"):
            continue
        period = 1 if k == "live" else int(k.split("_")[1]) if "_" in k else PERIOD[d]
        expected = [i for i in range(start, end) if i == start or i % period == 0]
        assert paths[k] == expected and row["calls"] == len(expected), (path, k)
        if pilot:
            continue
        w = row["work"]
        calls = len(expected)
        assert w["edge_calls"] == calls and w["history_calls"] == (
            steps if base == "oracleh" else calls
        )
        assert w["receiver_calls"] == (
            steps
            if base in ("messages", "joint", "direct", "oracleh", "zero", "cold")
            else calls
        )
        assert w["proxy_calls"] == (
            steps
            if base in ("joint", "temporal", "zero", "response", "cold")
            else steps - calls
            if base == "direct"
            else 0
        )
    return x


def timing(x, k):
    return median(
        r["seconds"] * 1000
        for r in x["samples"]
        if r["method"] == k and r["round"] >= 0
    )


def collate(xs):
    out = {}
    for k in xs[0]["paths"]:
        vals = [timing(x, k) for x in xs]
        v = xs[0]["metrics"][k]
        for x in xs[1:]:
            assert (
                x["meta"]["digest"] == xs[0]["meta"]["digest"]
                and x["paths"][k] == xs[0]["paths"][k]
            )
            for m in (
                "drift",
                "mae",
                "fde",
                "matched_drift",
                "coverage",
                "tp",
                "fp",
                "fn",
            ):
                assert math.isclose(x["metrics"][k][m], v[m], abs_tol=1.0e-6), (k, m)
        out[k] = dict(
            ms=median(vals),
            min_ms=min(vals),
            max_ms=max(vals),
            runs=vals,
            calls=next(r["calls"] for r in xs[0]["samples"] if r["method"] == k),
            **{u: y for u, y in v.items() if u != "blocks"},
        )
    return out


def transfer(group="spdiff"):
    new = group == "spdiff11"
    files = sorted((STORE / group).glob("*.json"))
    assert len(files) == 6
    ret = {}
    for d in ("gc", "ucy"):
        rows = defaultdict(list)
        checkpoints = set()
        for seed in (777, 778, 779):
            x = read(STORE / group / f"{d}_{seed}.json")
            checkpoints.add(x["checkpoint"])
            assert (
                x["rng_verified"]
                and x["seed"] == seed
                and x["args"]["messages"]
                and x["args"]["weights"] == "multi300"
            )
            assert (
                x["proxy"]
                == read(STORE.parent / "v8/spdiff" / f"{d}_t.pt.json")["weight"]
            )
            for f, h in x["files"].items():
                if "/" not in f:
                    verify_source(group, f, h)
            by = {r["method"]: r for r in x["samples"]}
            assert (
                set(by)
                == set(
                    (
                        "full response zero joint"
                        if new
                        else "full fixed fixed4 messages joint delta direct oracleh"
                    ).split()
                )
                and by["full"]["mean_shift"] == 0
            )
            for k, r in by.items():
                if k not in ("fixed4", "full"):
                    assert r["refresh_frames"] == by["joint"]["refresh_frames"]
                assert (
                    r["seconds"] > 0
                    and r["common_n"] == by["full"]["common_n"]
                    and r["scored"] == by["full"]["scored"]
                )
                rows[k].append(r)
        assert len(checkpoints) == 1
        ret[d] = {
            k: {
                q: mean(u[q] for u in x)
                for q in (
                    "seconds",
                    "mean_shift",
                    "mae",
                    "coverage",
                    "common_shift",
                    "p95_shift",
                    "calls",
                )
            }
            for k, x in rows.items()
        }
    return ret


def audit(groups):
    result = {}
    seen = {}
    n = 0
    for folder in groups:
        if folder.startswith("spdiff"):
            result[folder] = transfer(folder)
            print(folder, 6)
            continue
        if folder == "diagnosis":
            for d in DATA:
                dg = read(STORE / f"diagnosis/{d}.json")
                assert (
                    dg["data"]
                    == read(STORE / f"confirm/{d}_0_0.json")["meta"]["digest"]
                )
                for k, h in dg["source"].items():
                    verify_source("4470eb6", k, h)
                for mode in ["window", "entry"]:
                    for k in ("joint", "response"):
                        v = dg["modes"][mode]["controls"][k]
                        assert (
                            v["checked_prefix"] == dg["cut"]
                            and v["changed_suffix"] > 0
                            and v["period_one_equal"]
                        )
            print("diagnosis 4")
            continue
        where = STORE / folder
        items = EXTRA if folder in ("extra", "fixed12") else [(d, 0) for d in DATA]
        reps = (
            [0]
            if folder in ("pilot", "cold")
            else [831, 832]
            if folder == "seeds"
            else [0, 1, 2]
        )
        assert len(list(where.glob("*.json"))) == len(items) * len(reps), folder
        result[folder] = {}
        for d, c in items:
            xs = [check(where / f"{d}_{c}_{r}.json") for r in reps]
            n += len(xs)
            for x in xs:
                k = (d, c)
                h = x["meta"]["digest"]
                assert seen.setdefault(k, h) == h
            if folder == "seeds":
                for r, x in zip(reps, xs):
                    result[folder][f"{d}_{r}"] = collate([x])
            else:
                result[folder][d if c == 0 else f"{d}_{c}"] = collate(xs)
        print(folder, len(items) * len(reps))
    print("STDDN files", n, "distinct clips", len(seen))
    return result


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Run Python without -O")
    out = audit(
        sys.argv[1:]
        or "pilot confirm extra entry seeds tangent fixed12 cold spdiff spdiff11 diagnosis".split()
    )
    if not sys.argv[1:]:
        s = json.dumps(out, sort_keys=True, indent=1, allow_nan=False) + "\n"
        p = STORE / "summary.json"
        if p.exists():
            assert s == p.read_text(), "Summary mismatch"
        else:
            p.write_bytes(s.encode())
        print("PASS")
