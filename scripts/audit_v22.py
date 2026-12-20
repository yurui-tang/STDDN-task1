"""V22 independent CPU audit. The three seeds are repeated fits, NOT new files."""

from pathlib import Path
import json, sys, numpy as np, statistics as st
from audit_v20 import read, sha, dump, audit, check_paths
from select_v22 import select, BASE, DEV, MODES


def near(data, names):
    # Same unfilled support for the 5 locked primary methods only, at every seed.
    ok = (
        np.logical_and.reduce([np.isfinite(data[k]).all(-1) for k in names])
        & data["valid"]
    )
    den = 0
    added = {k: 0 for k in names}
    lost = added.copy()
    nref = 0
    for t in np.flatnonzero(ok.sum(1) > 1):
        ids = np.flatnonzero(ok[t])
        i, j = np.triu_indices(len(ids), 1)
        den += len(i)
        for k in names:
            p = data[k][t, ids].astype("float64")
            diff = p[i] - p[j]
            c = np.einsum("ij,ij->i", diff, diff) < 0.25
            if k == "live":
                ref = c
                nref += int(c.sum())
            added[k] += int((c & ~ref).sum())
            lost[k] += int((ref & ~c).sum())
    return {
        k: dict(
            pair_frames=den,
            near_live=nref,
            added=added[k],
            missed=lost[k],
            xor=added[k] + lost[k],
        )
        for k in names
    }


def compare(x, y):
    n = len(x)
    rng = np.random.default_rng(22015)
    ids = rng.integers(0, n, size=(20000, n))
    d = y - x
    lo, hi = np.quantile(d[ids].mean(1), [0.025, 0.975])
    w = int((d > 0).sum())
    l = int((d < 0).sum())
    from math import comb

    sign = min(
        1.0, 2 * sum(comb(w + l, k) for k in range(min(w, l) + 1)) / 2 ** (w + l)
    )
    return dict(
        gain_pct=float(100 * (1 - x.mean() / y.mean())),
        wins=w,
        ties=n - w - l,
        n=n,
        mm_saved=d.mean(),
        lo=lo,
        hi=hi,
        loo_min=(d.sum() - d.max()) / (n - 1),
        sign_p=sign,
    )


def run(root, old, out, dev=False):
    out.mkdir(exist_ok=True, parents=True)
    s = select(root)
    assert s == read(root / "selection.json")
    winner = s["winner"]
    assert winner == "phase"
    train = read(old / "collect/eth.json")
    release = read(root / "release.json")
    assert (
        release["files"] == train["files"]
        and release["teacher"] == train["teacher"]
        and release["sha"] == sha(root / "release.pt")
    )
    test = read(root / "external/test.json")
    assert len(test) == 12
    for d, v in test.items():
        assert sha(root / "external" / (d + ".npy")) == v["npy"]
        if v["group"] != "C":
            assert (
                read(old / "late/external/late.json")["late" + d[4:]]["last"]
                < v["first"]
            )
    primary = BASE + [winner]
    seeds = [1901, 1902, 1903]
    notes = []
    files = []
    timings = []
    records = {}
    fingers = {}
    stats = {}
    sources = set()
    samples = []
    for f in sorted((root / "weights").glob("*.json")):
        v = read(f)
        h = v["spectrum"]
        k = v["kind"]
        seed = v["seed"]
        sources.add(v["source"])
        assert (
            sha(f.with_suffix(".pt")) == v["weight"]
            and v["train"] == sha(old / "collect/eth.json")
            and v["initial"] == read(old / "weights/eth_feature_1801.json")["initial"]
        )
        assert v["steps"] == 6000 and v["params"] == 17120 and v["pairs"] == 262144
        assert v["bank"] == (
            release["sha"]
            if k.startswith("phase") or k == "release"
            else read(old / "late/transitions.json")["sha"]
        )
        assert all(a >= b >= 0 for a, b in zip(h, h[1:]))
        notes.append(
            dict(
                method=k,
                seed=seed,
                population=v["population"],
                absent=v["absent"],
                short=v["short"],
                steps=6000,
                top2=sum(h[:2]) / sum(h),
                top8=sum(h[:8]) / sum(h),
                seconds=v["seconds"],
            )
        )
    assert len(notes) >= 16 and (dev or len(notes) == 18)
    dump(out, "train", notes)
    dump(
        out,
        "selection",
        [
            dict(method=k, **v)
            for k, v in sorted(s["development"].items(), key=lambda t: t[1]["worst"])
        ],
    )
    for p in MODES:
        tasks = [(f"{q}_{p}1901", 1901, 0, DEV) for q in ["screen", "extra"]]
        if not dev:
            tasks += [(f"test_{p}{seed}", seed, 0, list(test)) for seed in seeds] + [
                ("time_" + p, 1901, i, ["eth"]) for i in range(5)
            ]
        for ph, seed, rep, ds in tasks:
            for d in ds:
                f = root / ph / f"{d}_{rep}.json"
                rec = read(f)
                meta = rec["meta"]
                cfg = meta["settings"]
                ms = rec["metrics"]
                names = cfg["methods"]
                timed = ph.startswith("time")
                held = ph.startswith("test")
                assert (
                    cfg["rep"] == rep
                    and cfg["seed"] == seed
                    and cfg["phase"] == ph
                    and cfg["protocol"] == p
                    and meta["record"] == d
                    and meta["checkpoint"] == train["teacher"]
                )
                assert meta["digest"] == fingers.setdefault(d, meta["digest"]) and cfg[
                    "rounds"
                ] == int(timed)
                assert meta["source"]["axis_v22.py"] in sources
                assert (
                    meta["student"]["base"]
                    == read(old / "weights/eth_feature_1801.json")["initial"]
                )
                for k in set(names) - {"base", "live"}:
                    assert meta["student"][k] == sha(
                        root / "weights" / f"eth_{k}_{seed}.pt"
                    )
                    if k in ("pool", "birth"):
                        assert meta["student"][k] == sha(
                            old / "late/weights" / f"eth_{k}_{seed}.pt"
                        )
                check_paths(rec)
                assert len({tuple(rec["paths"][k]["history"]) for k in names[1:]}) == 1
                if timed or held:
                    assert names == primary + (
                        s["controls"] if held and seed == 1901 else []
                    )
                if timed:
                    assert stats.setdefault(p, ms) == ms
                    assert len(rec["samples"]) == 10
                    for rnd in (-1, 0):
                        order = names if (rep + rnd) % 2 == 0 else names[::-1]
                        i = (rep * 3 + 1 + rnd) % 5
                        assert [a[2] for a in rec["samples"] if a[0] == rnd] == order[
                            i:
                        ] + order[:i]
                    for rnd, rank, k, sec in rec["samples"]:
                        assert sec > 0
                        samples.append(
                            dict(
                                protocol=p,
                                rep=rep,
                                round=rnd,
                                rank=rank,
                                method=k,
                                ms=sec * 1000,
                            )
                        )
                else:
                    assert len(rec["samples"]) == len(names) and all(
                        a[0] == -1 for a in rec["samples"]
                    )
                if rep:
                    continue
                with np.load(f.with_suffix(".npz")) as buf:
                    data = {k: buf[k] for k in buf.files}
                # Reuse the verified raw point checks. Custom primary-only event support below.
                audit(root, ph, d, data, rec, [], [], None, compute_events=False)
                prior = (
                    (
                        old
                        / "late"
                        / ("timed_" + p if timed else p + "1901")
                        / f"{d}_0.npz"
                    )
                    if not held
                    else root / f"test_{p}1901" / f"{d}_0.npz"
                )
                if not held or seed != 1901:
                    with np.load(prior) as orig:
                        for k in ["live", "base", "valid", "label", "injection"] + (
                            [] if held else ["pool", "birth"]
                        ):
                            assert np.array_equal(orig[k], data[k], equal_nan=True), (
                                ph,
                                d,
                                k,
                            )
                events = near(data, primary) if held else {}
                for k, m in ms.items():
                    row = dict(
                        protocol=p,
                        run=ph,
                        seed=seed,
                        file=d,
                        method=k,
                        mm=m["drift"] * 1000,
                        common_mm=m["common_drift"] * 1000,
                        mae=m["mae"],
                        fde=m["fde"],
                        peak=m["peak_mm"],
                        p99=m["p99_mm"],
                        coverage=m["coverage"],
                        mask_diff=m["mask_diff"],
                        n=m["n"],
                        common_n=m["common_n"],
                        calls=len(rec["paths"][k]["history"]),
                    )
                    files.append(row)
                    if held:
                        row.update(events.get(k, {}))
                        records[p, seed, d, k] = row
    for row in files:
        for a in ["pair_frames", "near_live", "added", "missed", "xor"]:
            row.setdefault(a, None)
    dump(out, "clips", files)
    if dev:
        return
    dump(out, "samples", samples)
    totals = []
    comparisons = []
    success = True
    for p in MODES:
        time = {
            k: [
                v["ms"]
                for v in samples
                if v["protocol"] == p and v["round"] == 0 and v["method"] == k
            ]
            for k in primary
        }
        for k, x in time.items():
            assert len(x) == 5
            med = st.median(x)
            m = stats[p][k]
            timings.append(
                dict(
                    protocol=p,
                    method=k,
                    median=med,
                    minimum=min(x),
                    maximum=max(x),
                    vs_live=st.median(time["live"]) / med,
                    vs_pool=med / st.median(time["pool"]),
                    mm=m["drift"] * 1e3,
                    calls=len(
                        read(root / ("time_" + p) / "eth_0.json")["paths"][k]["history"]
                    ),
                )
            )
        success &= st.median(time[winner]) <= 1.05 * st.median(time["pool"])

        def vec(k, ss):
            return np.array(
                [st.mean(records[p, r, d, k]["mm"] for r in ss) for d in test]
            )

        for ss in [[s] for s in seeds] + [seeds]:
            tag = ss[0] if len(ss) == 1 else "mean"
            for k in primary + (s["controls"] if tag == 1901 else []):
                xs = [records[p, i, d, k] for i in ss for d in test]
                r = dict(protocol=p, seed=tag, method=k)
                r.update(
                    {
                        a: st.mean(x[a] for x in xs)
                        for a in ["mm", "common_mm", "mae", "fde", "p99", "coverage"]
                    }
                )
                r["max_peak"] = max(x["peak"] for x in xs)
                for a in [
                    "mask_diff",
                    "xor",
                    "pair_frames",
                    "near_live",
                    "added",
                    "missed",
                ]:
                    r[a] = sum(x[a] for x in xs) if k in primary else None
                totals.append(r)
                if k in ("live", winner):
                    continue
                c = compare(vec(winner, ss), vec(k, ss))
                comparisons.append(dict(protocol=p, seed=tag, ref=k, **c))
                if k in ("pool", "birth"):
                    success &= bool(
                        c["wins"] > 6 if tag == "mean" else c["mm_saved"] > 0
                    )
    for name, a in [
        ("totals", totals),
        ("comparisons", comparisons),
        ("time", timings),
    ]:
        dump(out, name, a)
    decision = dict(
        winner=winner,
        passed=bool(success),
        files=len(test),
        updates=6000 * len(notes),
        formal=len(samples) // 2,
        screen=16,
        heldout_records=72,
    )
    print(decision)
    (out / "decision.json").write_text(json.dumps(decision, indent=2))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), dev="--dev" in sys.argv)
