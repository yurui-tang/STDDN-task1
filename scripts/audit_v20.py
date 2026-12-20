"""Independent CPU audit of V18-V20. No training, torch, CUDA, caches or network required."""
from pathlib import Path
from collections import defaultdict
from statistics import mean, median
import argparse, csv, hashlib, json
import numpy as np

DEV = "gc ucy eth hotel".split()
A = "gate bi03 bi08 uni01 uni03 uni08".split()
B = "030 bottleneck corner corridor".split()
ROOT = Path(__file__).resolve().parents[1]
U = list(json.loads((ROOT / "docs/v20_external.json").read_text()))
PLANS = {
    **{k: DEV for k in "main entry seed1802 seed1803 qmain qentry lmain risk".split()},
    **{k: A for k in "held held_entry held1802 held1803 qseen".split()},
    **{k: B for k in "qfinal qfinal_entry".split()},
    **{k: U for k in "uo uo_entry uo1902 uo1903".split()},
}
TIMED = {"main", "qmain", "lmain"}


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(out, key, items):
    if not items:
        return
    with (out / (key + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        c = csv.DictWriter(f, fieldnames=items[0].keys())
        c.writeheader()
        c.writerows(items)


def close(a, b, tol=1e-6):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


def dist(a, b):
    return np.linalg.norm(a.astype("float64") - b.astype("float64"), axis=-1)


def short(keys):
    # keys = pair*(frames+1)+time in sorted order. Missing frames break a run.
    if not len(keys):
        return keys
    runs = np.diff(np.r_[0, np.flatnonzero(np.diff(keys) != 1) + 1, len(keys)])
    return keys[np.repeat(runs <= 25, runs)]


def behavior(z, valid, phase, d):
    # Use ONE common set across all methods of this recording/phase, before filling.
    mask = valid.copy()
    for v in z.values():
        mask &= np.isfinite(v[..., 0])
    frames, n = valid.shape
    rads = np.arange(3, 8) / 10

    def parts():
        for t in np.flatnonzero(mask.sum(1) > 1):
            ids = np.flatnonzero(mask[t])
            i, j = np.triu_indices(len(ids), 1)
            yield np.stack((np.full_like(i, t), ids[i], ids[j]), 1).astype("int32")

    keys = np.concatenate(list(parts()))
    den = len(keys)
    # Skip disjoint samples beyond the largest radius without approximating distances.
    events = {}
    for k, p in z.items():
        bins = []
        pairs = []
        for start in range(0, den, 150000):
            t, i, j = keys[start : start + 150000].T
            delta = p[t, i].astype("float64") - p[t, j].astype("float64")
            ds = np.einsum("ij,ij->i", delta, delta)
            use = ds < rads[-1] ** 2
            bins.append(np.searchsorted(rads * rads, ds[use], side="right"))
            pairs.append(
                ((i[use].astype("int64") * n + j[use]) * (frames + 1) + t[use])
            )
        ids = np.concatenate(pairs)
        sort = np.argsort(ids)
        events[k] = (ids[sort], np.concatenate(bins)[sort])
    for rad_idx, r in enumerate(rads):
        base, code = events["live"]
        ref = base[code <= rad_idx]
        filtered = short(ref)
        for k, (ids, codes) in events.items():
            use = ids[codes <= rad_idx]
            for typ, b, a in [("all", ref, use), ("runs_le_25", filtered, short(use))]:
                hit = len(np.intersect1d(a, b, assume_unique=True))
                cm = mm = None
                if typ == "all" and rad_idx == 2:
                    xor = np.setxor1d(a, b, assume_unique=True)
                    pid, t = np.divmod(xor, frames + 1)
                    i, j = np.divmod(pid, n)
                    ref_vec = z["live"][t, i].astype("float64") - z["live"][
                        t, j
                    ].astype("float64")
                    vec = z[k][t, i].astype("float64") - z[k][t, j].astype("float64")
                    margins = np.abs(np.linalg.norm(ref_vec, axis=1) - 0.5)
                    assert np.all(
                        margins <= np.linalg.norm(vec - ref_vec, axis=1) + 1e-12
                    )
                    cm = int((margins >= 0.01).sum())
                    mm = int((margins >= 0.001).sum())
                yield dict(
                    margin_ge_1cm=cm,
                    margin_ge_1mm=mm,
                    phase=phase,
                    scene=d,
                    method=k,
                    radius=r,
                    rule=typ,
                    pairs=den,
                    reference=len(b),
                    observed=len(a),
                    added=len(a) - hit,
                    missed=len(b) - hit,
                    xor=len(a) + len(b) - 2 * hit,
                )


def audit(root, phase, d, trace, r, events, proof, old, *, compute_events=True):
    m = r["metrics"]
    valid = trace["valid"]
    inj = trace["injection"]
    ref = trace["live"]
    label = trace["label"]
    full = trace["live_filled"]
    assert not (valid & inj).any() and not valid[: r["meta"]["start"] + 1].any()
    last = valid & (
        np.arange(len(valid))[:, None]
        == (valid * np.arange(len(valid))[:, None]).max(0)
    )
    raw = {}
    filled = {}
    for k, stat in m.items():
        p = trace[k]
        f = trace[k + "_filled"]
        raw[k] = p
        filled[k] = f[valid]
        ok = valid & np.isfinite(p).all(-1)
        common = ok & np.isfinite(ref).all(-1)
        assert np.array_equal(p[ok], f[ok]) and np.array_equal(
            p[inj], ref[inj], equal_nan=True
        )
        assert (
            valid.sum() == stat["n"]
            and common.sum() == stat["common_n"]
            and (valid & (np.isfinite(p[..., 0]) != np.isfinite(ref[..., 0]))).sum()
            == stat["mask_diff"]
        )
        close(float(ok.sum() / valid.sum()), stat["coverage"])
        close(dist(f[valid], full[valid]).mean(), stat["drift"], 2e-7)
        close(dist(f[valid], label[valid]).mean(), stat["mae"])
        close(dist(f[last], label[last]).mean(), stat["fde"])
        both = dist(p[common], ref[common]) * 1e3
        close(both.mean(), stat["common_drift"] * 1e3, 1e-5)
        close(both.max(), stat["peak_mm"], 1e-5)
        # FP32 quantile index differs from NumPy by up to one order statistic.
        idx = 0.99 * (len(both) - 1)
        q = np.sort(both)
        assert (
            q[int(idx) - 1] - 1e-4
            <= stat["p99_mm"]
            <= q[min(len(q) - 1, int(idx) + 2)] + 1e-4
        )
    if old and phase == "main":
        with np.load(old / "matched" / f"{d}_0_0.npz") as prev:
            for k, b in [
                ("base", "both_8"),
                ("features_8", "features_8"),
                ("live", "live"),
                ("valid", "valid"),
            ]:
                assert np.array_equal(trace[k], prev[b], equal_nan=True), (k, d)
    for a, b in [
        ("base", "fold"),
        ("wide", "lift"),
        ("old", "old-off"),
        ("old-dense", "old-dense-off"),
        ("impulse", "impulse-move"),
    ]:
        if a not in raw or b not in raw:
            continue
        pa, pb = raw[a], raw[b]
        common = valid & np.isfinite(pa[..., 0]) & np.isfinite(pb[..., 0])
        ta, tb = (r["paths"][k]["history"] for k in (a, b))
        diff = dist(pa[common], pb[common]) * 1e3
        proof.append(
            dict(
                phase=phase,
                scene=d,
                first=a,
                second=b,
                calls_a=len(ta),
                calls_b=len(tb),
                changed_ticks=len(set(ta) ^ set(tb)),
                equal=np.array_equal(pa, pb, equal_nan=True),
                mm=dist(filled[a], filled[b]).mean() * 1000,
                max_common_mm=diff.max(),
                changed_mask=int(
                    ((np.isfinite(pa[..., 0]) != np.isfinite(pb[..., 0])) & valid).sum()
                ),
            )
        )
    if compute_events and phase not in (
        "seed1802",
        "seed1803",
        "held1802",
        "held1803",
        "uo1902",
        "uo1903",
    ):
        events.extend(behavior(raw, valid, phase, d))


def check_paths(rec):
    meta = rec["meta"]
    start = meta["start"]
    end = meta["shape"][0]
    allsteps = list(range(start, end))
    assert meta["dt"] == 0.08
    for key, path in rec["paths"].items():
        h = path["history"]
        assert h == sorted(set(h))
        if key.startswith("old"):
            continue
        if key in ("live", "base-exact"):
            expected = allsteps
        elif key.endswith("solo"):
            expected = []
        else:
            g = 16 if key.endswith("16") else 8
            expected = [t for t in allsteps if t == start or t % g == 0]
        if key.endswith("move"):
            new = set(h) - set(expected)
            assert new.issubset(set(path["checks"])) and set(expected) - set(h) == {
                t + 4 for t in new
            }
        else:
            assert h == expected, (key, len(h), len(expected))
        assert path["space"] == (
            len(h)
            if key in ["features_8", "base-history", "base-block"]
            else len(allsteps)
        )


def schedules(raw, out):
    rows = []
    for d in DEV:
        ref = raw / "risk" / (d + "_0.json")

        src = raw / "schedule" / (d + ".json")
        if not src.exists():
            continue
        z = read(src)
        assert sha(ref) == z["source"]
        records = z["tests"]
        assert len(records) == 22
        with np.load(src.with_suffix(".npz")) as pred, np.load(
            ref.with_suffix(".npz")
        ) as anchor:
            assert np.array_equal(
                pred["legacy_exact"], anchor["old-dense"], equal_nan=True
            )
            assert np.array_equal(pred["remember_exact"], pred["dense"], equal_nan=True)
            for k, v in records.items():
                x = pred[k]
                mask = anchor["valid"]
                live = anchor["live_filled"]
                inj = anchor["injection"]
                assert np.array_equal(x[inj], anchor["live"][inj], equal_nan=True)
                if v["wanted"] is not None:
                    assert v["matched"] == (v["wanted"] == v["actual"])
                    ticks = records[k.split("_")[0] + "_exact"]["actual"]
                    assert len(v["wanted"]) == len(ticks)
                    if not k.endswith("even"):
                        assert sorted(np.diff(ticks)) == sorted(np.diff(v["wanted"]))
                common = (
                    mask & np.isfinite(x[..., 0]) & np.isfinite(anchor["live"][..., 0])
                )
                drift = dist(x[common], live[common]) * 1000
                rows.append(
                    dict(
                        scene=d,
                        method=k,
                        matched=v["matched"],
                        calls=len(v["actual"]),
                        mm=v["mm"],
                        common_mm=drift.mean(),
                        mae=v["mae"],
                        fde=v["fde"],
                    )
                )
    dump(out, "schedules", rows)
    return len(rows)


def active_replays(raw, out):
    rows = []
    for d in DEV:
        src = raw / "active" / (d + ".json")
        if not src.exists():
            continue
        ref = raw / "risk" / (d + "_0.json")
        a = read(src)
        assert sha(ref) == a["source"]
        ticks = read(ref)["paths"]["old-dense"]["history"]
        order = a["opportunities"]
        cases = a["tests"]
        assert len(cases) == 10 and cases["exact"]["actual"] == ticks
        with np.load(src.with_suffix(".npz")) as pred, np.load(
            ref.with_suffix(".npz")
        ) as trace:
            assert np.array_equal(pred["exact"], trace["old-dense"], equal_nan=True)
            for k, x in cases.items():
                assert x["matched"] == (x["actual"] == x["wanted"]) and len(
                    x["wanted"]
                ) == len(ticks)
                rank = lambda t: [order.index(i) for i in t]
                if k != "even":
                    assert sorted(np.diff(rank(ticks))) == sorted(
                        np.diff(rank(x["wanted"]))
                    )
                p = pred[k]
                m = (
                    trace["valid"]
                    & np.isfinite(trace["live"][..., 0])
                    & np.isfinite(p[..., 0])
                )
                mm = dist(p[m], trace["live"][m]).mean() * 1000
                rows.append(
                    dict(
                        scene=d,
                        method=k,
                        matched=x["matched"],
                        calls=len(x["actual"]),
                        mm=x["mm"],
                        common_mm=mm,
                        mae=x["mae"],
                        fde=x["fde"],
                    )
                )
    dump(out, "active", rows)
    return len(rows)


def onset(raw, out):
    rows = []
    for phase in ["entry", "qentry", "held_entry", "qfinal_entry", "uo_entry"]:
        for d in PLANS[phase]:
            path = raw / phase / (d + "_0.npz")
            if not path.exists():
                continue
            with np.load(path) as z:
                ref = z["live"]
                inj = z["injection"]
                valid = z["valid"]
                i, j = np.nonzero(inj)
                options = [
                    k
                    for k in ("base", "features_8", "impulse", "wide", "orbit", "lift")
                    if k in z
                ]
                traj = {k: z[k] for k in options}
                for age in (3, 7, 15, 23, 31, 47):
                    mask = i + age < len(ref)
                    t = i[mask] + age
                    w = j[mask]
                    use = np.isfinite(ref[t, w, 0])
                    for p in traj.values():
                        use &= np.isfinite(p[t, w, 0])
                    use &= ~np.logical_or.reduce([inj[t - s, w] for s in range(age)])
                    if not use.any():
                        continue
                    for key, p in traj.items():
                        diff = dist(p[t[use], w[use]], ref[t[use], w[use]]) * 1000
                        rows.append(
                            dict(
                                phase=phase,
                                scene=d,
                                age=age,
                                method=key,
                                points=len(diff),
                                scored=int(valid[t[use], w[use]].sum()),
                                mm=diff.mean(),
                                peak_mm=diff.max(),
                            )
                        )
    dump(out, "onset", rows)


def mixed(raw, out):
    rows = []
    for d in DEV:
        f = raw / "mix" / (d + ".json")
        if not f.exists():
            continue
        info = read(f)
        with np.load(f.with_suffix(".npz")) as a:
            z, u, v, g, wo = [a[k] for k in ["z", "u", "v", "g", "wo"]]
        y = np.maximum(0, np.stack([z, z + u, z + v, z + u + v]))
        diff = y[3] - y[2] - y[1] + y[0]
        # Alternative independent geometry: integrate the v increment over the u interval.
        overlap = np.maximum(
            0,
            np.minimum(np.maximum(z, z + u), np.maximum(-v, 0))
            - np.maximum(np.minimum(z, z + u), np.minimum(-v, 0)),
        )
        assert np.max(np.abs(diff - np.sign(u * v) * overlap)) < 1e-12
        assert np.all(np.abs(diff @ wo.T) <= overlap @ np.abs(wo.T) + 1e-12)
        assert len(z) == info["points"] == read(raw / "diag" / (d + ".json"))["points"]
        assert int((overlap > 1e-12).sum()) == info["overlap_units"]
        close(
            np.sqrt(np.mean(np.sum((diff @ wo.T) ** 2, axis=-1))),
            info["mixed_rms"],
            1e-12,
        )
        measure = info.pop("local_error")
        truth = np.maximum(0, z + u + g) @ wo.T
        for i, k in enumerate(["held", "space", "history", "both"]):
            close(
                np.sqrt(np.mean(np.sum((y[i] @ wo.T - truth) ** 2, axis=-1))),
                measure[i],
                1e-12,
            )
            info[k] = measure[i]
        del info["script"]
        rows.append(info)
    dump(out, "interaction", rows)
    return len(rows)


def main(args):
    raw, out = args.root, args.out
    out.mkdir(exist_ok=True, parents=True)
    results = []
    trials = []
    events = []
    proof = []
    summary = {}
    lags = []
    learn = []
    pairs = []
    source = {}
    datasets = {}
    samples = 0
    groups = 0
    for path in sorted((raw / "weights").glob("*.json")):
        log = read(path)
        d = log["dataset"]
        k = log["method"]
        s = log["seed"]
        orig = raw / "collect" / (d + ".json")
        assert log["train"] == sha(orig) and log["weight"] == sha(
            path.with_suffix(".pt")
        )
        assert log["initial"] == (
            read(raw / "weights" / f"{d}_wide_{s}.json")["weight"]
            if k == "lift"
            else read(raw / "weights" / f"{d}_feature_1801.json")["initial"]
        )
        assert len(read(orig)["files"]) == 3
        learn.append(
            dict(
                scene=d,
                student=k,
                seed=s,
                updates=log["steps"],
                seconds=log["seconds"],
                size=log.get("width", ""),
                params=log.get("params", ""),
                n=log.get("pairs", log.get("windows")),
            )
        )
    for path in sorted((raw / "diag").glob("*.json")):
        t = read(path)
        assert (
            t["rank"] == t["visible"] < t["width"]
            and max(t["fold_error"], t["null_error"]) < 1e-4
        )
        for k, z in t["methods"].items():
            assert (
                z["max_formula_error"] < 1e-4
                and sum(i["n"] for i in z["lags"][1:]) == t["points"]
            )
            for g in z["lags"]:
                assert g["identity"] < 1e-11
                close(g["cross"] / g["anchor"], g["best_scalar"])
                close(
                    g["corrected"], g["current"] + g["anchor"] - 2 * g["cross"], 1e-11
                )
                lags.append(
                    dict(
                        scene=t["record"],
                        method=k,
                        **g,
                        max_formula_error=z["max_formula_error"],
                        fold_error=t["fold_error"],
                        null_error=t["null_error"],
                    )
                )
    for ph, scenes in PLANS.items():
        if args.phases and ph not in args.phases:
            continue
        reps = 5 if ph in TIMED else 1
        stage = {}
        times = defaultdict(list)
        for d in scenes:
            trainer = d if d in DEV else "eth"
            src = read(raw / "collect" / (trainer + ".json"))
            proc = [read(raw / ph / f"{d}_{i}.json") for i in range(reps)]
            rec = proc[0]
            m = rec["metrics"]
            meta = rec["meta"]
            stage[d] = {}
            groups += 1
            assert (
                meta["digest"] == datasets.setdefault(d, meta["digest"])
                and meta["checkpoint"] == src["teacher"]
            )
            for k, v in meta["student"].items():
                key = "feature" if k == "base" else k
                s = 1801 if k == "base" else meta["settings"]["seed"]
                log = read(raw / "weights" / f"{trainer}_{key}_{s}.json")
                assert v == log["initial" if k == "base" else "weight"]
            for i, row in enumerate(proc):
                mm = row["meta"]
                ss = mm["settings"]
                samples += 1
                assert (
                    mm["record"] == d
                    and ss["rep"] == i
                    and ss["phase"] == ph
                    and ss["d"] == trainer
                    and ss["protocol"] == ("entry" if "entry" in ph else "window")
                )
                assert (
                    mm["student"] == meta["student"]
                    and mm["digest"] == meta["digest"]
                    and mm["checkpoint"] == meta["checkpoint"]
                )
                assert row["paths"] == rec["paths"]
                check_paths(row)
                assert row["metrics"] == m, (ph, d, i)
                for key, v in mm["source"].items():
                    assert source.setdefault(key, v) == v, key
                for rnd in range(-1, int(ph in TIMED)):
                    rows = [q for q in row["samples"] if q[0] == rnd]
                    assert len(rows) == len(m) and set(q[2] for q in rows) == set(m)
                assert len(row["samples"]) == len(m) * (1 + int(ph in TIMED))
                for rnd, rank, k, sec in row["samples"]:
                    assert sec > 0
                    trials.append(
                        dict(
                            phase=ph,
                            scene=d,
                            rep=i,
                            round=rnd,
                            rank=rank,
                            method=k,
                            seconds=sec,
                        )
                    )
                    if rnd >= 0:
                        times[k].append(sec * 1000)
            if not args.scalars:
                with np.load(raw / ph / f"{d}_0.npz") as trace:
                    audit(raw, ph, d, trace, rec, events, proof, args.v17)
            for k, b in m.items():
                measured = times[k][-reps:]
                vals = dict(
                    mm=b["drift"] * 1e3,
                    common_mm=b["common_drift"] * 1e3,
                    mae=b["mae"],
                    fde=b["fde"],
                    p99=b["p99_mm"],
                    peak=b["peak_mm"],
                    coverage=b["coverage"],
                    mask_diff=b["mask_diff"],
                    points=b["n"],
                    calls=len(rec["paths"][k]["history"]),
                    steps=rec["paths"][k]["space"],
                    ms=median(measured) if measured else None,
                )
                stage[d][k] = vals
                results.append(dict(phase=ph, scene=d, method=k, **vals))
        avg = {}
        for k in m:
            avg[k] = {}
            for field in stage[d][k]:
                fn = (
                    max
                    if field == "peak"
                    else sum
                    if field in ["mask_diff", "points", "calls", "steps"]
                    else mean
                )
                avg[k][field] = (
                    fn(x[k][field] for x in stage.values())
                    if stage[d][k][field] is not None
                    else None
                )
            results.append(dict(phase=ph, scene="macro", method=k, **avg[k]))
        for ref in (
            "live",
            "features_8",
            "base",
            "feature",
            "force",
            "wide",
            "plain",
            "thin",
            "orbit",
            "lift",
        ):
            if ref not in avg:
                continue
            for k, v in avg.items():
                if k == ref:
                    continue

                def gains(rows):
                    a = sum(x[ref]["mm"] for x in rows)
                    b = sum(x[k]["mm"] for x in rows)
                    return 100 * (1 - b / a) if a else None

                leave = [gains([stage[j] for j in scenes if d != j]) for d in scenes]
                pairs.append(
                    dict(
                        phase=ph,
                        reference=ref,
                        candidate=k,
                        files=len(scenes),
                        lower_drift=sum(
                            x[k]["mm"] < x[ref]["mm"] for x in stage.values()
                        ),
                        gain_pct=gains(stage.values()),
                        leave_one_min=min(leave) if ref != "live" else None,
                        leave_one_max=max(leave) if ref != "live" else None,
                        speedup=avg[ref]["ms"] / v["ms"] if v["ms"] else None,
                        faster=sum(x < y for x, y in zip(times[k], times[ref]))
                        if v["ms"]
                        else None,
                    )
                )
        summary[ph] = dict(average=avg, recordings=stage)
        print(
            "PASS",
            ph,
            len(scenes),
            {
                k: round(v["mm"], 5)
                for k, v in avg.items()
                if k in ["base", "feature", "force", "impulse", "wide", "orbit", "lift"]
            },
            flush=True,
        )
    n_mix = mixed(raw, out)
    n_schedule = schedules(raw, out)
    n_active = active_replays(raw, out)
    if not args.scalars:
        onset(raw, out)
    if not args.phases:
        assert n_schedule == 88 and n_active == 40 and n_mix == 4
        assert len(learn) == 4 * (3 * 3 + 5 + 1) + 2 * 3 and len(lags) == 14 * 9 * 8
        for d in DEV:
            assert (
                sha(raw / "collect" / (d + ".pt"))
                == read(raw / "collect" / (d + ".json"))["sha"]
            )
        for name in ["sources", "sources19", "sources20"]:
            for k, v in read(raw / "external" / (name + ".json")).items():
                assert v["npy"] == sha(raw / "external" / (k + ".npy"))
    for k, rows in [
        ("metrics", results),
        ("samples", trials),
        ("comparisons", pairs),
        ("behavior", events),
        ("equivalence", proof),
        ("training", learn),
        ("diagnostics", lags),
    ]:
        dump(out, k, rows)
    stats = dict(
        mixed_scenes=n_mix,
        schedule_rollouts=n_schedule,
        active_rollouts=n_active,
        records=samples,
        traces=groups,
        formal=sum(t["round"] >= 0 for t in trials),
        total=len(trials),
        updates=sum(t["updates"] for t in learn),
        weights=len(learn),
        diagnostics=len(lags) // 72,
    )
    (out / "summary.json").write_text(
        json.dumps(dict(stats=stats, results=summary), allow_nan=False, indent=1)
    )
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--v17", type=Path)
    parser.add_argument("--phases", nargs="+")
    parser.add_argument("--scalars", action="store_true")
    main(parser.parse_args())
