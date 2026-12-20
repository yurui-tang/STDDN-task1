"""CPU re-evaluation on disjoint later intervals; see docs/V21_PROTOCOL.md."""

from pathlib import Path
from statistics import mean
import json, sys
import numpy as np
from audit_v20 import read, sha, dump, check_paths, audit, dist, A, B


def run(root, out):
    late = root / "late"
    out.mkdir(exist_ok=True, parents=True)
    bank = read(late / "transitions.json")
    train = read(root / "collect/eth.json")
    source = read(late / "external/late.json")
    earlier = {
        **read(root / "external/sources.json"),
        **read(root / "external/sources19.json"),
    }
    assert (
        bank["files"] == train["files"]
        and bank["teacher"] == train["teacher"]
        and bank["sha"] == sha(late / "transitions.pt")
    )
    assert set(source) == {"late" + k for k in A + B}
    for k, v in source.items():
        assert v["sha"] == earlier[k[4:]]["sha"] and v["npy"] == sha(
            late / "external" / (k + ".npy")
        )
        assert v["last"] - v["first"] < v["hz"] * 40
    steps = 0
    training = []
    finger = {}
    baseline = {}
    stats = {}
    details = []
    events = []
    ages = []
    gains = []
    n = 0
    for seed in (1901, 1902, 1903):
        weights = {
            "base": read(root / "weights/eth_feature_1801.json")["initial"],
            "lift": sha(root / "weights" / f"eth_lift_{seed}.pt"),
        }
        for k in ["birth", "pool"]:
            note = read(late / "weights" / f"eth_{k}_{seed}.json")
            aux = late / k / "weights"
            w = aux / f"eth_wide_{seed}.json"
            lift = aux / f"eth_lift_{seed}.json"
            model = read(w)
            exp = read(lift)
            assert (
                note["kind"] == k
                and note["seed"] == seed
                and note["bank"] == bank["sha"]
                and note["source"] == bank["source"]
            )
            assert (
                model["steps"] == 6000
                and model["pairs"] == 262144
                and model["initial"] == weights["base"]
            )
            assert model["weight"] == sha(w.with_suffix(".pt")) == exp["initial"]
            assert (
                exp["weight"]
                == sha(lift.with_suffix(".pt"))
                == sha(late / "weights" / f"eth_{k}_{seed}.pt")
                == note["weight"]
            )
            assert note["sampled"] == 65536 and (k != "birth" or note["short"] == 32768)
            assert note["population"] == sum(
                q["short" if k == "birth" else "total"] for q in bank["stats"]
            )
            assert model["train"] == sha(root / "collect/eth.json")
            weights[k] = exp["weight"]
            steps += model["steps"]
            training.append(
                dict(
                    seed=seed,
                    method=k,
                    population=note["population"],
                    sampled_before_aug=note["sampled"] // 2,
                    short=note["short"],
                    missing=note["absent"],
                    steps=model["steps"],
                    seconds=model["seconds"],
                )
            )
        for protocol in ["entry", "window"] if seed == 1901 else ["entry"]:
            phase = protocol + str(seed)
            files = {}
            names = ["live", "base", "lift", "pool", "birth"]
            for d in source:
                path = late / phase / f"{d}_0.json"
                rec = read(path)
                meta = rec["meta"]
                ss = meta["settings"]
                m = rec["metrics"]
                check_paths(rec)
                assert (
                    meta["student"] == weights
                    and meta["checkpoint"] == train["teacher"]
                    and meta["digest"] == finger.setdefault(d, meta["digest"])
                )
                assert meta["source"]["boundary_v21.py"] == bank["source"]
                assert (
                    ss["rep"] == 0
                    and ss["protocol"] == protocol
                    and ss["seed"] == seed
                    and ss["phase"] == phase
                    and ss["d"] == "eth"
                    and meta["record"] == d
                )
                assert (
                    set(m) == set(names)
                    and len(rec["samples"]) == 5
                    and all(r[0] == -1 for r in rec["samples"])
                )
                assert (
                    len(set(tuple(rec["paths"][k]["history"]) for k in names[1:])) == 1
                )
                with np.load(path.with_suffix(".npz")) as buf:
                    z = {k: buf[k] for k in buf.files}
                audit(late, phase, d, z, rec, events, [], None)
                if seed == 1901 and protocol == "entry":
                    baseline[d] = path.with_suffix(".npz")
                if seed != 1901:
                    with np.load(baseline[d]) as orig:
                        for k in ["live", "base", "label", "valid", "injection"]:
                            assert np.array_equal(orig[k], z[k], equal_nan=True)
                if protocol == "entry":
                    i, j = np.nonzero(z["injection"])
                    for age in [3, 7, 15, 23, 31, 47]:
                        ok = i + age < len(z["live"])
                        t = i[ok] + age
                        u = j[ok]
                        use = ~np.logical_or.reduce(
                            [z["injection"][t - l, u] for l in range(age)]
                        )
                        for k in names:
                            use &= np.isfinite(z[k][t, u]).all(-1)
                        if not use.any():
                            continue
                        for k in names[1:]:
                            delta = (
                                dist(z[k][t[use], u[use]], z["live"][t[use], u[use]])
                                * 1000
                            )
                            ages.append(
                                dict(
                                    phase=phase,
                                    scene=d,
                                    age=age,
                                    method=k,
                                    points=len(delta),
                                    scored=int(z["valid"][t[use], u[use]].sum()),
                                    mm=delta.mean(),
                                    peak=delta.max(),
                                )
                            )
                files[d] = {k: 1000 * m[k]["drift"] for k in names}
                n += 1
                for k in names:
                    r = m[k]
                    details.append(
                        dict(
                            phase=phase,
                            scene=d,
                            method=k,
                            mm=files[d][k],
                            common_mm=1000 * r["common_drift"],
                            peak=r["peak_mm"],
                            p99=r["p99_mm"],
                            mae=r["mae"],
                            fde=r["fde"],
                            mask_diff=r["mask_diff"],
                            calls=len(rec["paths"][k]["history"]),
                            labels=r["n"],
                        )
                    )
            avg = {}
            for k in names:
                sub = [x for x in details if x["phase"] == phase and x["method"] == k]
                ev = [
                    x
                    for x in events
                    if x["phase"] == phase
                    and x["method"] == k
                    and x["rule"] == "all"
                    and x["radius"] == 0.5
                ]
                assert len(sub) == len(ev) == 10
                avg[k] = dict(
                    mm=mean(x["mm"] for x in sub),
                    mae=mean(x["mae"] for x in sub),
                    peak=max(x["peak"] for x in sub),
                    calls=sum(x["calls"] for x in sub),
                    masks=sum(x["mask_diff"] for x in sub),
                    xor=sum(x["xor"] for x in ev),
                    pairs=sum(x["pairs"] for x in ev),
                )
            for k in names[1:-1]:

                def gain(rows):
                    return 100 * (
                        1 - sum(x["birth"] for x in rows) / sum(x[k] for x in rows)
                    )

                loo = [
                    gain([v for name, v in files.items() if name != d]) for d in files
                ]
                wins = sum(v["birth"] < v[k] for v in files.values())
                delta = gain(files.values())
                gains.append(
                    dict(
                        phase=phase,
                        reference=k,
                        method="birth",
                        wins=wins,
                        gain_pct=delta,
                        leave_min=min(loo),
                        leave_max=max(loo),
                        passed=bool(wins >= 6 and delta > 0),
                    )
                )
            stats[phase] = avg
            print(
                phase,
                {k: round(v["mm"], 5) for k, v in avg.items()},
                [
                    (x["reference"], x["wins"], round(x["gain_pct"], 2))
                    for x in gains[-3:]
                ],
                flush=True,
            )
    assert n == 40 and steps == 36000 and len(details) == 200
    for name, items in [
        ("boundary_metrics", details),
        ("boundary_behavior", events),
        ("boundary_onset", ages),
        ("boundary_compare", gains),
        ("boundary_training", training),
    ]:
        dump(out, name, items)
    (out / "boundary.json").write_text(
        json.dumps(
            dict(records=n, updates=steps, stats=bank["stats"], results=stats),
            indent=2,
            allow_nan=False,
        ),
        encoding="utf8",
    )
    print("PASS", n, "records,", len(details), "rollouts;", steps, "student updates")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
