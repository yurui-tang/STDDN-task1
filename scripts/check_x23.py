"""CPU recheck for the X23 extension. No Torch deserialization or GPU needed."""
import argparse
import csv
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from statistics import median, mean

SCENES = ("ETH", "Hotel", "Zara1", "Zara2")
SEEDS = [2301, 2302, 2303]
ARMS = [("live", 1)] + [(m, k) for k in (2, 4, 8) for m in ["hold", "pool", "phase"]]
FIELDS = ["mm", "p95_mm", "p99_mm", "max_mm", "video_m"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def emit(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def verify(root, out, traces):
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    times = []
    quality = []
    train = []
    summary = []
    setup = []
    sources = set()
    hw = set()
    pilot = read(root / "pilot.json")
    assert len(pilot) == 8
    for arch in ["tf", "sl"]:
        for scene in SCENES:
            key = arch + "_" + scene
            (row,) = [r for r in pilot if (r["arch"], r["scene"]) == (arch, scene)]
            bank = read(root / f"{key}_bank.json")
            assert bank["teacher"] == row["weight"] and row["max_abs"] < 2e-4
            for mode in ("phase", "pool"):
                for seed in SEEDS:
                    f = root / f"{key}_{mode}_{seed}.json"
                    s = read(f)
                    assert (s["key"], s["mode"], s["seed"], s["updates"]) == (
                        key,
                        mode,
                        seed,
                        2400,
                    ) and s["export_max_abs"] < 2e-4
                    if traces:
                        assert (
                            sha256(f.with_suffix(".pt").read_bytes()).hexdigest()
                            == s["weight"]
                        )
                    train.append(
                        dict(
                            arch=arch,
                            scene=scene,
                            mode=mode,
                            seed=seed,
                            fit_s=s["seconds"],
                            bank_s=bank["seconds"],
                            export_max=s["export_max_abs"],
                            pairs=bank["sizes"][3][0],
                            transition_pairs=bank["sizes"][4][0],
                        )
                    )
            if traces:
                a = np.load(root / f"traces_{key}.npz")
                valid = a["valid"]
                ref = a["ref"]
                gt = a["truth"]
                assert (
                    not valid[0].any()
                    and np.array_equal(ref[~valid], gt[~valid])
                    and np.isfinite(ref).all()
                )
            q = None
            series = {arm: [] for arm in ARMS}
            for r in range(5):
                data = read(root / f"bench_{key}_{r}.json")
                me = data["meta"]
                hw.add((me["hardware"], me["torch"], me["cuda"], me["dtype"]))
                sources.add(tuple(sorted(me["code"].items())))
                assert (
                    (me["arch"], me["scene"], me["rep"]) == (arch, scene, r)
                    and me["weight"] == bank["teacher"]
                    and me["info"]["clip"] == bank["info"]["clip"]
                )
                setup.append(dict(arch=arch, scene=scene, rep=r, **me["setup"]))
                if r == 0:
                    assert (
                        len(data["audit"]) == 4 and max(data["audit"].values()) <= 1e-5
                    )
                    q = {(s["mode"], s["k"], s["seed"]): s for s in data["quality"]}
                    assert len(q) == 22
                    for (m, k, seed), s in q.items():
                        if traces:
                            z = a[f"{m}_{k}_{seed}"]
                            assert np.isfinite(z).all() and np.array_equal(
                                z[~valid], gt[~valid]
                            )
                            assert valid.sum() == s["n"]
                            d = (
                                np.linalg.norm(z[valid, :2] - ref[valid, :2], axis=1)
                                * 1000
                            )
                            video = np.linalg.norm(
                                z[valid, :2] - gt[valid, :2], axis=1
                            ).mean()
                            np.testing.assert_allclose(
                                [d.mean(), *np.percentile(d, [95, 99, 100]), video],
                                [s[f] for f in FIELDS],
                                rtol=3e-5,
                                atol=0.002,
                            )
                        quality.append(dict(arch=arch, scene=scene, **s))
                assert len(data["times"]) == 20
                for warm in [True, False]:
                    records = [s for s in data["times"] if s["warm"] == warm]
                    assert sorted((s["mode"], s["k"]) for s in records) == sorted(ARMS)
                    for i, s in enumerate(records):
                        m = s["mode"]
                        k = s["k"]
                        assert s["ms"] > 0 and s["seed"] == 2301
                        times.append(
                            dict(
                                arch=arch,
                                scene=scene,
                                rep=r,
                                ordinal=i,
                                mode=m,
                                k=k,
                                warm=int(warm),
                                ms=s["ms"],
                                calls=s["calls"],
                            )
                        )
                        if warm:
                            continue
                        if m == "live":
                            assert (
                                s["calls"] == me["info"]["count"] - 1 and s["mm"] == 0
                            )
                        else:
                            assert s["calls"] >= me["events"]
                        np.testing.assert_allclose(
                            [s[f] for f in FIELDS],
                            [q[m, k, 2301][f] for f in FIELDS],
                            atol=0.001,
                            rtol=1e-5,
                        )
                        series[m, k].append(s)
            if traces:
                a.close()
            live = series["live", 1]
            baseline = median(s["ms"] for s in live)
            for (m, k), ss in series.items():
                seeds = SEEDS if m in ("phase", "pool") else [2301]
                variants = [q[m, k, s] for s in seeds]
                calls = ss[0]["calls"]
                assert all(s["calls"] == calls for s in ss)
                if m != "live":
                    assert calls == series["hold", k][0]["calls"]
                ms = median(s["ms"] for s in ss)
                rows.append(
                    dict(
                        arch=arch,
                        scene=scene,
                        mode=m,
                        k=k,
                        ms=ms,
                        speed=baseline / ms,
                        wins=sum(s["ms"] < l["ms"] for s, l in zip(ss, live)),
                        n=ss[0]["n"],
                        frames=live[0]["calls"],
                        events=me["events"],
                        calls=calls,
                        **{f: mean(s[f] for s in variants) for f in FIELDS},
                        worst_mm=max(s["max_mm"] for s in variants),
                    )
                )
        group = [s for s in rows if s["arch"] == arch]

        def get(m, k):
            return [r for r in group if r["mode"] == m and r["k"] == k]

        baseline = mean(s["ms"] for s in get("live", 1))
        for m, k in ARMS:
            rs = get(m, k)
            ms = mean(s["ms"] for s in rs)
            wins = sum(s["wins"] for s in rs)
            vals = dict(
                arch=arch,
                mode=m,
                k=k,
                ms=ms,
                speed=baseline / ms,
                wins=wins,
                **{f: mean(s[f] for s in rs) for f in FIELDS},
                worst_mm=max(s["worst_mm"] for s in rs),
                calls=sum(s["calls"] for s in rs),
                frames=sum(s["frames"] for s in rs),
            )
            summary.append(vals)
            print(
                arch,
                m,
                k,
                *(
                    round(vals[n], 4)
                    for n in ("ms", "speed", "mm", "p95_mm", "video_m")
                ),
                wins,
            )
    assert (
        len(times) == 800
        and len(quality) == 176
        and len(train) == 48
        and len(hw) == len(sources) == 1
    )
    for key, records in [
        ("timing", times),
        ("quality", quality),
        ("fit", train),
        ("by_scene", rows),
        ("macro", summary),
        ("graph_setup_seconds", setup),
    ]:
        emit(out / (key + ".csv"), records)
    print(
        "checked",
        len(times),
        "timing samples including warm-ups,",
        len(quality),
        "quality runs,",
        len(train),
        "fits",
        hw,
        "traces:",
        traces,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--traces", action="store_true")
    a = p.parse_args()
    verify(a.root, a.out, a.traces)
