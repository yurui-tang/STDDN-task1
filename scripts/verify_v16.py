"""Recompute paired transfer metrics, optionally checking every stored trajectory."""

import argparse, csv, json, math, statistics as st
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "docs/measured_results/v16"


def compare(r, store, prefix, method):
    import numpy as np

    x = store[prefix + method]
    y = store[prefix + "dense"]
    truth = store[prefix + "truth"]
    ok = np.isfinite(truth).all(-1)
    assert (
        np.isfinite(x).all()
        and x.shape == truth.shape == y.shape
        and x.size == 2 * r["points"]
    )
    shifts = np.linalg.norm(x - y, axis=-1)
    err = np.linalg.norm(x - truth, axis=-1)[ok]
    for key, actual in [
        ("mae_m", err.mean()),
        ("mean_m", shifts.mean()),
        ("max_m", shifts.max()),
    ]:
        assert math.isclose(actual, r[key], rel_tol=2e-5, abs_tol=1e-10), (
            prefix,
            method,
            key,
            actual,
            r[key],
        )
    assert (
        int((store[prefix + method + "_mask"] != store[prefix + "dense_mask"]).sum())
        == r["mask_diff"]
    )


def collect(src, check, first=False):
    results = []
    flat = []
    for task in ["sp", "tec"] if first else ["sp", "tec", "h8"]:
        for ds in ["gc", "ucy"]:
            variants = {
                "sp": ["dense", "gather", "shared"],
                "tec": ["dense", "active"],
                "h8": ["dense", "gather", "history8"],
            }[task]
            start = 911 if task == "h8" else 901
            procs = []
            inputs = set()
            weights = set()
            for seed in range(start, start + 5):
                stem = f"tec_{seed}" if task == "tec" else f"{task}_{ds}_{seed}"
                d = json.loads((src / (stem + ".json")).read_bytes())
                assert d["seed"] == seed and d["paired"]
                weights.add(d["weights"])
                assert len(d["weights"]) == 64
                if check:
                    import numpy as np

                    store = np.load(src / (stem + ".npz"), allow_pickle=False)
                if task == "tec":
                    assert (
                        d["steps"] == 100
                        and d["threads"] == 1
                        and d["device"] == "cpu"
                        and len(d["runs"]) == 4
                    )
                    rows = [r for r in d["runs"] if r["dataset"].lower() == ds]
                    assert sorted(r["frame"] for r in rows) == [250, 400]
                else:
                    assert (
                        d["dataset"] == ds
                        and d["steps"] == (10 if ds == "gc" else 50)
                        and not d["pilot"]
                        and d["start"] == 25
                        and d["stop"] == d["shape"][0]
                        and d["dtype"] == "torch.float32"
                    )
                    assert len(d["checks"]) == (12 if ds == "gc" else 6) and all(
                        c["finite"] > 0 for c in d["checks"]
                    )
                    if task == "h8":
                        assert d["period"] == 8 and d["lstm_calls"] == math.ceil(
                            (d["stop"] - d["start"]) / 8
                        )
                    rows = [
                        dict(
                            frame=25,
                            order=d["order"],
                            input_hash=d["files"][d["source"]],
                            samples=d["runs"],
                        )
                    ]
                for row in rows:
                    inputs.add(row["input_hash"])
                    assert (
                        sorted(row["order"]) == sorted(variants)
                        and list(row["samples"]) == row["order"]
                    )
                    pref = (
                        ds.upper() + "_" + str(row["frame"]) + "_"
                        if task == "tec"
                        else ""
                    )
                    if check and task == "tec":
                        a = store[pref + "audit"]
                        assert (
                            len(a) == 100
                            and a[:, 0].sum() == row["valid_edges"]
                            and max(a[:, 2]) == row["max_feature_error"]
                        )
                    if check and task != "tec":
                        assert len(store["index"]) == row["samples"]["dense"]["points"]
                        assert np.array_equal(
                            store["dense"], store["gather"]
                        ) and np.array_equal(store["dense_mask"], store["gather_mask"])
                    for key, v in row["samples"].items():
                        if check:
                            compare(v, store, pref, key)
                        assert (
                            v["seconds"] > 0
                            and v["mean_m"] >= 0
                            and v["max_m"] >= v["mean_m"]
                        )
                        flat.append(
                            dict(
                                study=task,
                                dataset=ds,
                                seed=seed,
                                frame=row["frame"],
                                method=key,
                                ordinal=row["order"].index(key) + 1,
                                **v,
                            )
                        )
                if check:
                    store.close()
                procs.append(
                    {
                        key: {
                            k: st.mean(row["samples"][key][k] for row in rows)
                            for k in ["seconds", "mae_m", "mean_m", "mask_diff"]
                        }
                        for key in variants
                    }
                )
            assert len(weights) == len(inputs) == 1
            for key in variants:
                times = [p[key]["seconds"] for p in procs]
                ref = [p["dense"]["seconds"] for p in procs]
                drifts = [p[key]["mean_m"] for p in procs]
                mae = [p[key]["mae_m"] for p in procs]
                entries = [
                    r
                    for r in flat
                    if (r["study"], r["dataset"], r["method"]) == (task, ds, key)
                ]
                results.append(
                    dict(
                        study=task,
                        dataset=ds,
                        method=key,
                        processes=5,
                        windows=len(entries),
                        median_s=st.median(times),
                        baseline_s=st.median(ref),
                        saved_pct=100 * (1 - st.median(times) / st.median(ref)),
                        wins=sum(x < y for x, y in zip(times, ref)),
                        median_drift_m=st.median(drifts),
                        largest_mean_drift_m=max(x["mean_m"] for x in entries),
                        worst_point_m=max(x["max_m"] for x in entries),
                        mask_diff=sum(x["mask_diff"] for x in entries),
                        median_mae_m=st.median(mae),
                        largest_mae_m=max(x["mae_m"] for x in entries),
                    )
                )
    assert len(flat) == (70 if first else 100)
    return results, flat


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--src", type=Path, default=BASE / "raw")
    a.add_argument("--traces", action="store_true")
    a.add_argument("--first", action="store_true")
    a.add_argument("--write", action="store_true")
    p = a.parse_args()
    results, flat = collect(p.src, p.traces, p.first)
    if p.write:
        assert not p.first and p.traces
        (BASE / "raw").mkdir(exist_ok=True, parents=True)
        for f in p.src.glob("*.json"):
            if f.stem.startswith(("tec_", "sp_", "h8_")):
                (BASE / "raw" / f.name).write_bytes(f.read_bytes())
        for filename, data in [("samples", flat), ("summary", results)]:
            cols = list(dict.fromkeys(k for row in data for k in row))
            with (BASE / (filename + ".csv")).open(
                "w", newline="", encoding="utf8"
            ) as file:
                writer = csv.DictWriter(file, fieldnames=cols)
                writer.writeheader()
                writer.writerows(data)
        (BASE / "summary.json").write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
    if not p.first:
        assert json.loads((BASE / "summary.json").read_text()) == results
        for tag, expected in [("summary", results), ("samples", flat)]:
            with (BASE / (tag + ".csv")).open(encoding="utf8") as fh:
                rows = list(csv.DictReader(fh))
            assert len(rows) == len(expected)
            assert all(
                all(row[k] == str(v) for k, v in exp.items())
                for row, exp in zip(rows, expected)
            )
    print("Verified", len(flat), "rollouts. Full coordinate audit:", p.traces)
    for r in results:
        print(
            "{study} {dataset} {method} {median_s:.4f}s {saved_pct:+.2f}% {wins}/5 median drift {median_drift_m:.6g}m, max {worst_point_m:.6g}m, masks {mask_diff}, MAE {median_mae_m:.5g}m".format(
                **r
            )
        )


if __name__ == "__main__":
    main()
