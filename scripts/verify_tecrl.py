"""Audit the fixed-cohort TEC-RL study using only Git and the Python standard library."""

import hashlib
import json
from pathlib import Path
import statistics
import subprocess

root = Path(__file__).resolve().parents[1]
folder = root / "docs/measured_results/transfer_dec15"


def audit(extra):
    src = "src/transfer/tecrl_pilot.py"
    source = (
        (root / src).read_bytes()
        if extra
        else subprocess.check_output(["git", "show", "664b5c8:" + src], cwd=root)
    )
    if not extra:
        # The initial Windows upload ended with a single CRLF. Git normalized it.
        source = source[:-1] + b"\r\n"
    digest = hashlib.sha256(source).hexdigest()
    all_rows = []
    scenes = {}
    for seed in [42, 43, 44]:
        name = ("tec_extra_" if extra else "tec_") + str(seed) + ".json"
        record = json.loads((folder / name).read_bytes())
        assert record["source"] == digest and record["seed"] == seed
        assert (
            record["weights"]
            == "d0eab77b3a5963600cf999caa89f4296b37b17e607c434c446466923502be21c"
        )
        assert record["upstream"] == "454cc90fedf2130e84fe8f1caf204c618067a70b"
        assert (
            record["threads"] == 1
            and record["device"] == "cpu"
            and record["steps"] == 100
            and record["collisions"]
        )
        assert record.get("extra", False) == extra
        keys = set()
        for row in record["runs"]:
            key = row["file"], row["frame"]
            assert key not in keys and row["frame"] in {250, 400}
            keys.add(key)
            assert (
                row["current_exact"]
                and row["paired"]
                and row["common"] > 0
                and row["dt"] == 0.08
            )
            sample = row["samples"]
            assert sample["live_1"]["shift"] == 0 and sample["live_1"]["refresh"] == 100
            for m in ["block", "split"]:
                for k, calls in [(4, 25), (12, 9)]:
                    v = sample[f"{m}_{k}"]
                    assert (
                        v["refresh"] == calls and v["seconds"] > 0 and v["shift"] >= 0
                    )
            assert scenes.setdefault(key, row["input_sha"]) == row["input_sha"]
            all_rows.append(row)
        assert keys == set(scenes) and len(keys) == (12 if extra else 4)
    print(
        "extra" if extra else "pilot",
        len(all_rows),
        "paired runs, n range",
        min(r["n"] for r in all_rows),
        max(r["n"] for r in all_rows),
    )
    for ds in ("all", "GC", "UCY"):
        data = [r["samples"] for r in all_rows if ds == "all" or r["dataset"] == ds]

        def mean(m, k):
            return statistics.mean(s[m][k] for s in data)

        for m in ("live_1", "block_4", "split_4", "block_12", "split_12"):
            print(
                ds,
                m,
                *(
                    round(mean(m, k), 5)
                    for k in ["seconds", "shift", "common_shift", "mae"]
                ),
                round(mean("live_1", "seconds") / mean(m, "seconds"), 3),
            )
        for p in ("4", "12"):
            a = "split_" + p
            b = "block_" + p
            print(
                "better",
                p,
                len(data),
                sum(s[a]["seconds"] < s["live_1"]["seconds"] for s in data),
                sum(s[a]["shift"] < s[b]["shift"] for s in data),
                sum(s[a]["common_shift"] < s[b]["common_shift"] for s in data),
                round(100 * (1 - mean(a, "shift") / mean(b, "shift")), 2),
            )
    return {k[0] for k in scenes}


def audit_removal():
    script = root / "src/transfer/tecrl_remove.py"
    digest = hashlib.sha256(script.read_bytes()).hexdigest()
    rows = []
    for seed in (42, 43, 44):
        record = json.loads((folder / f"removed_{seed}.json").read_bytes())
        protocol = json.loads((folder / f"tec_extra_{seed}.json").read_bytes())
        assert (
            record["seed"] == seed
            and record["rng_checked"]
            and record["source"] == digest
        )
        assert (
            record["weights"] == protocol["weights"]
            and record["pilot"] == protocol["source"]
        )
        expected = {
            (row["file"], row["frame"], p): row["samples"][f"split_{p}"]
            for row in protocol["runs"]
            for p in [4, 12]
        }
        for row in record["rows"]:
            source = expected.pop((row["file"], row["frame"], row["period"]))
            assert row["common"] > 0
            for metric in ("shift", "mae"):
                assert row["kept"][metric] == source[metric]
            rows.append(row)
        assert not expected
    for p in [4, 12]:
        subset = [row for row in rows if row["period"] == p]
        assert len(subset) == 36
        for metric in ["shift", "common_shift", "mae"]:
            print(
                "remove",
                p,
                metric,
                *(
                    round(statistics.mean(r[m][metric] for r in subset), 5)
                    for m in ["kept", "removed"]
                ),
                sum(r["kept"][metric] < r["removed"][metric] for r in subset),
            )


if __name__ == "__main__":
    first = audit(False)
    second = audit(True)
    assert first.isdisjoint(second)
    audit_removal()
    print("PASS")
