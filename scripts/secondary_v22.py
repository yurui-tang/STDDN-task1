"""Post-confirmation robustness only. No change to the primary decision table."""

import sys, numpy as np
from pathlib import Path
from audit_v20 import read, sha, dump, check_paths, audit
from audit_v22 import compare


def run(root, out):
    sub = root / "supplement/final"
    test = read(root / "external/test.json")
    details = []
    summary = []
    contrast = []
    training = []
    for seed in [1902, 1903]:
        for k in ["release", "axis", "phaseiso"]:
            f = sub / "weights" / f"eth_{k}_{seed}.json"
            a = read(f)
            b = read(root / "weights" / f"eth_{k}_1901.json")
            if k == "axis":
                # Full driver acquired additional modes after the first screen. Refit seed 1901
                # under the later source and require an identical checkpoint, not similar scores.
                again = sub / "weights/eth_axis_1901.json"
                clone = read(again)
                assert b["weight"] == clone["weight"] == sha(again.with_suffix(".pt"))
                assert (
                    clone["history"] == b["history"] and clone["source"] == a["source"]
                )
                if a["source"] != b["source"]:
                    assert (
                        b["source"]
                        == "7567aeab4b1c56993c99b77a306d1e0b80c5986afda4da3cc72491f8932ba84c"
                    )
                    assert (
                        a["source"]
                        == "478ffeb2de3c670c523b9c3cb5295ead143ade4e6da222d7592c1917f590b4be"
                    )
            else:
                assert a["source"] == b["source"]
            for x in [
                "train",
                "bank",
                "initial",
                "steps",
                "pairs",
                "population",
                "kind",
                "params",
            ]:
                assert a[x] == b[x]
            assert a["weight"] == sha(f.with_suffix(".pt")) and seed == a["seed"]
            training.append(
                dict(
                    method=k,
                    seed=seed,
                    seconds=a["seconds"],
                    steps=a["steps"],
                    short=a["short"],
                    absent=a["absent"],
                )
            )
    for p in ["entry", "window"]:
        for seed in [1901, 1902, 1903]:
            for d in test:
                orig = root / f"test_{p}{seed}" / (d + "_0.json")
                first = read(orig)
                if seed == 1901:
                    r = first
                else:
                    f = sub / f"repl_{p}{seed}" / (d + "_0.json")
                    r = read(f)
                    check_paths(r)
                    for x in ["record", "checkpoint", "digest", "source"]:
                        assert r["meta"][x] == first["meta"][x]
                    for x in ["protocol", "seed", "rep", "d"]:
                        assert r["meta"]["settings"][x] == first["meta"]["settings"][x]
                    for k in ["axis", "release", "phaseiso"]:
                        assert r["meta"]["student"][k] == sha(
                            sub / "weights" / f"eth_{k}_{seed}.pt"
                        )
                    for k in ["pool", "base", "birth", "phase"]:
                        assert r["meta"]["student"][k] == first["meta"]["student"][k]
                    with (
                        np.load(f.with_suffix(".npz")) as a,
                        np.load(orig.with_suffix(".npz")) as b,
                    ):
                        data = {k: a[k] for k in a.files}
                        for k in b.files:
                            assert np.array_equal(data[k], b[k], equal_nan=True), (f, k)
                        audit(
                            root,
                            r["meta"]["settings"]["phase"],
                            d,
                            data,
                            r,
                            [],
                            [],
                            None,
                            compute_events=False,
                        )
                v = {
                    k: r["metrics"][k]["drift"] * 1000
                    for k in ["pool", "phaseiso", "axis", "release", "phase"]
                }
                details.append(dict(protocol=p, seed=seed, file=d, **v))
        for ss in [[1901], [1902], [1903], [1901, 1902, 1903]]:
            tag = ss[0] if len(ss) == 1 else "mean"
            a = {
                k: np.array(
                    [
                        np.mean(
                            [
                                r[k]
                                for r in details
                                if r["seed"] in ss
                                and r["protocol"] == p
                                and r["file"] == d
                            ]
                        )
                        for d in test
                    ]
                )
                for k in v
            }
            summary.append(
                dict(protocol=p, seed=tag, **{k: x.mean() for k, x in a.items()})
            )
            for k, ref in [
                ("phase", "release"),
                ("phase", "axis"),
                ("phase", "phaseiso"),
                ("axis", "pool"),
                ("phaseiso", "pool"),
                ("release", "axis"),
            ]:
                contrast.append(
                    dict(
                        protocol=p,
                        seed=tag,
                        candidate=k,
                        reference=ref,
                        **compare(a[k], a[ref]),
                    )
                )
    for name, rows in [
        ("secondary", details),
        ("replication", summary),
        ("replication_effects", contrast),
        ("additional_training", training),
    ]:
        dump(out, name, rows)
    for x in summary:
        print(x)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
