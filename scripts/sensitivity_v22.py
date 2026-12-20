from pathlib import Path
import sys, statistics as st
from audit_v20 import read, dump
from audit_v22 import compare
import numpy as np


def inspect(root, out):
    out.mkdir(exist_ok=True, parents=True)
    test = read(root / "external/test.json")
    records = {}
    byfile = []
    effects = []
    sensitivity = []
    for p in ("entry", "window"):
        for d in test:
            for s in [1901, 1902, 1903]:
                a = read(root / f"test_{p}{s}" / (d + "_0.json"))["metrics"]
                records[s, d] = a

            def mean(k, col="drift"):
                return 1000 * st.mean(records[s, d][k][col] for s in [1901, 1902, 1903])

            v = {k: mean(k) for k in ["base", "pool", "birth", "phase"]}
            for k in ["pool", "birth", "phase"]:
                v["common_" + k] = mean(k, "common_drift")
            byfile.append(dict(protocol=p, file=d, group=test[d]["group"], **v))
            b = {k: x["drift"] * 1e3 for k, x in records[1901, d].items()}
            delta = b["pool"] - b["axis"]
            strat = b["phaseiso"] - b["phase"]
            effects.append(
                dict(
                    protocol=p,
                    file=d,
                    metric_on_uniform=delta,
                    metric_on_release=strat,
                    sampling_alone=b["pool"] - b["phaseiso"],
                    sampling_with_metric=b["axis"] - b["phase"],
                    interaction=strat - delta,
                    phase_advantage=b["release"] - b["phase"],
                )
            )
        for group in ["ABC", "AB", "C"]:
            sub = [x for x in byfile if x["group"] in group and x["protocol"] == p]
            for pref in ["", "common_"]:
                for ref in ["pool", "birth"]:
                    x, y = [
                        np.array([r[pref + k] for r in sub]) for k in ["phase", ref]
                    ]
                    sensitivity.append(
                        dict(
                            protocol=p,
                            group=group,
                            support="common" if pref else "filled",
                            reference=ref,
                            ours=x.mean(),
                            control=y.mean(),
                            **compare(x, y),
                        )
                    )
    dump(out, "sensitivity", sensitivity)
    dump(out, "by_file", byfile)
    dump(out, "interaction", effects)
    for p in ["entry", "window"]:
        sub = [x for x in effects if x["protocol"] == p]
        print(
            p,
            [
                (k, round(st.mean(x[k] for x in sub), 4), sum(x[k] > 0 for x in sub))
                for k in list(effects[0])[2:]
            ],
        )


if __name__ == "__main__":
    inspect(*map(Path, sys.argv[1:]))
