"""Predefined V7 candidate families and deterministic calibration, no GPU dependency."""

from statistics import median


def pool(p):
    result = {"full": dict(family="reference", g=1, h=0)}
    for k in [p, 3 * p // 4, p // 2, p // 3, p // 4]:
        result[f"fixed{k}"] = dict(family="fixed", g=k, h=0)
        if k >= p // 2:
            for h in [4, 8]:
                result[f"dual{k}_{h}"] = dict(family="dual", g=k, h=h)
    for h in [4, 12]:
        for scale in [0.85, 1.45, 2.4, 4.0]:
            result[f"state{h}_{scale:g}"] = dict(
                family="state", g=p, h=h, scale=scale, step=4, motion=True, event=True
            )
    return result


def select(record):
    metrics = record["metrics"]
    methods = record["methods"]
    times = {
        k: median(
            r["seconds"]
            for r in record["samples"]
            if r["method"] == k and r["round"] >= 0
        )
        for k in methods
    }
    ref = metrics["full"]
    budget = times["fixed" + str(record["period"] // 2)] * 1.05
    chosen = {}
    for family in ["fixed", "dual", "state"]:
        cand = [k for k, v in methods.items() if v["family"] == family]

        def penalty(k):
            m = metrics[k]
            return (
                max(0.0, times[k] / budget - 1)
                + max(0.0, m["mae"] - ref["mae"] - 0.01) / 0.01
                + max(0.0, ref["coverage"] - m["coverage"] - 0.01) / 0.01
            )

        best = min(cand, key=lambda k: (penalty(k), metrics[k]["drift"], times[k], k))
        chosen[family] = dict(name=best, penalty=penalty(best), seconds=times[best])
    return dict(cap_seconds=budget, choices=chosen)


def frozen(record):
    c = select(record)["choices"]
    p = record["period"]
    keys = ["full", f"fixed{p}", f"fixed{p // 2}", f"dual{p}_4", f"dual{p}_8"] + [
        v["name"] for v in c.values()
    ]
    out = {k: record["methods"][k] for k in keys}
    rule = out[c["state"]["name"]]
    for name, event, motion in [
        ("no_motion", True, False),
        ("no_event", False, True),
        ("ages", False, False),
    ]:
        out[name] = dict(rule, family="ablation", event=event, motion=motion)
    return out
