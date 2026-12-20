"""Lock the minimax choice from the two four-clip development screens."""

from pathlib import Path
import sys, json, statistics as st

DEV = "lategate latebi08 lateuni03 latecorner".split()
MODES = ["entry", "window"]
BASE = ["live", "base", "pool", "birth"]


def select(root):
    raw = {}
    for p in MODES:
        for q in ("screen", "extra"):
            for d in DEV:
                f = root / f"{q}_{p}1901" / (d + "_0.json")
                v = json.loads(f.read_text())
                assert v["meta"]["record"] == d
                for k, m in v["metrics"].items():
                    key = (p, d, k)
                    assert raw.setdefault(key, m["drift"] * 1e3) == m["drift"] * 1e3
    data = {}
    for k in sorted({k for p, d, k in raw}):
        a = {p: st.mean(raw[p, d, k] for d in DEV) for p in MODES}
        a["worst"] = max(a[p] / st.mean(raw[p, d, "pool"] for d in DEV) for p in MODES)
        data[k] = a
    assert len(data) == 20
    winner = min(sorted(set(data) - set(BASE)), key=lambda k: data[k]["worst"])
    # Hold fixed paired mechanisms for the only confirmatory seed with ablations.
    controls = [
        "axis",
        "bridge",
        "axisbridge",
        "grambridge",
        "phase",
        "phaseiso",
        "release",
    ]
    return dict(
        winner=winner, controls=[k for k in controls if k != winner], development=data
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    choice = select(root)
    for k, m in sorted(choice["development"].items(), key=lambda kv: kv[1]["worst"]):
        print(k, *[round(x, 6) for x in m.values()])
    with (root / "selection.json").open("x") as f:
        json.dump(choice, f, indent=2)
    print("LOCKED", choice["winner"], flush=True)
