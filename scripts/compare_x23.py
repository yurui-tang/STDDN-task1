import pandas as pd
import sys
from pathlib import Path


def contrast(root):
    def fetch(table, arch):
        df = pd.read_csv(root / (table + ".csv"))
        return df[df.arch == arch]

    def arm(df, m, k):
        return df[(df["mode"] == m) & (df.k == k)]

    rows = []
    for a in ["tf", "sl"]:
        macro = fetch("macro", a)
        seeds = fetch("quality", a)
        time = fetch("timing", a).query("warm==0")
        for k in [2, 4, 8]:
            for ctrl, period in [("pool", k), ("hold", k)] + (
                [("hold", 2)] if k == 4 else []
            ):
                one = arm(macro, "phase", k).iloc[0]
                two = arm(macro, ctrl, period).iloc[0]
                compare = arm(seeds, "phase", k).merge(
                    arm(seeds, ctrl, period),
                    on=["scene", "seed"] if ctrl == "pool" else ["scene"],
                )
                assert len(compare) == 12
                t = arm(time, "phase", k).merge(
                    arm(time, ctrl, period), on=["scene", "rep"]
                )
                assert len(t) == 20
                rows.append(
                    dict(
                        arch=a,
                        k=k,
                        ref=ctrl,
                        ref_k=period,
                        save_pct=100 * (1 - one.ms / two.ms),
                        drift_reduction_pct=100 * (1 - one.mm / two.mm),
                        faster_20=int((t.ms_x < t.ms_y).sum()),
                        closer_12=int((compare.mm_x < compare.mm_y).sum()),
                    )
                )
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))
    df.to_csv(root / "comparisons.csv", index=False)


if __name__ == "__main__":
    contrast(Path(sys.argv[1]))
