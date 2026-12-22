"""Plot X23 summary tables (English)."""
import sys
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np

root, output = map(Path, sys.argv[1:])
output.mkdir(exist_ok=True, parents=True)
df = pd.read_csv(root / "macro.csv")
by = pd.read_csv(root / "by_scene.csv")
mpl.rcParams.update(
    {
        "font.size": 9,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "axes.edgecolor": "#3d4550",
        "text.color": "#192a36",
        "axes.labelcolor": "#192a36",
        "xtick.color": "#394650",
        "ytick.color": "#394650",
    }
)
styles = {
    "hold": ("#757f90", "o", "Frozen features"),
    "pool": ("#cf702f", "s", "Uniform delta"),
    "phase": ("#006e84", "D", "Action-aware delta"),
}
fig, axs = plt.subplots(
    2, 2, figsize=(9, 6.9), gridspec_kw={"height_ratios": [0.86, 1.2]}
)
for i, (arch, label) in enumerate([("tf", "Transformer"), ("sl", "Social-LSTM")]):
    a, b = axs[:, i]
    h = by[(by.arch == arch) & (by["mode"] == "phase")]
    cats = h.scene.unique()
    x = np.arange(len(cats))
    for j, (k, c) in enumerate(zip([2, 4, 8], ["#a8d6dc", "#006e84", "#293856"])):
        r = h[h.k == k].set_index("scene").loc[cats]
        a.bar(x + 0.23 * (j - 1), r.speed, 0.21, color=c, label=f"K = {k}")
    a.set_xticks(x, cats)
    a.axhline(1, color="#576271", ls="--", lw=0.8)
    a.set_ylim(0, h.speed.max() * 1.22)
    a.set_ylabel("Speedup vs. exact (×)")
    a.set_title(label, loc="left", fontweight="bold")
    a.legend(
        ncol=3,
        frameon=False,
        loc="upper left",
        fontsize=8,
        handlelength=1,
        columnspacing=1,
    )
    for mode, (c, m, name) in styles.items():
        r = df[(df.arch == arch) & (df["mode"] == mode)].sort_values("k")
        b.plot(r.speed, r.mm, marker=m, ms=5, color=c, lw=1.35, label=name)
    b.set_xlabel("Speedup vs. exact (×)")
    b.set_ylabel("Mean trajectory drift (mm)")
    b.margins(0.10, 0.18)
    b.set_ylim(0, b.get_ylim()[1])
    for axis, cap in [(a, "ab"[i]), (b, "cd"[i])]:
        axis.text(
            -0.16, 1.04, cap, transform=axis.transAxes, weight="bold", fontsize=13
        )
        axis.yaxis.grid(alpha=0.18)
        axis.set_axisbelow(True)
fig.subplots_adjust(
    top=0.91, bottom=0.17, left=0.105, right=0.975, hspace=0.4, wspace=0.32
)
fig.legend(
    handles=[
        Line2D([], [], marker=m, color=c, label=name, ms=5)
        for c, m, name in styles.values()
    ],
    loc="lower center",
    bbox_to_anchor=(0.52, 0.065),
    frameon=False,
    ncol=3,
)
fig.text(
    0.52,
    0.036,
    "Four clips, three fit seeds for student quality; five processes for steady-state time. Each line spans K = 2, 4, 8.",
    fontsize=8,
    ha="center",
    color="#495562",
)
for ext in ["png", "pdf"]:
    fig.savefig(output / f"x23_tradeoff.{ext}", dpi=220)
