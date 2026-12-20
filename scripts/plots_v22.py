"""English figures generated from audit CSVs. SVG text, PDF outlines via embedded fonts and 600 dpi PNG."""

import sys, csv
from pathlib import Path
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

src, fig = map(Path, sys.argv[1:3])
fig.mkdir(exist_ok=True, parents=True)
mode = ["entry", "window"]
names = ["Entry only", "Observation window"]
colors = ["#016E79", "#C25231"]
gray = "#566578"
ink = "#172E41"
violet = "#74519B"
pale = "#DCE4E8"
mpl.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 9,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": ink,
        "axes.edgecolor": gray,
        "axes.linewidth": 0.7,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
    }
)


def save(f, name):
    for ext in ("svg", "pdf", "png"):
        f.savefig(
            fig / (name + "." + ext),
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.05,
            facecolor="white",
        )
    plt.close(f)


def read(n):
    with (src / (n + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def panel(a, k, t):
    a.set_title(t, loc="left", pad=9)
    a.text(-0.13, 1.04, k, weight="bold", fontsize=12, transform=a.transAxes)


def legend(f, t, c):
    f.legend(
        [
            Line2D([0], [0], marker=m, ls="", ms=5, color=y)
            for m, y in zip(["o", "s", "^", "D"], c)
        ],
        t,
        frameon=False,
        ncol=len(t),
        loc="upper center",
        bbox_to_anchor=(0.53, 1.055),
        handletextpad=0.25,
    )


f, (a, b) = plt.subplots(
    1, 2, figsize=(7.05, 2.38), gridspec_kw={"width_ratios": [1.32, 1]}
)
f.subplots_adjust(wspace=0.45)
panel(a, "a", "Observation release and anchor support")
for y, vals in [(2, range(-6, 2)), (1, range(-2, 6))]:
    for x in vals:
        a.add_patch(
            plt.Rectangle(
                (x - 0.43, y - 0.29),
                0.86,
                0.58,
                fc=(pale if x < -2 else colors[1] if x <= 2 else colors[0]),
                ec="none",
            )
        )
for x, c, txt in [
    (1, ink, "Anchor"),
    (2, colors[1], "Last reset"),
    (5, colors[0], "Now"),
]:
    a.axvline(x, 0.21, 0.79, color=c, lw=0.8, ls=":")
    a.text(
        x if x != 1 else x - 0.15,
        2.8 if x != 2 else 0.28,
        txt,
        ha="center",
        va="center",
        fontsize=8,
        color=c,
    )
a.set(
    ylim=(-0.2, 3.1),
    xlim=(-6.7, 6.4),
    yticks=[1, 2],
    yticklabels=["$x_t$", "$x_r$"],
    xticks=[],
)
for s in a.spines.values():
    s.set_visible(False)
a.tick_params(length=0)
for x, c, l in [
    (-6.6, pale, "Missing"),
    (-2.3, colors[1], "Observed"),
    (2.6, colors[0], "Simulated"),
]:
    a.scatter(x, -0.24, color=c, s=21, marker="s", clip_on=False)
    a.text(x + 0.42, -0.24, l, va="center", fontsize=7.8)
panel(b, "b", "Training and deployment")
b.set(xlim=(0, 10), ylim=(0, 10))
b.axis("off")
for y, tx in [
    (9, "Paired histories"),
    (6.65, "Frozen teacher differences"),
    (4.3, "Response-weighted fitting"),
    (1, "One folded student"),
]:
    b.text(
        5,
        y,
        tx,
        ha="center",
        va="center",
        size=9,
        color=colors[0] if y == 1 else ink,
        weight="bold" if y == 1 else "normal",
    )
    if y > 1:
        b.annotate(
            "",
            xy=(5, y - (1.85 if y > 5 else 2.72)),
            xytext=(5, y - 0.5),
            arrowprops=dict(arrowstyle="->", color=gray, lw=0.85),
        )
b.axhline(2.75, color=pale, lw=1, ls="--")
b.text(0, 3, "Offline", size=7.8, color=gray)
b.text(0, 2, "Online", size=7.8, color=gray)
save(f, "01_method")
if not (src / "totals.csv").exists():
    sys.exit(0)
clips = [r for r in read("clips") if r["run"].startswith("test")]
totals = read("totals")
methods = ["pool", "birth", "phase"]
pal = [gray, violet, colors[0]]


def total(p, k, s="mean", c="mm"):
    return float(
        next(
            x[c]
            for x in totals
            if x["protocol"] == p and x["method"] == k and x["seed"] == s
        )
    )


files = list(dict.fromkeys(x["file"] for x in clips))
labels = [x[4:].replace("uo", "U-") for x in files]
f, axs = plt.subplots(1, 2, sharey=True, figsize=(7.05, 3.75))
f.subplots_adjust(top=0.86, bottom=0.13, left=0.16, right=0.98, wspace=0.22)
for a, p, na, q in zip(axs, mode, names, "ab"):
    for y, d in enumerate(files):
        Y = len(files) - 1 - y
        vals = [
            [
                float(x["mm"])
                for x in clips
                if x["file"] == d and x["protocol"] == p and x["method"] == k
            ]
            for k in methods
        ]
        a.hlines(
            Y, min(map(np.mean, vals)), max(map(np.mean, vals)), color=pale, lw=1.1
        )
        for j, (v, c, m) in enumerate(zip(vals, pal, "os^")):
            assert len(v) == 3
            a.hlines(Y + (j - 1) * 0.12, min(v), max(v), color=c, lw=0.8)
            a.scatter(np.mean(v), Y + (j - 1) * 0.12, c=c, s=17, marker=m, zorder=4)
    panel(a, q, na)
    a.set(
        yticks=range(len(files)),
        yticklabels=labels[::-1],
        xlabel="Position discrepancy (mm)",
        xlim=(0, None),
    )
    a.grid(axis="x", lw=0.4, color=pale)
    a.axhline(6.5, lw=0.65, ls=":", color=gray)
legend(f, ["Uniform replay", "Short-history replay", "Proposed"], pal)
save(f, "02_files")
ks = ["pool", "phaseiso", "axis", "release", "axisbridge", "phase"]
labs = [
    "Uniform replay",
    "Release pairs only",
    "Response only",
    "Actual clock",
    "Incomplete anchor + response",
    "Proposed",
]
f, axs = plt.subplots(1, 2, figsize=(7.05, 2.6), sharey=True)
f.subplots_adjust(left=0.31, wspace=0.25, bottom=0.2, top=0.85, right=0.99)
for a, p, na, q, col in zip(axs, mode, names, "ab", colors):
    panel(a, q, na)
    v = [total(p, k, "1901") for k in ks]
    ys = np.arange(len(ks))[::-1]
    a.barh(ys, v, height=0.58, color=[gray] + ["#AABCC4"] * 4 + [col])
    a.set(xlim=(0, 1.15), yticks=ys, yticklabels=labs, xlabel="Discrepancy (mm)")
    a.set_xticks([0, 0.25, 0.50, 0.75, 1])
    for y, z in zip(ys, v):
        a.text(z + 0.022, y, f"{z:.3f}", va="center", fontsize=8)
save(f, "03_controls")
f, axs = plt.subplots(1, 2, figsize=(7.05, 2.65))
f.subplots_adjust(wspace=0.39, bottom=0.21, top=0.8, left=0.10, right=0.99)
for a, p, na, q in zip(axs, mode, names, "ab"):
    panel(a, q, na)
    rows = [r for r in read("samples") if r["round"] == "0" and r["protocol"] == p]
    for i, k in enumerate(["live", "base", "pool", "birth", "phase"]):
        v = [float(x["ms"]) for x in rows if x["method"] == k]
        col = colors[0] if k == "phase" else gray
        a.scatter(
            i + np.linspace(-0.15, 0.15, len(v)),
            v,
            s=10,
            alpha=0.62,
            c=col,
            edgecolors="none",
        )
        a.hlines(np.median(v), i - 0.24, i + 0.24, color=col, lw=1.7)
    a.set(
        xticks=range(5),
        xticklabels=["Live", "V17", "Pool", "Birth", "Ours"],
        ylim=(0, 1780),
        ylabel="Rollout time (ms)",
    )
    a.grid(axis="y", lw=0.45, color=pale)
save(f, "04_time")
if not (src / "gate_summary.csv").exists():
    sys.exit(0)
f, axs = plt.subplots(1, 2, figsize=(7.05, 2.8), sharey=True)
f.subplots_adjust(left=0.12, wspace=0.19, bottom=0.21, top=0.77, right=0.99)
for a, p, na, q in zip(axs, mode, names, "ab"):
    panel(a, q, na)
    rs = [x for x in read("gate_summary") if x["protocol"] == p]
    for j, k in enumerate(methods):
        v = [
            float(next(x["rms"] for x in rs if x["method"] == k and x["stratum"] == s))
            * 1000
            for s in ["absent", "short", "cross", "mature"]
        ]
        a.bar(np.arange(4) + 0.24 * (j - 1), v, 0.215, color=pal[j])
    a.set(xticks=range(4), xticklabels=["Absent", "Short", "Crossing", "Full"])
    a.tick_params(axis="x", labelsize=8)
axs[0].set_ylabel("Action RMS ($10^{-3}$)")
legend(f, ["Uniform replay", "Short-history replay", "Proposed"], pal)
save(f, "05_states")
