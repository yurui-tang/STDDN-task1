"""English vector plots built exclusively from the unified measurements."""

from pathlib import Path
import argparse
import csv
import json
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import ScalarFormatter, NullLocator
from matplotlib.lines import Line2D
from verify_v17 import ROOT, SCENES

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.3,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 8.6,
        "axes.labelpad": 4,
        "lines.linewidth": 1.5,
        "lines.markersize": 5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.axisbelow": True,
        "text.color": "#1A2834",
        "axes.edgecolor": "#304559",
        "axes.labelcolor": "#213749",
        "xtick.color": "#304559",
        "ytick.color": "#304559",
        "legend.frameon": False,
        "legend.fontsize": 8.1,
    }
)
BLUE = "#12679E"
PURPLE = "#735294"
RED = "#C14A24"
GREY = "#54677B"
TEAL = "#008579"
LIGHT = "#DDE5EB"
BLACK = "#142737"
NAMES = {
    "full": "Original step loop",
    "paper": "8–8–9 cache",
    "risk": "Risk budget",
    "early": "Step replay",
    "live": "Full-step graph",
    "old": "Optimized risk",
    "spatial": "Spatial only",
    "both_8": "Proposed (8)",
    "both_12": "Proposed (12)",
    "fixed": "Fixed clock",
}
C = {
    "full": GREY,
    "paper": PURPLE,
    "risk": RED,
    "early": GREY,
    "live": GREY,
    "old": RED,
    "spatial": TEAL,
    "both_8": BLUE,
    "both_12": TEAL,
    "fixed": GREY,
}
MARK = {"both_8": "o", "both_12": "^", "paper": "s", "old": "D", "live": "v"}


def addlabel(f, x, letter):
    f.text(
        x,
        0.974,
        letter,
        ha="left",
        va="top",
        fontsize=11.5,
        fontweight="bold",
        color=BLACK,
    )


def end(f, out, name):
    for ext in ["pdf", "svg", "png"]:
        f.savefig(out / (name + "." + ext), dpi=600, facecolor="white")
    plt.close(f)


def legend(a, methods, **kwargs):
    h = [
        Line2D([0], [0], color=C[k], ls="none", marker=MARK[k], label=NAMES[k])
        for k in methods
    ]
    a.legend(
        handles=h,
        handletextpad=0.4,
        handlelength=1.0,
        borderaxespad=0,
        columnspacing=1.2,
        **kwargs,
    )


def logaxis(a, ticks):
    a.set_xscale("log")
    a.set_xticks(ticks)
    a.xaxis.set_major_formatter(ScalarFormatter())
    a.xaxis.set_minor_locator(NullLocator())
    a.grid(axis="x", color=LIGHT, lw=0.6)


def setup():
    f = plt.figure(figsize=(7.05, 2.85))
    addlabel(f, 0.008, "a")
    addlabel(f, 0.517, "b")
    return f


def timeplot(M, out):
    f = setup()
    a = f.add_axes([0.147, 0.193, 0.329, 0.682])
    b = f.add_axes([0.608, 0.193, 0.37, 0.682])
    m = M["overall"]
    ks = ["full", "early", "live", "spatial", "both_8", "both_12"]
    ticks = np.arange(len(ks))[::-1]
    logaxis(a, [0.3, 1, 3, 10, 30])
    a.set_xlim(0.21, 42)
    for y, k in zip(ticks, ks):
        x = m[k]["ms"] / 1000
        a.plot([0.21, x], [y, y], color=LIGHT, lw=1.2)
        a.plot(x, y, "o", color=C[k], ms=5.2)
        a.annotate(
            f"{x:.2f}" if x >= 1 else f"{x:.3f}",
            (x, y),
            xytext=(-5 if x > 10 else 5, 0),
            textcoords="offset points",
            ha="right" if x > 10 else "left",
            va="center",
            fontsize=7.8,
            color=C[k],
            weight="bold",
        )
    a.set_yticks(ticks, labels=[NAMES[k] for k in ks])
    a.tick_params(axis="y", length=0)
    a.set_ylim(-0.55, len(ks) - 0.45)
    a.set_xlabel("Mean rollout time (s, log scale)")
    a.set_title("Full-model comparisons", fontsize=9, weight="bold", loc="left", pad=6)
    ks = ["old", "both_8", "both_12"]
    for y, s in enumerate(SCENES[::-1]):
        u = M["scenes"][s]
        for dy, k in zip([0.20, 0, -0.20], ks):
            b.plot([u[k]["lo"], u[k]["hi"]], [y + dy] * 2, color=C[k], lw=1.1)
            b.plot(u[k]["ms"], y + dy, marker=MARK[k], color=C[k], ms=4.5)
    b.set_ylim(-0.55, 3.55)
    b.set_yticks(range(4), labels=[s.upper() for s in SCENES[::-1]])
    b.set_xlabel("Rollout time (ms)")
    b.grid(axis="x", color=LIGHT, lw=0.6)
    b.margins(x=0.06)
    b.tick_params(axis="y", length=0)
    legend(
        b, ks, ncol=1, loc="upper right", bbox_to_anchor=(1.01, 1.015), labelspacing=0.3
    )
    b.set_title(
        "Fast configurations by scene", fontsize=9, weight="bold", loc="left", pad=6
    )
    end(f, out, "01_runtime")


def paired(M, out):
    f = setup()
    for x, k, title in [
        (0.103, "both_8", "8-frame correction"),
        (0.608, "both_12", "12-frame correction"),
    ]:
        ax = f.add_axes([x, 0.192, 0.36, 0.67])
        ax.axvline(0, lw=0.8, color=BLACK, ls="--")
        for y, s in enumerate(SCENES[::-1]):
            u = M["scenes"][s]
            t = 100 * (1 - np.array(u[k]["times"]) / np.array(u["old"]["times"]))
            v = 100 * (1 - u[k]["ms"] / u["old"]["ms"])
            offs = np.linspace(-0.14, 0.14, len(t))
            ax.plot(
                t,
                y + offs,
                ls="none",
                marker="o",
                mfc="white",
                mec=C[k],
                ms=4.1,
                mew=0.8,
            )
            ax.plot(v, y, "D", color=C[k], ms=5)
        ax.set_yticks(range(4), labels=[s.upper() for s in SCENES[::-1]])
        ax.set_ylim(-0.5, 3.5)
        ax.set_xlim(-35, 35)
        ax.set_xticks(np.arange(-30, 31, 10))
        ax.set_xlabel("Time saved vs optimized risk (%)")
        ax.grid(axis="x", color=LIGHT, lw=0.55)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontsize=9, fontweight="bold", loc="left", pad=7)
    end(f, out, "02_paired")


def fidelity(M, out, curves):
    f = setup()
    ax = f.add_axes([0.098, 0.193, 0.374, 0.675])
    b = f.add_axes([0.602, 0.193, 0.37, 0.675])
    ks = ["paper", "old", "both_8", "both_12"]
    for y, s in enumerate(SCENES[::-1]):
        u = M["scenes"][s]
        for k, dy in zip(ks, [0.20, 0.07, -0.065, -0.2]):
            ax.plot(u[k]["mm"], y + dy, marker=MARK[k], color=C[k], ms=4.4)
    ax.set_yticks(range(4), labels=[s.upper() for s in SCENES[::-1]])
    ax.set_ylim(-0.55, 3.55)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.12, 170)
    logaxis(ax, [0.2, 1, 5, 20, 100])
    ax.set_xlabel("Mean displacement (mm, log scale)")
    ax.set_title(
        "Deviation from the reference", fontsize=9, fontweight="bold", loc="left", pad=7
    )
    b.set_title(
        "UCY: evolution over time", fontsize=9, fontweight="bold", loc="left", pad=7
    )
    for k in ["old", "paper", "both_12", "both_8"]:
        arr = [q for q in curves if q["scene"] == "ucy" and q["method"] == k]
        xx = np.array([float(q["rel_s"]) for q in arr])
        yy = np.array([float(q["mean_mm"]) for q in arr])
        ww = np.array([int(q["n"]) for q in arr])
        tt = np.floor(xx).astype(int)
        bins = np.unique(tt)
        z = np.array([np.average(yy[tt == t], weights=ww[tt == t]) for t in bins])
        z[z <= 0] = np.nan
        b.plot(
            bins + 0.5,
            z,
            color=C[k],
            lw=1.18,
            marker=MARK[k],
            ms=3.5,
            markevery=7,
            label=NAMES[k],
        )
    b.set_yscale("log")
    b.yaxis.set_minor_locator(NullLocator())
    b.set_xlabel("Elapsed simulation time (s)")
    b.set_ylabel("Displacement (mm)")
    b.set_ylim(0.01, 470)
    b.set_yticks([0.01, 0.1, 1, 10, 100], labels=["0.01", "0.1", "1", "10", "100"])
    b.grid(axis="y", color=LIGHT, lw=0.6)
    b.set_xlim(0, 53)
    b.legend(
        ncol=2,
        loc="lower right",
        bbox_to_anchor=(1.04, -0.01),
        handletextpad=0.4,
        handlelength=1.5,
        columnspacing=0.8,
        fontsize=7.6,
    )
    end(f, out, "03_fidelity")


def matched(m, out):
    f = setup()
    a = f.add_axes([0.12, 0.193, 0.35, 0.65])
    b = f.add_axes([0.607, 0.193, 0.36, 0.65])
    rows = [
        ("features_4", "Cache (4)"),
        ("features_8", "Cache (8)"),
        ("both_8", "Proposed (8)"),
        ("features_12", "Cache (12)"),
        ("both_12", "Proposed (12)"),
    ]
    g = m["overall"]
    y = np.arange(5)[::-1]
    for ax, field, title, xlab in [
        (a, "ms", "Rollout time", "Mean rollout time (ms)"),
        (b, "mm", "Trajectory deviation", "Mean displacement (mm)"),
    ]:
        vals = np.array([g[k][field] for k, _ in rows])
        colors = [C.get(k, GREY) for k, _ in rows]
        ax.barh(y, vals, height=0.55, color=colors)
        ax.set_xlim(0, 1.3 * vals.max())
        ax.grid(axis="x", color=LIGHT, lw=0.6)
        ax.set_title(title, fontsize=9, fontweight="bold", loc="left", pad=9)
        for yy, v in zip(y, vals):
            ax.annotate(
                f"{v:.1f}" if field == "ms" else f"{v:.2f}",
                (v, yy),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
            )
        ax.set_xlabel(xlab)
        ax.set_yticks(y, labels=[j for _, j in rows])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.55, 4.55)
    end(f, out, "04_clock")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=ROOT / "docs/measured_results/v17")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    j = json.loads((a.source / "summary.json").read_text())
    m = j["main"]
    timeplot(m, a.out)
    paired(m, a.out)
    with (a.source / "per_frame.csv").open(encoding="utf-8-sig") as stream:
        fidelity(m, a.out, list(csv.DictReader(stream)))
    matched(j["matched"], a.out)
