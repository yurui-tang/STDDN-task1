"""English plots generated from the audit tables; no manual data points."""

from pathlib import Path
import json, csv, sys
from statistics import mean
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

from audit_v20 import DEV, U

base, out = map(Path, sys.argv[1:3])
out.mkdir(exist_ok=True, parents=True)
s = json.loads((base / "summary.json").read_text())["results"]


def read(name):
    with (base / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.labelsize": 8.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "lines.linewidth": 1.35,
        "text.color": "#162C3C",
        "axes.labelcolor": "#162C3C",
    }
)
navy = "#235980"
teal = "#007F73"
orange = "#C14D21"
grey = "#657985"
light = "#DDE4E8"
mag = "#815891"


def panel(ax, letter, title):
    ax.text(
        -0.17,
        1.095,
        letter,
        transform=ax.transAxes,
        fontsize=12,
        weight="bold",
        va="center",
    )
    ax.text(
        0, 1.095, title, transform=ax.transAxes, fontsize=9, weight="bold", va="center"
    )


def save(f, name):
    for ext in ("pdf", "svg", "png"):
        f.savefig(out / (name + "." + ext), dpi=600, facecolor="white")
    f.savefig(out / (name + "-preview.png"), dpi=150, facecolor="white")
    plt.close(f)


f, (a, b) = plt.subplots(1, 2, figsize=(7.04, 2.87))
f.subplots_adjust(left=0.121, right=0.97, bottom=0.225, top=0.746, wspace=0.43)
for ax, ph, letter, title in zip(
    (a, b), ("main", "held"), "ab", ("Development recordings", "First external set")
):
    panel(ax, letter, title)
    y = s[ph]["average"]
    ax.grid(axis="y", color=light, lw=0.6)
    for color, label, ks, mk in [
        (grey, "Frozen history", ["base-block", "base-space"], "s"),
        (teal, "Corrected history", ["base-history", "base"], "o"),
    ]:
        values = [y[k]["mm"] for k in ks]
        ax.plot([0, 1], values, color=color, marker=mk, label=label, markersize=5)
        for j, v in enumerate(values):
            ax.text(j + 0.049, v + 0.16, f"{v:.2f}", color=color, va="bottom", size=8)
    ax.set(
        xlim=(-0.15, 1.35),
        ylim=(0, 16.3 if ph == "main" else 11),
        xticks=[0, 1],
        xticklabels=["Cached spatial", "Current spatial"],
        ylabel="Mean trajectory drift (mm)",
    )
f.legend(
    *a.get_legend_handles_labels(),
    ncol=2,
    loc="upper center",
    bbox_to_anchor=(0.53, 0.999),
)
save(f, "01_interventions")

f, (a, b) = plt.subplots(1, 2, figsize=(7.04, 2.99))
f.subplots_adjust(left=0.10, right=0.974, bottom=0.20, top=0.745, wspace=0.36)
for ax, ph, letter, title in zip(
    (a, b), ("uo", "uo_entry"), "ab", ("Observation window", "Entry only")
):
    panel(ax, letter, title)
    ax.grid(axis="y", color=light, lw=0.6)
    for k, color, mk, label in [
        ("base", grey, "s", "V17"),
        ("lift", teal, "o", "V20"),
        ("orbit", orange, "^", "Reduced-space training"),
    ]:
        vals = [s[ph]["recordings"][d][k]["mm"] for d in U]
        ax.plot(
            range(1, 10),
            vals,
            ls="" if k == "orbit" else "-",
            marker=mk,
            color=color,
            label=label,
            markersize=4.7 if k != "orbit" else 4,
            markerfacecolor="none" if k == "orbit" else color,
        )
    ax.set(
        ylim=(0, 4.3),
        xlim=(0.6, 9.4),
        xticks=range(1, 10),
        xlabel="Corridor recording",
        ylabel="Mean trajectory drift (mm)",
    )
f.legend(
    *a.get_legend_handles_labels(),
    ncol=3,
    loc="upper center",
    bbox_to_anchor=(0.54, 0.998),
)
save(f, "02_observation")

f, (a, b) = plt.subplots(1, 2, figsize=(7.04, 2.98))
f.subplots_adjust(left=0.1, right=0.969, bottom=0.20, top=0.745, wspace=0.41)
panel(a, "a", "Residual cancellation")
panel(b, "b", "Coordinate perturbations")
lag = read("diagnostics")
ctrl = read("counterfactual")
for d, color, mk in zip(DEV, [navy, teal, orange, mag], ["s", "o", "^", "D"]):
    rows = [
        x
        for x in lag
        if x["method"] == "base" and x["scene"] == d and int(x["lag"]) > 0
    ]
    a.plot(
        range(1, 8),
        [100 * float(x["gain"]) for x in rows],
        color=color,
        marker=mk,
        label=d.upper(),
        ms=3.8,
    )

    def mse(k, altered):
        return mean(
            float(r["mse"])
            for r in ctrl
            if r["scene"] == d
            and r["method"] == k
            and bool(int(r["rotation_deg"]) or int(r["shift_m"])) == altered
        )

    b.plot(
        [0, 1],
        [mse("wide", j) / mse("plain", j) for j in (False, True)],
        color=color,
        marker=mk,
        ms=4.7,
    )
a.set(
    xlabel="Steps since last anchor",
    ylabel="Reduction in squared error (%)",
    xticks=range(1, 8),
)
a.grid(axis="y", color=light, lw=0.6)
a.axhline(0, ls="--", lw=0.7, color=grey)
b.axhline(1, ls="--", lw=0.8, color=grey)
b.set(
    xlim=(-0.23, 1.22),
    xticks=[0, 1],
    xticklabels=["Original", "Transformed"],
    ylabel="MSE ratio (augmented / natural)",
)
b.set_yscale("log")
b.set_yticks([0.1, 0.2, 0.5, 1, 2, 4], ["0.1", "0.2", "0.5", "1", "2", "4"])
b.grid(axis="y", color=light, lw=0.6)
f.legend(
    *a.get_legend_handles_labels(),
    ncol=4,
    loc="upper center",
    bbox_to_anchor=(0.53, 0.999),
)
save(f, "03_mechanisms")

f, (a, b) = plt.subplots(1, 2, figsize=(7.04, 2.88))
f.subplots_adjust(left=0.105, right=0.97, bottom=0.206, top=0.748, wspace=0.43)
events = read("behavior")
onset = read("onset")
panel(a, "a", "Close-pair disagreement")
panel(b, "b", "Error after entry")
for k, color, mk, label in [
    ("features_8", orange, "^", "Whole cache"),
    ("base", grey, "s", "V17"),
    ("lift", teal, "o", "V20"),
]:
    rads = [0.3, 0.4, 0.5, 0.6, 0.7]
    num = [
        sum(
            int(row["xor"])
            for row in events
            if row["phase"] == "uo"
            and row["rule"] == "all"
            and row["method"] == k
            and float(row["radius"]) == x
        )
        for x in rads
    ]
    a.plot(rads, num, color=color, marker=mk, label=label, ms=4.3)
    age = [3, 7, 15, 23, 31, 47]
    vals = [
        mean(
            float(row["mm"])
            for row in onset
            if row["phase"] == "uo_entry"
            and row["method"] == k
            and int(row["age"]) == x
        )
        for x in age
    ]
    b.plot(age, vals, color=color, marker=mk, ms=4.3)
a.set(
    yscale="log",
    xlabel="Distance threshold (m)",
    xticks=rads,
    ylabel="Disagreeing pair-frames",
)
b.set(
    xlabel="Steps after entry",
    ylabel="Common-point drift (mm)",
    xticks=age,
    yscale="log",
)
for ax in (a, b):
    ax.grid(axis="y", color=light, lw=0.6)
f.legend(
    *a.get_legend_handles_labels(),
    ncol=3,
    loc="upper center",
    bbox_to_anchor=(0.54, 0.998),
)
a.set_yticks([30, 60, 100, 200, 400, 800], ["30", "60", "100", "200", "400", "800"])
save(f, "04_behavior")

assert "lmain" in s
f, (a, b) = plt.subplots(1, 2, figsize=(7.04, 2.8))
f.subplots_adjust(left=0.11, right=0.97, bottom=0.21, top=0.738, wspace=0.41)
panel(a, "a", "Paired runtime")
panel(b, "b", "Trajectory fidelity")
samples = read("samples")
xs = np.arange(4)
for off, k, color, mk, label in [
    (-0.20, "base", grey, "s", "V17"),
    (0, "lift", teal, "o", "V20"),
    (0.20, "lift-delta-16", mag, "^", "V20 (16 steps)"),
]:
    for i, d in enumerate(DEV):

        def tm(m):
            return np.array(
                [
                    float(t["seconds"])
                    for t in samples
                    if t["scene"] == d
                    and t["phase"] == "lmain"
                    and t["method"] == m
                    and t["round"] == "0"
                ]
            )

        speed = tm("live") / tm(k)
        a.scatter(
            i + off + np.linspace(-0.048, 0.048, len(speed)),
            speed,
            s=8,
            c=color,
            alpha=0.38,
            lw=0,
        )
        a.plot(
            i + off,
            np.median(speed),
            ls="",
            marker=mk,
            color=color,
            ms=4.9,
            label=label if i == 0 else None,
        )
        b.plot(
            i + off,
            s["lmain"]["recordings"][d][k]["mm"],
            ls="",
            marker=mk,
            color=color,
            ms=5,
        )
for ax in (a, b):
    ax.grid(axis="y", lw=0.6, color=light)
    ax.set_xticks(xs, [d.upper() for d in DEV])
    ax.set_xlim(-0.55, 3.55)
a.set_ylabel("Speedup over full-step graph (×)")
a.axhline(1, lw=0.7, ls="--", color=grey)
b.set_ylabel("Mean trajectory drift (mm)")
b.set_ylim(bottom=0)
f.legend(
    *a.get_legend_handles_labels(),
    ncol=3,
    loc="upper center",
    bbox_to_anchor=(0.53, 0.999),
)
save(f, "05_runtime")

# No pooling of test clips as independent people: the second panel summarizes local actions only.
phases = ["entry1901", "entry1902", "entry1903", "window1901"]
extra = json.loads((base / "boundary.json").read_text())["results"]
strata = read("strata")
f, (a, b) = plt.subplots(1, 2, figsize=(7.04, 3.02))
f.subplots_adjust(left=0.103, right=0.967, bottom=0.22, top=0.745, wspace=0.45)
panel(a, "a", "Later time segments")
panel(b, "b", "Fixed-state action error")
for k, lab, color, mk, off in [
    ("base", "V17", grey, "s", -0.22),
    ("lift", "V20", navy, "^", -0.075),
    ("pool", "Uniform replay", orange, "D", 0.075),
    ("birth", "Short-history replay", teal, "o", 0.22),
]:
    a.plot(
        np.arange(4) + off,
        [extra[ph][k]["mm"] for ph in phases],
        ls="",
        marker=mk,
        color=color,
        ms=4.7,
        label=lab,
    )
    vals = []
    for group in ["absent", "partial", "full"]:
        ss = [r for r in strata if r["method"] == k and r["group"] == group]
        vals.append(
            np.sqrt(
                np.average(
                    [float(x["mse_action"]) for x in ss],
                    weights=[int(x["points"]) for x in ss],
                )
            )
        )
    b.plot(np.arange(3) + off, vals, ls="", marker=mk, color=color, ms=4.7)
a.set(
    xticks=np.arange(4),
    xticklabels=["1901", "1902", "1903", "1901"],
    xlim=(-0.5, 3.5),
    ylabel="Mean trajectory drift (mm)",
)
a.set_ylim(bottom=0)
a.axvline(2.5, lw=0.8, color=grey, ls="--")
a.text(0.375, -0.235, "Entry only", ha="center", transform=a.transAxes)
a.text(0.875, -0.235, "Window", ha="center", transform=a.transAxes)
b.set(
    xticks=np.arange(3),
    xticklabels=["Absent\nat anchor", "Partial\nhistory", "Full\nhistory"],
    xlim=(-0.5, 2.5),
    yscale="log",
    ylabel="Action RMS error (m s$^{-2}$)",
)
for ax in (a, b):
    ax.grid(axis="y", color=light, lw=0.6)
f.legend(
    *a.get_legend_handles_labels(),
    ncol=4,
    loc="upper center",
    bbox_to_anchor=(0.531, 0.999),
    columnspacing=1.2,
    handletextpad=0.35,
)
b.set_yticks([.0003, .001, .003, .006], ["0.0003", "0.001", "0.003", "0.006"])
b.tick_params(axis="y", labelsize=7.5)
save(f, "06_boundary")
