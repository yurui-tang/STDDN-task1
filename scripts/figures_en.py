"""Rebuild English vector artwork from archived observations (Matplotlib >=3.5)."""

from pathlib import Path
import argparse, json, csv
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import ScalarFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "docs/measured_results"
p = argparse.ArgumentParser()
p.add_argument("--out", type=Path, default=ROOT / "docs/figures/en")
p.add_argument(
    "--trace", type=Path, default=ROOT / "outputs/v15/raw/extra/gc_2040_0.npz"
)
p.add_argument("--only", choices=["main", "archive", "transfer", "all"], default="all")
args = p.parse_args()
out = args.out
out.mkdir(parents=True, exist_ok=True)
font = next(
    n
    for n in ["Arial", "Liberation Sans", "DejaVu Sans"]
    if n in {x.name for x in fm.fontManager.ttflist}
)
mpl.rcParams.update(
    {
        "font.family": font,
        "font.size": 6.7,
        "axes.titlesize": 7,
        "axes.titleweight": "bold",
        "axes.labelsize": 7,
        "axes.linewidth": 0.55,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.pad": 2.7,
        "ytick.major.pad": 2.7,
        "legend.fontsize": 6.6,
        "legend.frameon": False,
        "legend.handlelength": 1.95,
        "legend.columnspacing": 1.8,
        "lines.linewidth": 1.1,
        "lines.markersize": 3.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "spatial-crowd-16",
        "axes.unicode_minus": True,
        "axes.labelpad": 3,
        "axes.titlepad": 5,
    }
)
blue = "#0072B2"
orange = "#D55E00"
teal = "#00866B"
gray = "#545A63"
purple = "#865A9D"
gold = "#DF9D10"
light = "#BAC5CE"


def canvas(h=60, w=183):
    return plt.figure(figsize=(w / 25.4, h / 25.4), dpi=150)


def panel(fig, x, label, y=0.954):
    fig.text(x, y, label, va="top", fontweight="bold", fontsize=8)


def key(fig, ax, n, y=1):
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.52, y),
        ncol=n,
        borderaxespad=0,
    )


def save(f, name):
    f.canvas.draw()
    for txt in f.findobj(mpl.text.Text):
        if not txt.get_visible() or not txt.get_text():
            continue
        assert not any("\u4e00" <= c <= "\u9fff" for c in txt.get_text()), (
            txt.get_text()
        )
        r = txt.get_window_extent()
        w, h = f.canvas.get_width_height()
        if txt.axes is None:
            continue
        if r.x0 < -1 or r.y0 < -1 or r.x1 > w + 1 or r.y1 > h + 1:
            print("CHECK", name, txt.get_text(), r.bounds, (w, h))
    for ext in ["pdf", "svg", "png"]:
        f.savefig(
            out / (name + "." + ext),
            dpi=600,
            facecolor="white",
            metadata={"Creator": "STDDN spatial inference study"}
            if ext != "png"
            else None,
        )
    plt.close(f)
    print(name, flush=True)


def hbars(ax, labels, values, colors, fmt=".1f", factor=1.15):
    y = np.arange(len(labels))
    ax.barh(y, values, color=colors, height=0.57)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    m = max(values)
    ax.set_xlim(0, m * factor)
    for i, v in enumerate(values):
        ax.text(v + m * 0.018, i, format(v, fmt), va="center", fontsize=6.3)


def main_figures():
    s = json.loads((BASE / "v15/summary.json").read_text())
    g = s["groups"]
    t = s["timing"]
    arr = np.load(args.trace)
    fig = canvas(56)
    ax = fig.add_axes([0.083, 0.205, 0.887, 0.655])
    for m, c, style, label in [
        ("free_12", orange, "-", "Second-order approximation"),
        ("retain_12", blue, "--", "First-order correction"),
        ("guard_12", teal, ":", "Two-hop repair"),
    ]:
        d = np.linalg.norm((arr[m] - arr["live"])[:, 76], axis=-1) * 1000
        ax.plot(
            np.where(arr["valid"][:, 76], d, np.nan),
            color=c,
            ls=style,
            lw=1.15,
            label=label,
        )
    ax.axvline(469, color=gray, ls="--", lw=0.65)
    ax.annotate(
        "Exposure to an atypical\nneighbour at frame 469",
        (469, 47),
        (454, 58),
        arrowprops={"arrowstyle": "-", "color": "black", "lw": 0.55},
        fontsize=6.4,
    )
    ax.set(
        xlim=(452, 541),
        ylim=(-1, 75),
        xticks=np.arange(460, 541, 10),
        yticks=[0, 15, 30, 45, 60, 75],
        xlabel="Simulation frame",
        ylabel="Position deviation (mm)",
    )
    key(fig, ax, 3, 0.993)
    save(fig, "01_gc2040")
    fig = canvas(65)
    ax = fig.add_axes([0.244, 0.185, 0.72, 0.775])
    d = t["bridge"]
    keys = ["live", "old", "retain_12", "free_12", "dual_12", "both_12", "both_8"]
    names = [
        "Full recomputation",
        "Risk-budget refresh",
        "First-order correction, 12",
        "Second-order approximation, 12",
        "Two-hop repair + obstacles, 12",
        "Full spatial computation, 12",
        "Full spatial computation, 8",
    ]
    hbars(
        ax,
        names,
        [d[k]["ms"] for k in keys],
        [gray, light, blue, orange, gold, teal, teal],
        factor=1.09,
    )
    ax.set(
        xticks=np.arange(0, 901, 150),
        xlabel="Mean rollout time across four scenes (ms)",
    )
    save(fig, "02_latency")
    fig = canvas(61)
    ax = fig.add_axes([0.085, 0.21, 0.887, 0.635])
    xx = np.arange(4)
    for i, (k, c, n) in enumerate(
        [
            ("retain_12", blue, "First-order, 12"),
            ("free_12", orange, "Second-order, 12"),
            ("both_12", gray, "Full spatial, 12"),
            ("both_8", teal, "Full spatial, 8"),
        ]
    ):
        v = [
            g[q][k if q != "new" else k.replace("both", "fused")]["mm"]
            for q in ["mix22", "mix21", "new", "mix34"]
        ]
        bars = ax.bar(xx + (i - 1.5) * 0.207, v, width=0.187, label=n, color=c)
        ax.bar_label(bars, fmt="%.2f", padding=1.8, fontsize=5.9)
    ax.set(
        xticks=xx,
        xticklabels=[
            "Initial set\n(22 clips)",
            "Excluding GC 2040\n(21 clips)",
            "Additional set\n(12 clips)",
            "All recordings\n(34 clips)",
        ],
        ylabel="Mean trajectory deviation (mm)",
        ylim=(0, 1.18),
    )
    ax.set_xlim(-0.51, 3.51)
    key(fig, ax, 4, 0.993)
    save(fig, "03_fidelity")
    fig = canvas(64)
    for j, ds in enumerate(["gc", "ucy"]):
        ax = fig.add_axes([0.088 + 0.485 * j, 0.185, 0.39, 0.60])
        panel(fig, 0.014 + 0.485 * j, "ab"[j], 0.87)
        rows = sorted(
            [
                r
                for r in s["scale"]
                if r["dataset"] == ds and r["pattern"] == "fixed_density"
            ],
            key=lambda r: r["n"],
        )
        nums = [r["n"] for r in rows]
        for k, c, l, m, ls in [
            ("torch_shared", gray, "Original network", "o", "-"),
            ("guard", orange, "Two-hop repair", "^", "--"),
            ("fused", teal, "Full spatial kernel", "D", "-"),
            ("search", blue, "Neighbour search only", "s", ":"),
        ]:
            ax.plot(
                nums,
                [r[k] for r in rows],
                marker=m,
                mfc="white",
                mew=0.85,
                ls=ls,
                color=c,
                label=l,
            )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.minorticks_off()
        ax.set_xticks(nums)
        ax.set_yticks([10, 20, 40, 80, 160, 320, 640])
        ax.set_ylim(8, 710)
        ax.set_xlim(111, 2365)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.set_xlabel("Number of pedestrians")
        ax.set_title(("GC, 8 channels", "UCY, 16 channels")[j], loc="left")
        if j == 0:
            ax.set_ylabel("Time per frame (µs)")
    key(fig, ax, 4, 0.998)
    save(fig, "04_scaling")
    fig = canvas(68)
    a = fig.add_axes([0.093, 0.185, 0.39, 0.67])
    b = fig.add_axes([0.591, 0.185, 0.383, 0.67])
    panel(fig, 0.01, "a")
    panel(fig, 0.51, "b")
    q = t["fair"]
    datasets = ["gc", "ucy", "eth", "hotel"]
    for i, ds in enumerate(datasets):
        x = np.array(q["retain_8"]["process_means"][ds])
        y = np.array(q["both_8"]["process_means"][ds])
        a.scatter(
            i + np.linspace(-0.135, 0.135, 5),
            100 * (1 - y / x),
            s=14,
            facecolor=blue,
            edgecolor="white",
            linewidth=0.32,
        )
        a.plot(
            [i - 0.22, i + 0.22],
            [np.median(100 * (1 - y / x))] * 2,
            color="black",
            lw=0.8,
        )
    a.axhline(0, lw=0.55, c=gray, ls="--")
    a.set(
        xticks=range(4),
        xticklabels=[v.upper() for v in datasets],
        ylabel="Reduction in rollout time (%)",
        xlim=(-0.5, 3.5),
    )
    a.set_title("Paired timing at an 8-frame interval", loc="left")
    rows = [
        json.loads(path.read_text())["metrics"]
        for path in sorted((BASE / "v15/raw/fair_extra").glob("*.json"))
        + sorted((BASE / "v15/raw/fair").glob("*_0_0.json"))
    ]
    assert len(rows) == 34
    x, y = np.asarray(
        [[r[k]["drift"] * 1000 for k in ["retain_8", "both_8"]] for r in rows]
    ).T
    m = max(x.max(), y.max()) * 1.075
    b.plot([0, m], [0, m], ls="--", lw=0.7, color=gray)
    for cond, mk, c, n in [
        (x > y, "o", teal, "Lower"),
        (x <= y, "^", orange, "Equal or higher"),
    ]:
        b.scatter(
            x[cond],
            y[cond],
            s=14,
            marker=mk,
            c=c,
            linewidths=0.32,
            edgecolors="white",
            label=n,
        )
    b.set(
        xlabel="First-order deviation (mm)",
        ylabel="Full spatial deviation (mm)",
        xlim=(0, m),
        ylim=(0, m),
    )
    b.legend(loc="upper left", handlelength=1, borderpad=0.15)
    b.set_title("Mean deviation per clip", loc="left")
    save(fig, "05_matched_interval")


if args.only in ("main", "all"):
    main_figures()


def archive_figures():
    from verify_v7 import SCENES, read, seconds
    from verify_v10 import audit, PERIOD
    from verify_v14 import NAMES, aggregate
    from statistics import median
    from matplotlib.patches import Rectangle

    def get(ds, suffix):
        return json.loads((BASE / f"v6/{ds}_{suffix}.json").read_text())

    labels = [d.upper() for d in SCENES]
    fig = canvas(58)
    ax = fig.add_axes([0.087, 0.19, 0.887, 0.648])
    xs = np.arange(4)
    for j, (k, col, label) in enumerate(
        [
            ("original", gray, "Original"),
            ("direct", blue, "Heading only"),
            ("grid", teal, "Heading and grid reuse"),
        ]
    ):
        v = [
            sum(r["methods"][k]["seconds"] for r in get(d, "sequence")["samples"][1:])
            for d in SCENES
        ]
        ax.bar(xs + (j - 1) * 0.245, v, width=0.224, label=label, color=col)
    ax.set(xticks=xs, xticklabels=labels, ylabel="Time for ten training updates (s)")
    key(fig, ax, 3)
    save(fig, "S01_training_v6")

    def grid(variants, suffix, v10=False):
        fig = canvas(100)
        axes = fig.subplots(2, 2)
        fig.subplots_adjust(
            left=0.105, right=0.975, bottom=0.115, top=0.862, hspace=0.58, wspace=0.3
        )
        for j, (ds, ax) in enumerate(zip(SCENES, axes.flat)):
            ax.set_title(ds.upper(), loc="left")
            ax.set_xlabel("Rollout time (ms)" if v10 else "Rollout time (s)")
            ax.set_ylabel("Mean deviation (cm)")
            panel(
                fig, 0.018 + (0.49 if j % 2 else 0), "abcd"[j], 0.917 - 0.47 * (j // 2)
            )
            for k, col, marker, l in variants:
                if v10:
                    periods = sorted({4, 8, 12, 24, PERIOD[ds]})
                    vals = [
                        r["confirm"][ds][k if i == PERIOD[ds] else f"{k}_{i}"]
                        for i in periods
                    ]
                    x, y = zip(*[(t["ms"], t["drift"] * 100) for t in vals])
                    ax.set_yscale("log")
                    ax.minorticks_off()
                else:
                    a = get(ds, "tradeoff")
                    pairs = [
                        (
                            median(
                                z["seconds"]
                                for z in a["samples"]
                                if z["method"] == m and z["round"] >= 0
                            ),
                            a["comparisons"][m + "__teacher_distance"]["mean"] * 100,
                        )
                        for m in a["meta"]["settings"]["methods"]
                        if m.startswith(k)
                    ]
                    x, y = zip(*sorted(pairs))
                ax.plot(
                    x,
                    y,
                    marker=marker,
                    mfc="white",
                    mew=0.9,
                    color=col,
                    label=l,
                    lw=0.9,
                )
                ax.margins(0.12, 0.16)
        key(fig, axes[0, 0], 2, 0.998)
        save(fig, suffix)

    grid(
        [
            ("fixed", blue, "o", "Fixed refresh"),
            ("graph", orange, "s", "Separate history refresh"),
        ],
        "S02_tradeoff_v6",
    )
    rows = []
    for d in SCENES:
        jobs = [read(d, f"risk_{i}") for i in (0, 2)]
        m = jobs[0]["metrics"]
        rows.append(
            [100 * (seconds(jobs, "center") / seconds(jobs, "fast") - 1)]
            + [100 * (m["center"][k] - m["fast"][k]) for k in ("drift", "mae")]
        )
    fig = canvas(54)
    for j, n in enumerate(
        [
            "Change in time (%)",
            "Change in deviation (cm)",
            "Change in trajectory MAE (cm)",
        ]
    ):
        ax = fig.add_axes([0.077 + j * 0.33, 0.21, 0.236, 0.66])
        panel(fig, 0.012 + 0.33 * j, "abc"[j])
        ax.axvline(0, c=gray, lw=0.6)
        vals = np.array(rows)[:, j]
        ax.barh(xs, vals, color=[blue if v < 0 else orange for v in vals], height=0.55)
        ax.set_yticks(xs, labels)
        ax.invert_yaxis()
        ax.set_xlabel(n)
        ax.margins(x=0.13)
    save(fig, "S03_risk_v7")
    fig = canvas(53)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for x, t in [
        (0.02, "Refresh frame r"),
        (0.329, "Reuse frame t"),
        (0.66, "Prediction"),
        (0.845, "State update"),
    ]:
        ax.text(x, 0.9, t, fontsize=7, weight="bold")

    def box(x, y, w, t, c):
        ax.add_patch(
            Rectangle((x, y - 0.125), w, 0.25, facecolor="white", edgecolor=c, lw=0.85)
        )
        ax.text(x + w / 2, y, t, ha="center", va="center", linespacing=1.35)

    def arrow(x, y, u, v):
        ax.annotate(
            "",
            (u, v),
            (x, y),
            arrowprops=dict(
                arrowstyle="->", color="black", lw=0.7, shrinkA=1, shrinkB=1
            ),
        )

    box(
        0.02, 0.68, 0.25, "Build the interaction graph\nStore layer messages m(r)", blue
    )
    box(0.02, 0.265, 0.25, "Encode history H(r)\nStore full and proxy codes", blue)
    box(
        0.329,
        0.68,
        0.262,
        "Update the node state with m(r),\nspeed and acceleration",
        teal,
    )
    box(
        0.329,
        0.265,
        0.262,
        "Correct the full history code\nwith the change in proxy output",
        teal,
    )
    box(0.66, 0.47, 0.132, "Decoder and\ngoal force", gray)
    box(0.845, 0.47, 0.135, "Integrate and\nstore history", gray)
    for y in [0.265, 0.68]:
        arrow(0.27, y, 0.329, y)
        arrow(0.591, y, 0.66, 0.47)
    arrow(0.792, 0.47, 0.845, 0.47)
    save(fig, "S04_method_v10")
    r = audit(["confirm", "extra", "tangent", "fixed12"])
    grid(
        [
            ("features", orange, "s", "Block cache"),
            ("joint", teal, "o", "Message cache and history correction"),
        ],
        "S05_tradeoff_v10",
        True,
    )
    for fixed in [False, True]:
        data = (
            {**r["confirm"], **r["extra"]}
            if not fixed
            else {
                k: {**v, "joint": v["response_12"]}
                for k, v in {**r["tangent"], **r["fixed12"]}.items()
            }
        )
        y = np.arange(len(data))
        fig = canvas(96)
        a = fig.add_axes([0.127, 0.126, 0.41, 0.77])
        b = fig.add_axes([0.637, 0.126, 0.336, 0.77])
        panel(fig, 0.013, "a", 0.91)
        panel(fig, 0.565, "b", 0.91)
        for j, t in enumerate(data.values()):
            a.plot(
                [t[k]["drift"] * 100 for k in ["features_4", "joint"]],
                [j, j],
                lw=0.72,
                c=light,
            )
            v = t["features_4"]["ms"] / t["joint"]["ms"]
            z = np.array(t["features_4"]["runs"]) / np.array(t["joint"]["runs"])
            b.hlines(j, z.min(), z.max(), lw=0.8, color=gray)
            b.scatter(v, j, color=teal if v > 1 else orange, s=12)
        for k, c, m, l in [
            ("features_4", orange, "s", "Block cache, 4 frames"),
            (
                "joint",
                teal,
                "o",
                "Node response, 12 frames"
                if fixed
                else "Message cache and history correction",
            ),
        ]:
            a.scatter(
                [v[k]["drift"] * 100 for v in data.values()],
                y,
                marker=m,
                label=l,
                s=11,
                c=c,
                zorder=3,
            )
        for ax in [a, b]:
            ax.set_ylim(len(y) - 0.5, -0.5)
        a.set_yticks(y, [v.upper().replace("_", " ") for v in data])
        b.axvline(1, c=gray, ls="--", lw=0.6)
        b.set_yticks(y, [])
        a.set_xlabel("Mean trajectory deviation (cm)")
        b.set_xlabel("Speedup relative to block caching (×)")
        key(fig, a, 2, 0.997)
        save(fig, "S07_clips_v11" if fixed else "S06_clips_v10")
    s = json.loads((BASE / "v12/sensitivity.json").read_text())
    fig = canvas(60)
    a = fig.add_axes([0.135, 0.20, 0.297, 0.642])
    b = fig.add_axes([0.65, 0.20, 0.324, 0.642])
    panel(fig, 0.01, "a")
    panel(fig, 0.50, "b")
    a.set_title("Neighbour changes at fixed degree", loc="left")
    b.set_title("Spatial approximation with full history", loc="left")
    hbars(
        a,
        ["Self only", "Self and degree", "Current neighbours"],
        s["turn"]["swap"]["means"],
        [gray, blue, teal],
        ".5f",
        1.29,
    )
    a.set_xlabel("Mean feature error (L2 norm)")
    vals = s["structure"]["mean_cm"]
    hbars(
        b,
        [
            "Global affine",
            "Degree-specific bias",
            "Degree-specific slope",
            "Isolated node + edge term",
            "Degree-specific bias and slope",
        ],
        [10 * vals[k] for k in ["affine", "bias", "slope", "interaction", "retain"]],
        [gray, gray, blue, blue, teal],
        ".3f",
        1.24,
    )
    b.set_xlabel("Mean trajectory deviation (mm)")
    save(fig, "S08_structure_v12")
    known = {
        d: json.loads((BASE / f"v12/main/{d}_0_0.json").read_bytes())["meta"]
        for d in NAMES
    }
    s = aggregate("free", known)["mean"]
    dev = aggregate("dev", known)["mean"]
    fig = canvas(63)
    a = fig.add_axes([0.15, 0.185, 0.30, 0.67])
    b = fig.add_axes([0.695, 0.185, 0.28, 0.67])
    panel(fig, 0.01, "a")
    panel(fig, 0.50, "b")
    a.set_title("Full history at every frame", loc="left")
    b.set_title("History proxy", loc="left")
    hbars(
        a,
        [
            "First order",
            "Covariance only",
            "Mean curvature only",
            "Curvature and variance",
            "Full second order",
        ],
        [
            dev[k]["mm"]
            for k in [
                "retain_12",
                "spread_12",
                "curvature_12",
                "variance_12",
                "quad_12",
            ]
        ],
        [gray, light, light, light, teal],
        ".4f",
        1.27,
    )
    a.set_xlabel("Mean trajectory deviation (mm)")
    for i, (k, label, c, m) in enumerate(
        [
            ("free_24", "Second order, 24", orange, "^"),
            ("freefirst_12", "First order, 12", blue, "o"),
            ("free_12", "Second order, 12", teal, "s"),
            ("free_8", "Second order, 8", purple, "D"),
            ("retain_12", "Corrected first order, 12", gray, "v"),
        ]
    ):
        b.plot(s[k]["ms"], s[k]["mm"], c=c, marker=m, ls="none", label=label)
    b.set(xlabel="Rollout time (ms)", ylabel="Mean trajectory deviation (mm)")
    b.margins(0.12, 0.16)
    b.legend(loc="center right", bbox_to_anchor=(-0.22, 0.5), handlelength=1)
    save(fig, "S09_approximation_v14")


if args.only in ("archive", "all"):
    archive_figures()


def transfer_figures():
    from collections import defaultdict
    from statistics import mean, median

    raw = list(
        csv.DictReader((BASE / "v16/samples.csv").open(newline="", encoding="utf8"))
    )

    def metric(task, ds, k, v="seconds"):
        by_seed = defaultdict(list)
        for r in raw:
            if (r["study"], r["dataset"], r["method"]) == (task, ds, k):
                by_seed[int(r["seed"])].append(float(r[v]))
        assert len(by_seed) == 5
        return np.array([mean(by_seed[x]) for x in sorted(by_seed)])

    def dots(a, i, v, c, m):
        a.scatter(
            i + np.linspace(-0.119, 0.119, len(v)),
            v,
            marker=m,
            c=c,
            s=17,
            edgecolor="white",
            linewidth=0.42,
            zorder=3,
        )
        a.plot([i - 0.205, i + 0.205], [median(v)] * 2, color="black", lw=1, zorder=4)

    fig = canvas(61)
    for j, (study, k, title, col, mark) in enumerate(
        [
            ("sp", "gather", "SPDiff on GPU", blue, "o"),
            ("tec", "active", "TEC-RL on CPU", teal, "D"),
        ]
    ):
        ax = fig.add_axes([0.093 + 0.484 * j, 0.185, 0.38, 0.66])
        panel(fig, 0.011 + 0.485 * j, "ab"[j])
        ax.set_title(title, loc="left")
        for i, ds in enumerate(["gc", "ucy"]):
            dots(
                ax,
                i,
                100 * (1 - metric(study, ds, k) / metric(study, ds, "dense")),
                col,
                mark,
            )
        ax.set(
            xlim=(-0.43, 1.43),
            xticks=[0, 1],
            xticklabels=["GC", "UCY"],
            ylabel="Reduction in rollout time (%)",
        )
        ax.axhline(0, ls="--", lw=0.6, c=gray)
    save(fig, "06_transfer")
    fig = canvas(66)
    a = fig.add_axes([0.083, 0.192, 0.365, 0.66])
    b = fig.add_axes([0.584, 0.192, 0.383, 0.66])
    panel(fig, 0.01, "a")
    panel(fig, 0.485, "b")
    a.set_title("Additional savings from history reuse", loc="left")
    b.set_title("History correction every eight frames", loc="left")
    for j, (ds, c, m) in enumerate([("gc", blue, "o"), ("ucy", orange, "^")]):
        dots(
            a,
            j,
            100 * (1 - metric("h8", ds, "history8") / metric("h8", ds, "gather")),
            c,
            m,
        )
        b.scatter(
            np.arange(911, 916) + (-0.08 if j == 0 else 0.08),
            metric("h8", ds, "history8", "mean_m"),
            c=c,
            marker=m,
            label=ds.upper(),
            s=16,
        )
    a.axhline(0, ls="--", lw=0.6, c=gray)
    a.set(
        xlim=(-0.43, 1.43),
        xticks=[0, 1],
        xticklabels=["GC", "UCY"],
        ylabel="Reduction in rollout time (%)",
    )
    b.set_yscale("log")
    b.set(
        xticks=range(911, 916),
        xlim=(910.55, 915.45),
        xlabel="Paired random seed",
        ylabel="Mean trajectory deviation (m)",
    )
    b.legend(ncol=2, loc="center left", bbox_to_anchor=(0.025,0.30), handlelength=1)
    save(fig, "07_history")


if args.only in ("transfer", "all"):
    transfer_figures()
