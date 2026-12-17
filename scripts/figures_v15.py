"""Generate the report figures from archived measurements. Pass --trace to add GC trajectory."""

import json
import argparse
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

root = Path(__file__).resolve().parents[1]
a = argparse.ArgumentParser()
a.add_argument("--base", type=Path, default=root / "docs/measured_results/v15")
a.add_argument("--out", type=Path, default=root / "docs/figures/v15")
a.add_argument("--trace", type=Path)
a = a.parse_args()
a.out.mkdir(exist_ok=True, parents=True)
s = json.loads((a.base / "summary.json").read_text())
g = s["groups"]
t = s["timing"]
plt.rcParams.update(
    {
        "font.family": ["Microsoft YaHei", "DejaVu Sans"],
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#1e3343",
        "axes.unicode_minus": False,
        "axes.edgecolor": "#acbac4",
        "axes.linewidth": 0.7,
        "xtick.color": "#36495a",
        "ytick.color": "#36495a",
        "pdf.fonttype": 42,
    }
)
blue = "#275288"
mint = "#00816f"
gold = "#c56a25"
slate = "#66798c"
red = "#b94043"


def finish(name):
    for ext in ["png", "pdf"]:
        plt.savefig(
            a.out / (name + "." + ext),
            dpi=280,
            bbox_inches="tight",
            pad_inches=0.09,
            facecolor="white",
        )
    plt.close()


def axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe7ef", linewidth=0.7)
    ax.tick_params(length=2)


if a.trace:
    arr = np.load(a.trace)
    p = arr["live"]
    fig, ax = plt.subplots(figsize=(8.55, 3.0))
    axis(ax)
    for k, n, c in [
        ("free_12", "二阶近似", red),
        ("retain_12", "一阶定期校正", blue),
        ("guard_12", "两跳补算", mint),
    ]:
        d = np.linalg.norm((arr[k] - p)[:, 76], axis=-1) * 1000
        ax.plot(np.where(arr["valid"][:, 76], d, np.nan), lw=2.1, color=c, label=n)
    ax.axvline(469, color=slate, ls="--", lw=1)
    ax.set(xlim=(452, 541), ylim=(0, 77), ylabel="位置偏移（毫米）", xlabel="仿真帧号")
    ax.text(470.5, 53, "第 469 帧接触异常邻居", fontsize=10)
    ax.legend(ncol=3, loc="upper left", fontsize=10, frameon=False)
    finish("gc2040")
if "bridge" in t:
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    axis(ax)
    keys = ["live", "old", "retain_12", "free_12", "dual_12", "both_12", "both_8"]
    names = [
        "逐帧完整",
        "原风险预算",
        "一阶校正 12",
        "二阶近似 12",
        "两跳加障碍物 12",
        "完整空间 12",
        "完整空间 8",
    ]
    colors = [slate, slate, blue, gold, gold, mint, mint]
    d = t["bridge"]
    ys = np.arange(len(keys))
    ax.barh(ys, [d[k]["ms"] for k in keys], color=colors, height=0.58)
    ax.set_yticks(ys, names)
    ax.set_xlim(0, max(v["ms"] for v in d.values()) * 1.16)
    ax.invert_yaxis()
    ax.set_xlabel("单段仿真耗时（毫秒，四场景等权）")
    ax.grid(False)
    ax.grid(axis="x", color="#edf1f5")
    for i, k in enumerate(keys):
        ax.text(d[k]["ms"] + 8, i, f"{d[k]['ms']:.1f}", va="center")
    finish("latency")
if s["scale"]:
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 3.2), sharey=True)
    for ax, ds in zip(axes, ["gc", "ucy"]):
        rows = sorted(
            [
                r
                for r in s["scale"]
                if r["dataset"] == ds and r["pattern"] == "fixed_density"
            ],
            key=lambda x: x["n"],
        )
        axis(ax)
        for k, c, lbl, m in [
            ("torch_shared", slate, "原网络共用搜索", "o"),
            ("guard", gold, "两跳补算", "^"),
            ("fused", mint, "完整行人内核", "D"),
            ("search", blue, "仅邻居搜索", "s"),
        ]:
            ax.plot(
                [r["n"] for r in rows],
                [r[k] for r in rows],
                marker=m,
                lw=1.8,
                ms=4,
                label=lbl,
                color=c,
            )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_yticks([15,30,60,100,200,400])
        ax.set_xticks([128, 256, 512, 1024, 2048])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.set_title(
            ds.upper() + "，宽度 " + ("8" if ds == "gc" else "16"), fontsize=11
        )
        ax.set_xlabel("同时在场人数")
    axes[0].set_ylabel("每帧微秒，对数坐标")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=4,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.23),
        fontsize=10,
    )
    finish("scaling")
if "mix34" in g:
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    axis(ax)
    xx = np.arange(4)
    width = 0.19
    for j, (k, c, n) in enumerate(
        [
            ("retain_12", blue, "一阶校正 12"),
            ("free_12", gold, "二阶近似 12"),
            ("both_12", slate, "完整空间 12"),
            ("both_8", mint, "完整空间 8"),
        ]
    ):
        values = [
            g[q][k if q != "new" else k.replace("both", "fused")]["mm"]
            for q in ["mix22", "mix21", "new", "mix34"]
        ]
        bar = ax.bar(xx + (j - 1.5) * width, values, width * 0.92, label=n, color=c)
        ax.bar_label(bar, fmt="%.2f", padding=2, fontsize=8)
    ax.set_xticks(xx, ["原 22 段", "去掉 GC 2040", "新增 12 段", "全部 34 段"])
    ax.set_ylabel("片段平均偏移（毫米）")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.legend(
        frameon=False,
        ncol=4,
        fontsize=10,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.17),
    )
    finish("fidelity")
