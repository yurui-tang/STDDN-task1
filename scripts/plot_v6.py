"""Generate static research figures directly from the archived measurements."""

import json
from pathlib import Path
from statistics import median
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1] / "docs"
SCENES = ["GC", "UCY", "ETH", "HOTEL"]
font = next(
    (
        name
        for name in ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC"]
        if name in {f.name for f in font_manager.fontManager.ttflist}
    ),
    None,
)
if font is None:
    raise RuntimeError("Install a CJK font for Chinese figures")
plt.rcParams.update(
    {
        "font.family": font,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "text.color": "#193650",
        "axes.labelcolor": "#193650",
        "ytick.color": "#3a546c",
        "xtick.color": "#3a546c",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def get(d, job):
    return json.loads(
        (ROOT / "measured_results" / "v6" / f"{d.lower()}_{job}.json").read_text(
            encoding="utf-8"
        )
    )


def training():
    fig, ax = plt.subplots(figsize=(10, 5))
    t = np.array(
        [
            [
                sum(
                    row["methods"][k]["seconds"]
                    for row in get(d, "sequence")["samples"][1:]
                )
                for d in SCENES
            ]
            for k in ["original", "direct", "grid"]
        ]
    )
    for i, (name, c) in enumerate(
        [
            ("原版", "#a4b8cc"),
            ("仅优化朝向", "#4774ac"),
            ("朝向优化与网格复用", "#007f75"),
        ]
    ):
        y = np.arange(4) + (i - 1) * 0.23
        ax.barh(y, t[i], 0.19, color=c, label=name)
        for j, v in enumerate(t[i]):
            label = f"{v:.2f} 秒" + (f"    {t[0, j] / v:.2f}×" if i == 2 else "")
            ax.text(
                v + 0.13,
                y[j],
                label,
                ha="left",
                va="center",
                color=c if i == 2 else "#304b64",
                fontsize=9,
                weight="bold" if i == 2 else "normal",
            )
    ax.set_yticks(range(4), SCENES, weight="bold")
    ax.set_xlim(0, 11.3)
    ax.invert_yaxis()
    ax.grid(axis="x", color="#e6ecf0")
    ax.set_xticks(np.arange(0, 11, 2))
    ax.legend(
        ncol=3, loc="upper right", bbox_to_anchor=(1, 1.123), frameon=False, fontsize=9
    )
    fig.text(0.025, 0.94, "STDDN 连续 10 次联合训练更新", weight="bold", fontsize=15)
    fig.text(
        0.026,
        0.026,
        "RTX 3090   /   每批 2 段，每段 10 帧   /   包含前向、反向与优化器更新，不含数据加载与验证。",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.1, right=0.97, bottom=0.115, top=0.84)
    fig.savefig(ROOT / "training_v6.png", dpi=170)
    plt.close(fig)


def tradeoff():
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.7))
    for ax, d in zip(axes.flat, SCENES):
        report = get(d, "tradeoff")
        for i, (prefix, label, c, marker) in enumerate(
            [
                ("fixed", "整体固定刷新", "#486ba2", "o"),
                ("graph", "个人历史独立刷新", "#db682e", "D"),
            ]
        ):
            times = []
            for k in report["meta"]["settings"]["methods"]:
                if not k.startswith(prefix):
                    continue
                t = median(
                    r["seconds"]
                    for r in report["samples"]
                    if r["method"] == k and r["round"] >= 0
                )
                times.append(
                    (t, 100 * report["comparisons"][k + "__teacher_distance"]["mean"])
                )
            x, y = zip(*sorted(times))
            ax.scatter(
                x,
                y,
                s=48,
                color=c,
                marker=marker,
                edgecolors="white",
                linewidth=0.65,
                label=label,
                zorder=3,
            )
            if i == 0:
                ax.plot(x, y, lw=0.85, color=c, alpha=0.4, zorder=2)
        ax.set_title(d, loc="left", weight="bold", fontsize=12)
        ax.grid(color="#e6ecf0", lw=0.8)
        ax.set_ylim(bottom=0)
        ax.margins(x=0.08, y=0.15)
    fig.text(0.04, 0.943, "STDDN 的仿真耗时与轨迹偏移", weight="bold", fontsize=15)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.983),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.018, 0.52, "相对每帧重算的平均位置偏移（厘米）", rotation=90, va="center"
    )
    fig.text(0.53, 0.073, "完整仿真耗时（秒）", ha="center")
    fig.text(
        0.04,
        0.024,
        "各场景独立坐标轴。越靠左下，耗时越短、与逐帧重算越接近。每种方法预热 1 轮，取 3 轮中位数。",
        fontsize=9,
    )
    fig.subplots_adjust(
        left=0.098, right=0.97, bottom=0.16, top=0.85, hspace=0.42, wspace=0.22
    )
    fig.savefig(ROOT / "tradeoff_v6.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    training()
    tradeoff()
