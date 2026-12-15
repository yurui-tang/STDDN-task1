"""Compact evidence plot, with labels tied to their own evaluation protocols."""
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

root = Path(__file__).resolve().parents[1] / "docs"
base = root / "measured_results/v12"
s = json.loads((base / "sensitivity.json").read_bytes())
p = json.loads((base / "summary.json").read_bytes())
ink = "#14354A"
muted = "#4C6472"
teal = "#007B70"
colors = ["#8598AE", "#BF772D", teal]
font = next(
    (
        f
        for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC")
        if f in {v.name for v in font_manager.fontManager.ttflist}
    ),
    None,
)
if not font:
    raise RuntimeError("Install a Chinese font to rebuild the Chinese version")
plt.rcParams.update(
    {
        "font.family": font,
        "axes.unicode_minus": False,
        "font.size": 11,
        "text.color": ink,
        "ytick.color": ink,
        "xtick.color": muted,
    }
)
fig, axs = plt.subplots(1, 2, figsize=(12.6, 5.25))
fig.subplots_adjust(left=0.133, right=0.976, top=0.685, bottom=0.17, wspace=0.62)
fig.text(0.03, 0.895, "等速转向时，邻居仍会改变", fontsize=22, weight="bold")
fig.text(
    0.03, 0.805, "左图隔离一次转向的影响。右图让原 LSTM 逐帧计算，单独检验空间近似。两图越小越好。", color=muted, fontsize=12
)


def draw(ax, title, names, vals, palette, unit, fmt):
    ax.set_title(title, loc="left", pad=13, fontsize=13, fontweight="bold", color=ink)
    ax.barh(range(len(names)), vals, color=palette, height=0.56)
    ax.set_yticks(range(len(names)), labels=names)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.31)
    for i, v in enumerate(vals):
        ax.text(
            v + 0.025 * max(vals),
            i,
            format(v, fmt),
            va="center",
            color=palette[i] if i == len(names) - 1 else ink,
            fontweight="bold" if i == len(names) - 1 else "normal",
        )
    ax.tick_params(axis="both", length=0, labelsize=10)
    ax.tick_params(axis="y", pad=9)
    ax.set_xticks([])
    ax.set_xlabel(unit, labelpad=10, color=muted, fontsize=10)
    for sp in ax.spines.values():
        sp.set_visible(False)


draw(
    axs[0],
    "A    人数相同、邻居换人  ·  316 次",
    ["V11 自身状态", "只更新人数和自身", "V12 实时邻域"],
    s["turn"]["swap"]["means"],
    colors,
    "交互特征变化的平均 L2 误差",
    ".5f",
)
vals = s["structure"]["mean_cm"]
draw(
    axs[1],
    "B    同一网络、同一刷新周期  ·  4 个场景",
    ["全局仿射", "按人数改变中心值", "按人数改变变化率", "孤立节点加边增量", "V12 两者都改变"],
    [10 * vals[k] for k in ("affine", "bias", "slope", "interaction", "retain")],
    [colors[0], colors[0], colors[1], colors[1], teal],
    "相对逐帧完整重算的平均轨迹偏移（毫米）",
    ".3f",
)
fig.text(
    0.03,
    0.036,
    "STDDN    /    右图固定每 12 帧刷新。轨迹偏移衡量对原模型的保真度，录像误差另列。",
    fontsize=9,
    color=muted,
)
fig.savefig(root / "figures/v12_evidence.png", dpi=145)
