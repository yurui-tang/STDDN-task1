"""Draw the two controlled comparisons from archived measurements."""

from pathlib import Path
from verify_v14 import BASE, NAMES, aggregate
import json
import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt

font = next(
    x
    for x in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC")
    if x in {f.name for f in font_manager.fontManager.ttflist}
)
ink = "#162e45"
accent = "#00776c"
muted = "#4c6076"
gold = "#b4521f"
plt.rcParams.update(
    {
        "font.family": font,
        "axes.unicode_minus": False,
        "font.size": 10,
        "text.color": ink,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.labelcolor": muted,
    }
)
known = {
    d: json.loads((BASE.parent / f"v12/main/{d}_0_0.json").read_bytes())["meta"]
    for d in NAMES
}
s = aggregate("free", known)["mean"]
dev = aggregate("dev", known)["mean"]
fig, (ax, bx) = plt.subplots(
    1, 2, figsize=(12.8, 5.35), gridspec_kw={"width_ratios": [1, 1.18]}
)
fig.subplots_adjust(left=0.135, right=0.974, top=0.74, bottom=0.22, wspace=0.32)
fig.text(
    0.035,
    0.91,
    "STDDN   |   交互近似的精度与整段仿真的计算代价",
    fontsize=17,
    weight="bold",
)
fig.text(
    0.035,
    0.84,
    "四个主场景等权平均   /   偏移相对于原网络逐帧重算的轨迹   /   数值越低越好",
    color=muted,
    fontsize=11,
)
for a in (ax, bx):
    a.spines[:].set_visible(False)
    a.tick_params(length=0, pad=6)
    a.set_axisbelow(True)
ax.grid(axis="x", color="#e1e7ed")
bx.grid(color="#e1e7ed")
ax.set_title(
    "A    只改变空间近似，原 LSTM 逐帧运行",
    loc="left",
    fontsize=11,
    pad=12,
    weight="bold",
)
labels = ["V12 一阶", "仅加协方差", "仅加均值曲率", "均值曲率与方差", "完整二阶"]
for i, k in enumerate(
    ["retain_12", "spread_12", "curvature_12", "variance_12", "quad_12"]
):
    v = dev[k]["mm"]
    ax.barh(
        4 - i, v, color=accent if i == 4 else ink if i == 0 else "#96aabe", height=0.53
    )
    ax.text(v + 0.002, 4 - i, f"{v:.4f}", va="center", color=ink)
ax.set_yticks(range(5), labels[::-1])
ax.set_xlim(0, 0.117)
ax.set_xlabel("平均轨迹偏移（毫米）", labelpad=8)
bx.set_title(
    "B    完整路径，沿用历史代理", loc="left", fontsize=11, pad=12, weight="bold"
)
for k, label, dx, dy, c in [
    ("free_24", "免刷新 / 24 帧", 9, -2, gold),
    ("freefirst_12", "一阶免刷新 / 12 帧", 10, 9, muted),
    ("free_12", "二阶免刷新 / 12 帧", 10, -7, accent),
    ("free_8", "免刷新 / 8 帧", -43, 13, accent),
    ("retain_12", "V12 / 12 帧", -55, 13, ink),
]:
    x = s[k]["ms"]
    y = s[k]["mm"]
    bx.scatter(x, y, color=c, s=56, zorder=3)
    bx.annotate(
        label,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        color=c,
        fontsize=9.7,
    )
bx.set_xlim(274, 338)
bx.set_ylim(0.96, 2.56)
bx.set_xlabel("每段耗时（毫秒）", labelpad=8)
bx.set_ylabel("平均轨迹偏移（毫米）", labelpad=8)
fig.text(
    0.035,
    0.066,
    "免刷新指仿真时跳过空间图网络，帧数标注历史编码校正间隔。右图取每场景 5 个独立进程的计时中位数。",
    fontsize=10,
    color=muted,
)
fig.savefig(
    Path(__file__).resolve().parents[1] / "docs/figures/v14_evidence.png",
    dpi=132,
    facecolor="white",
)
