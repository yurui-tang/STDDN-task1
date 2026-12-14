"""Draw the original risk-budget comparison from the two independent reruns."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from verify_v7 import SCENES, read, seconds, ROOT

fonts = {f.name for f in font_manager.fontManager.ttflist}
font = next(
    n
    for n in ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC"]
    if n in fonts
)
ink = "#18324a"
muted = "#53697d"
teal = "#007d74"
rust = "#ba4e2f"
plt.rcParams.update(
    {
        "font.family": font,
        "font.size": 10,
        "axes.unicode_minus": False,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": muted,
    }
)
fig, axs = plt.subplots(1, 3, figsize=(11.6, 4.2))
fig.subplots_adjust(left=0.092, right=0.978, bottom=0.235, top=0.705, wspace=0.32)
fig.text(
    0.027,
    0.895,
    "沿用原风险预算周期，历史补偿的收益因场景而异",
    fontsize=16,
    weight="bold",
)
fig.text(
    0.027,
    0.813,
    "STDDN   /   只在入场时注入观测   /   两个独立进程，每种缓存方案各测 8 次   /   数值为补偿后减去补偿前",
    color=muted,
    fontsize=10,
)
rows = []
for d in SCENES:
    jobs = [read(d, f"risk_{i}") for i in (0, 2)]
    m = jobs[0]["metrics"]
    rows.append(
        [100 * (seconds(jobs, "center") / seconds(jobs, "fast") - 1)]
        + [100 * (m["center"][k] - m["fast"][k]) for k in ("drift", "mae")]
    )
for j, (ax, title, limits, ticks) in enumerate(
    zip(
        axs,
        ["仿真时间变化  (%)", "与逐帧重算的偏移变化  (cm)", "真实轨迹 MAE 变化  (cm)"],
        [(-0.55, 3.1), (-3.25, 1.4), (-4.6, 1.8)],
        [[0, 1, 2, 3], [-3, -2, -1, 0, 1], [-4, -3, -2, -1, 0, 1]],
    )
):
    ax.set_title(title, loc="left", pad=10, fontsize=11, weight="bold", color=ink)
    ax.set_xlim(limits)
    ax.set_ylim(-0.6, 3.6)
    ax.set_xticks(ticks)
    ax.set_yticks([])
    ax.tick_params(length=0, pad=6, labelsize=9)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axvline(0, c=muted, lw=1)
    for i, d in enumerate(SCENES):
        y = 3 - i
        if not j:
            ax.text(
                -0.06,
                y,
                d.upper(),
                va="center",
                ha="right",
                weight="bold",
                transform=ax.get_yaxis_transform(),
            )
        v = rows[i][j]
        color = teal if v < 0 else rust
        ax.barh(y, v, height=0.44, color=color)
        ax.annotate(
            f"{v:+.2f}",
            (v, y),
            xytext=((4 if v >= 0 else -4), 0),
            textcoords="offset points",
            va="center",
            ha="left" if v >= 0 else "right",
            color=color,
            fontsize=9.5,
        )
fig.text(
    0.027,
    0.055,
    "负值表示耗时或误差下降。偏移衡量对原模型的保真度，MAE 衡量与真实位置的距离。",
    fontsize=9.5,
    color=muted,
)
fig.savefig(ROOT / "docs" / "risk_v7.png", dpi=160)
