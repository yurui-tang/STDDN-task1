"""Recreate the paper figures from archived benchmark records."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
import numpy as np
from verify_v10 import audit, ROOT, PERIOD

font = next(
    (
        n
        for n in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC")
        if n in {f.name for f in font_manager.fontManager.ttflist}
    ),
    "DejaVu Sans",
)
ink = "#173751"
teal = "#007865"
orange = "#BB4D1D"
blue = "#305B9C"
gray = "#61758A"
plt.rcParams.update(
    {
        "font.family": font,
        "axes.unicode_minus": False,
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": gray,
        "ytick.color": gray,
        "axes.edgecolor": "#b4c3cf",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "svg.fonttype": "path",
        "svg.hashsalt": "stddn-v10",
    }
)
DIR = ROOT / "docs/figures"
DIR.mkdir(exist_ok=True)


def save(f, name):
    f.savefig(DIR / (name + ".png"), dpi=180, facecolor="white")
    f.savefig(DIR / (name + ".svg"), metadata={"Date": None})
    svg = DIR / (name + ".svg")
    svg.write_bytes(b"\n".join(z.rstrip() for z in svg.read_bytes().splitlines()) + b"\n")
    plt.close(f)


def method():
    f, ax = plt.subplots(figsize=(11.5, 4.55))
    f.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 12), ylim=(0, 5))
    ax.axis("off")

    def box(x, y, w, h, c, txt):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.018,rounding_size=.07",
                linewidth=1.2,
                edgecolor=c,
                facecolor=c + "0A",
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            txt,
            ha="center",
            va="center",
            fontsize=10.5,
            linespacing=1.65,
            color=c,
        )

    def arrow(x, y, X, Y, c=gray):
        ax.annotate(
            "",
            xy=(X, Y),
            xytext=(x, y),
            arrowprops=dict(
                arrowstyle="-|>",
                lw=1.35,
                color=c,
                mutation_scale=11,
                shrinkA=1,
                shrinkB=1,
            ),
        )

    ax.text(
        0.25, 4.59, "交互消息低频重算，行人自身状态逐帧更新", fontsize=16, weight="bold"
    )
    ax.text(0.25, 4.17, "完整刷新帧  r", fontsize=11, color=orange, weight="bold")
    ax.text(3.56, 4.17, "复用帧  t", fontsize=11, color=teal, weight="bold")
    box(0.26, 2.48, 2.6, 1.23, orange, "邻居与障碍物构图\n保存每层聚合消息 m(r)")
    box(0.26, 0.61, 2.6, 1.23, orange, "历史窗口 H(r)\n保存精确值与轻量值")
    box(3.55, 2.48, 3.65, 1.23, teal, "当前速度、加速度大小\n用 m(r) 逐层更新当前节点")
    box(3.55, 0.61, 3.65, 1.23, teal, "当前历史窗口 H(t)\n锚点精确值 + 轻量编码变化量")
    arrow(2.87, 3.09, 3.54, 3.09, orange)
    arrow(2.87, 1.23, 3.54, 1.23, orange)
    box(7.96, 1.56, 1.63, 1.22, blue, "原解码器\n当前目标力")
    arrow(7.22, 3.09, 7.96, 2.54, teal)
    arrow(7.22, 1.23, 7.96, 1.8, teal)
    box(10.11, 1.56, 1.59, 1.22, ink, "积分推进\n写入历史")
    arrow(9.6, 2.17, 10.11, 2.17, blue)
    ax.plot([10.91, 10.91, 5.36], [2.8, 3.97, 3.97], color=gray, lw=1.1)
    arrow(5.36, 3.97, 5.36, 3.72)
    ax.text(9.22, 4.08, "下一步状态", ha="center", color=gray)
    ax.text(
        0.25,
        0.16,
        "刷新帧使用原模型的完整输出。复用帧只读取当前及过去的模拟状态，补偿计算不依赖下一次刷新时刻。",
        fontsize=9.5,
        color=gray,
    )
    save(f, "v10_method")


def curve(res):
    f, axs = plt.subplots(2, 2, figsize=(10.5, 7.25))
    f.subplots_adjust(0.10, 0.125, 0.97, 0.83, wspace=0.20, hspace=0.40)
    f.text(0.05, 0.941, "STDDN 的耗时与轨迹偏移", fontsize=16, weight="bold")
    f.text(
        0.05,
        0.889,
        "横轴为整段仿真耗时，纵轴为对逐帧模型的平均偏移。两项均越小越好。",
        color=gray,
    )
    for ax, (d, a) in zip(axs.flat, res.items()):
        ax.set_yscale("log")
        ax.set_title(d.upper(), loc="left", weight="bold", color=ink, fontsize=11)
        ax.grid(axis="y", which="major", lw=0.7, alpha=0.3)
        ax.grid(axis="y", which="minor", lw=0.4, alpha=0.18)
        for key, lab, c, m in [
            ("features", "整块缓存", orange, "s"),
            ("joint", "消息缓存 + 历史补偿", teal, "o"),
        ]:
            periods = sorted({4, 8, 12, 24, PERIOD[d]})
            vv = [a[key if i == PERIOD[d] else f"{key}_{i}"] for i in periods]
            x = np.array([r["ms"] for r in vv])
            y = np.array([r["drift"] * 100 for r in vv])
            ax.plot(x, y, color=c, lw=1.5, marker=m, ms=5, label=lab)
            for xi, yi, i in zip(x, y, periods):
                ax.annotate(
                    str(i),
                    (xi, yi),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color=c,
                )
        ax.margins(x=0.10, y=0.22)
        ax.set_xlabel("耗时（毫秒）", fontsize=9)
        if ax in axs[:, 0]:
            ax.set_ylabel("平均偏移（厘米，对数轴）", fontsize=9)
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda x, i: f"{x:g}")
        )
    f.legend(
        *axs[0, 0].get_legend_handles_labels(),
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.965, 0.979),
        ncol=2,
    )
    f.text(
        0.05,
        0.027,
        "数字为完整刷新周期（帧）。各点取 3 个独立进程的中位耗时，含 CUDA Graph 捕获。观测窗协议，RTX 3090。",
        fontsize=9,
        color=gray,
    )
    save(f, "v10_tradeoff")


def perclip(r, uniform=False):
    if not uniform:
        a = {**r["confirm"], **r["extra"]}
    else:
        a = {
            k: {**v, "joint": v["response_12"]}
            for k, v in {**r["tangent"], **r["fixed12"]}.items()
        }
    labels = [k.replace("_", " ").upper() for k in a]
    y = np.arange(len(a))
    f, axs = plt.subplots(1, 2, figsize=(11, 6.5), sharey=True)
    f.subplots_adjust(0.145, 0.113, 0.968, 0.814, wspace=0.105)
    f.text(
        0.055,
        0.937,
        "统一每 12 帧刷新时的配对比较" if uniform else "14 段录像的配对比较",
        fontsize=16,
        weight="bold",
    )
    f.text(
        0.055, 0.886, "对照均为每四帧整块重算。右图大于 1 表示新方法更快。", color=gray
    )
    ax = axs[0]
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_title("相对逐帧重算的偏移（厘米）", loc="left", fontsize=10.5, color=ink)
    for i, d in enumerate(a.values()):
        ax.plot(
            [d[k]["drift"] * 100 for k in ("features_4", "joint")],
            [i, i],
            color="#bec9ce",
            lw=1.8,
        )
    for k, l, m, c in [
        ("features_4", "每四帧整块重算", "s", orange),
        (
            "joint",
            "每 12 帧刷新节点响应" if uniform else "原周期消息缓存与历史补偿",
            "o",
            teal,
        ),
    ]:
        ax.scatter(
            [v[k]["drift"] * 100 for v in a.values()],
            y,
            s=32,
            marker=m,
            label=l,
            color=c,
            zorder=3,
        )
    ax.set_xlim(0, 1.52)
    ax.grid(axis="x", alpha=0.2)
    f.legend(
        *ax.get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.97, 0.98),
        frameon=False,
        ncol=2,
    )
    ax = axs[1]
    ax.axvline(1, color=gray, lw=1, ls="--")
    ax.set_title("对照耗时 / 新方法耗时", loc="left", fontsize=10.5, color=ink)
    for i, d in enumerate(a.values()):
        ratio = d["features_4"]["ms"] / d["joint"]["ms"]
        points = np.array(d["features_4"]["runs"]) / np.array(d["joint"]["runs"])
        ax.hlines(i, points.min(), points.max(), color=gray)
        ax.scatter(ratio, i, color=teal if ratio > 1 else orange, zorder=3, s=30)
        ax.text(
            max(ratio, points.max()) + 0.017, i, f"{ratio:.2f}", fontsize=9, va="center"
        )
    ax.set_xlim(0.87, 1.59)
    ax.tick_params(left=False)
    ax.grid(axis="x", alpha=0.2)
    f.text(
        0.055,
        0.03,
        "右图圆点为中位耗时之比，线段为三个进程内配对比值的范围。10 段来自 GC，不能视为 14 个独立场景。",
        fontsize=9,
        color=gray,
    )
    save(f, "v11_clips" if uniform else "v10_clips")


if __name__ == "__main__":
    result = audit(["confirm", "extra"])
    method()
    curve(result["confirm"])
    perclip(result)
    perclip(audit(["tangent", "fixed12"]), True)
