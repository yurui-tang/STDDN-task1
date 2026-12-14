"""Build publication tables from the checked output, keeping full precision in summary.json."""

from verify_v10 import STORE, ROOT, read, PERIOD

r = read(STORE / "summary.json")
rows = []


def line(t=""):
    rows.append(t)


def table(cols, data):
    line()
    line("| " + " | ".join(cols.split()) + " |")
    line("|" + "---|" * len(cols.split()))
    for row in data:
        assert len(row) == len(cols.split()), (row, cols)
        line("| " + " | ".join(map(str, row)) + " |")
    line()


def fmt(x, w=3):
    return f"{x:.{w}f}"


def cm(x, k="drift"):
    return fmt(100 * x[k])


def ms(x):
    return fmt(x["ms"], 1)


def ratio(a, b):
    return fmt(a["ms"] / b["ms"], 2)


def tag(d):
    return d.upper().replace("_", " ")


a = {**r["confirm"], **r["extra"]}
line("# STDDN 和 SPDiff 实验附表")
line(
    "\nSTDDN 的距离单位为厘米，整段墙钟耗时单位为毫秒。每一行对应一段录像。GC 的数字为原片段起始秒。表格从 [未舍入的汇总值](measured_results/v10/summary.json) 自动生成。"
)
line("\n## 表 1　观测窗协议下的完整比较")
line(
    "\n每种方法独立预热，取三进程各自两次计时中位数的中位数。表内数值计算为逐步用时除以所提用时。"
)
table(
    "录像 周期 逐步耗时 整块耗时 每4帧耗时 所提耗时 加速倍数 整块偏移 每4帧偏移 所提偏移",
    [
        [
            tag(d),
            PERIOD[d.split("_")[0]],
            *[ms(v[k]) for k in ("live", "features", "features_4", "joint")],
            ratio(v["live"], v["joint"]),
            *[cm(v[k]) for k in ("features", "features_4", "joint")],
        ]
        for d, v in a.items()
    ],
)
line("## 表 2　与真实标签比较")
line(
    "\n从逐步参考到所提方法，覆盖变化为百分点。最后两列使用同一对照组所有方法的有效点交集，避免后处理补点影响。"
)
table(
    "录像 逐步MAE 整块MAE 所提MAE 逐步FDE 所提FDE 覆盖变化 整块共同偏移 所提共同偏移",
    [
        [
            tag(d),
            *[cm(v[k], "mae") for k in ("live", "features", "joint")],
            *[cm(v[k], "fde") for k in ("live", "joint")],
            fmt(100 * (v["joint"]["coverage"] - v["live"]["coverage"])),
            *[cm(v[k], "matched_drift") for k in ("features", "joint")],
        ]
        for d, v in a.items()
    ],
)
line("## 表 3　消融与不同训练种子")
line(
    "\n列出对逐步重算的偏移。单更新节点保留旧历史，单更新历史保留旧图表示。直接替代在复用帧使用轻量网络绝对输出。逐步历史使用原 LSTM。种子只改变小网络的训练。"
)
table(
    "场景 整块 单更新节点 单更新历史 直接替代 逐步历史 所提830 所提831 所提832",
    [
        [
            tag(d),
            *[
                cm(v[k])
                for k in (
                    "features",
                    "messages",
                    "temporal",
                    "direct",
                    "oracleh",
                    "joint",
                )
            ],
            *[cm(r["seeds"][d + "_" + s]["joint"]) for s in ("831", "832")],
        ]
        for d, v in r["confirm"].items()
    ],
)
line("## 表 4　近距离人对与覆盖")
line(
    "\n在同一场景所有比较方法均有预测且有有效标签的点上，按帧统计距离小于 0.5 米的无序行人对。误报与漏报以真实人对为准。不同实验组的共同点集合会变化，应在表内配对。"
)
table(
    "场景 方法 有效标签数 共同点数 覆盖率% 真阳性 误报 漏报",
    [
        [
            tag(d),
            k,
            z["n"],
            z["matched_n"],
            fmt(100 * z["coverage"]),
            z["tp"],
            z["fp"],
            z["fn"],
        ]
        for d, v in r["confirm"].items()
        for k in ("live", "features", "features_4", "joint")
        for z in [v[k]]
    ],
)
line("## 表 5　旧版入场协议")
line(
    "\n旧版采用已优化执行的风险预算方法。所提方法按场景固定周期，ETH 的整场编码次数会包含部分无活跃行人的时刻。"
)
table(
    "场景 旧版次数 所提次数 旧版耗时 所提耗时 旧版偏移 所提偏移 旧版MAE 所提MAE",
    [
        [
            tag(d),
            v["old"]["calls"],
            v["joint"]["calls"],
            ms(v["old"]),
            ms(v["joint"]),
            cm(v["old"]),
            cm(v["joint"]),
            cm(v["old"], "mae"),
            cm(v["joint"], "mae"),
        ]
        for d, v in r["entry"].items()
    ],
)
line("## 表 6　节点状态的一阶近似和消息置零")
line(
    "\n该组使用独立计时。置零仅在复用帧生效。原周期使用前述固定配置，12 帧一列属于探索性周期扫描。"
)
table(
    "场景 置零偏移 节点重放偏移 一阶偏移 一阶12帧偏移 每4帧整块偏移 节点重放耗时 一阶耗时 一阶12帧耗时 每4帧整块耗时",
    [
        [
            tag(d),
            *[
                cm(v[k])
                for k in ("zero", "joint", "response", "response_12", "features_4")
            ],
            *[ms(v[k]) for k in ("joint", "response", "response_12", "features_4")],
        ]
        for d, v in r["tangent"].items()
    ],
)
line("## 表 7　SPDiff 试训权重迁移")
line(
    "\n以下耗时单位为秒，距离单位为米。每场景同一个 multi300 权重，三个噪声种子各执行一次，取算术平均。按物理时间跨帧复用。两轮分别比较，不能混合计时或共同点交集。"
)
table(
    "轮次 场景 方法 耗时 偏移 共同点偏移 真实MAE 原始覆盖率%",
    [
        [
            g,
            tag(d),
            k,
            *[fmt(z[q], 4) for q in ("seconds", "mean_shift", "common_shift", "mae")],
            fmt(z["coverage"] * 100),
        ]
        for g in ("spdiff", "spdiff11")
        for d, v in r[g].items()
        for k, z in v.items()
    ],
)
line("## 表 8　入场后按时间分组")
line(
    "\n年龄为距最近一次可见性上升沿的帧数。按各组共同有效点计平均偏移。该分析可发现偏移在何时出现，不能单独证明因果关系。"
)
for mode in ("window", "entry"):
    line("### " + mode)
    table(
        "场景 帧龄下限 点数 整块偏移 直接替代偏移 逐步历史偏移 所提偏移 一阶偏移",
        [
            [
                tag(d),
                k,
                b["n"],
                *[
                    fmt(b["drift_cm"][q])
                    for q in ("features", "direct", "oracleh", "joint", "response")
                ],
            ]
            for d in PERIOD
            for k, b in read(STORE / f"diagnosis/{d}.json")["modes"][mode][
                "age_bins"
            ].items()
        ],
    )
line("## 表 9　统一使用 12 帧刷新周期")
line(
    "\n在四段开发录像上选定 12 帧后，把这个周期应用于十个扩展片段。开发段用 tangent 同进程对照，扩展段用 fixed12。每4帧整块与所提方法使用不同的边计算次数。配对范围来自三个进程，非置信区间。"
)
table(
    "录像 每4帧整块耗时 一阶12帧耗时 配对耗时比范围 每4帧整块偏移 一阶12帧偏移 逐步MAE 一阶12帧MAE",
    [
        [
            tag(d),
            ms(b),
            ms(j),
            f"{min(rat):.2f}–{max(rat):.2f}",
            cm(b),
            cm(j),
            cm(v["live"], "mae"),
            cm(j, "mae"),
        ]
        for d, v in {**r["tangent"], **r["fixed12"]}.items()
        for b, j in [(v["features_4"], v["response_12"])]
        for rat in [[a1 / a2 for a1, a2 in zip(b["runs"], j["runs"])]]
    ],
)
line("## 表 10　入场时缺少历史锚点的补充对照")
line(
    "\n入场协议。使用同一周期。若最近一次刷新时该行人槽位的位置缺失，cold 在复用帧使用历史轻量网络的绝对值。该对照只用一次独立进程，报告轨迹指标。"
)
table(
    "场景 整块偏移 差分偏移 直接替代偏移 空槽回退偏移 每帧历史偏移 差分MAE 空槽回退MAE",
    [
        [
            tag(d),
            *[cm(v[k]) for k in ("features", "joint", "direct", "cold", "oracleh")],
            cm(v["joint"], "mae"),
            cm(v["cold"], "mae"),
        ]
        for d, v in r["cold"].items()
    ],
)
(ROOT / "docs/TABLES_V10.md").write_bytes(("\n".join(rows) + "\n").encode())
