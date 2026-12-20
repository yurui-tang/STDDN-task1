"""Rebuild the editable manuscript and evidence memorandum from verified data."""

from pathlib import Path
import csv
import json
import argparse
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.enum.table import (
    WD_TABLE_ALIGNMENT as TAlign,
    WD_CELL_VERTICAL_ALIGNMENT as VAlign,
)
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

P = argparse.ArgumentParser()
P.add_argument("--base", type=Path, required=True)
P.add_argument("--fig", type=Path, required=True)
P.add_argument("--out", type=Path, required=True)
P.add_argument("--memo", action="store_true")
args = P.parse_args()
D = Document()
sec = D.sections[0]
sec.page_width = Cm(21.59)
sec.page_height = Cm(27.94)
sec.top_margin = Cm(2.54)
sec.bottom_margin = Cm(2.54)
sec.left_margin = sec.right_margin = Cm(2.54)
sec.header_distance = Cm(1.13)
sec.footer_distance = Cm(1.15)
ink = "192733"
muted = "425768"
teal = "065E64"
blue = "20517B"


def x(tag, **kw):
    el = OxmlElement("w:" + tag)
    for k, v in kw.items():
        el.set(qn("w:" + k), str(v))
    return el


def font(target, size, bold=False, color=ink, cn="宋体", latin="Times New Roman"):
    target.font.name = latin
    target.font.size = Pt(size)
    target.font.color.rgb = RGBColor.from_string(color)
    target.font.bold = bold
    f = target._element.get_or_add_rPr().rFonts
    for k in ["asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"]:
        f.attrib.pop(qn("w:" + k), None)
    f.set(qn("w:eastAsia"), cn)


for name, size in [
    ("Normal", 12),
    ("Title", 18),
    ("Heading 1", 16),
    ("Heading 2", 12.5),
    ("Caption", 9),
]:
    s = D.styles[name]
    hd = name.startswith("Heading") or name == "Title"
    font(s, size, hd, "000000" if hd else ink, "微软雅黑" if hd else "宋体")
    s.font.italic = False
    pr = s.paragraph_format
    pr.line_spacing = 1.12
    pr.space_after = Pt(6)
    pr.space_before = Pt(8 if name == "Heading 2" else 0)
    pr.keep_with_next = hd
    for edge in s.element.xpath("./w:pPr/w:pBdr"):
        edge.getparent().remove(edge)
    s.element.get_or_add_pPr().append(x("snapToGrid", val="0"))
D.core_properties.title = "STDDN 人群仿真推理加速：历史增量校正与推理保真度"
D.core_properties.author = "STDDN"
D.core_properties.subject = "推理耗时、空间交互重构与仿真保真度"


def span(p, t, size=11, bold=False, color=ink, cn="宋体", latin="Times New Roman"):
    r = p.add_run(str(t))
    font(r, size, bold, color, cn, latin)
    return r


header = sec.header.paragraphs[0]
header.style = D.styles["Normal"]
header.paragraph_format.space_after = Pt(0)
span(header, "STDDN     人群仿真推理研究", 9, True, muted, "微软雅黑")
header.paragraph_format.tab_stops.add_tab_stop(Cm(13.2))
span(
    header,
    "\t" + ("实验复核    V22" if args.memo else "研究论文初稿"),
    9,
    False,
    muted,
    "微软雅黑",
)
footer = sec.footer.paragraphs[0]
footer.alignment = Align.CENTER
span(footer, "", 9, False, muted)
r = footer.add_run()
r._r.append(x("fldChar", fldCharType="begin"))
z = x("instrText")
z.text = " PAGE "
r._r.append(z)
r._r.append(x("fldChar", fldCharType="end"))
font(r, 9, False, muted)


def para(t, lead="", size=12):
    p = D.add_paragraph()
    p.paragraph_format.line_spacing = 1.12
    p.paragraph_format.space_after = Pt(6)
    if lead:
        span(p, lead, size, True, ink, "微软雅黑")
    span(p, t, size)
    return p


def small(t, before=1):
    p = D.add_paragraph()
    q = p.paragraph_format
    q.space_before = Pt(before)
    q.space_after = Pt(6)
    q.line_spacing = 1.12
    span(p, t, 9.3, False, muted)
    return p


def sub(t):
    D.add_heading(t, 2)


def title(t):
    p = D.add_heading(t, 1)
    p.paragraph_format.page_break_before = bool(args.memo)
    p.paragraph_format.space_after = Pt(10)


def caption(t):
    p = D.add_paragraph()
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.keep_with_next = True
    span(p, t, 10, True, teal, "微软雅黑")


def fig(name, desc):
    p = D.add_paragraph()
    p.alignment = Align.CENTER
    q = p.paragraph_format
    q.keep_with_next = True
    q.line_spacing = 1
    q.space_after = Pt(1)
    q.space_before = Pt(5)
    pic = p.add_run().add_picture(
        str(args.fig / (name + ".png")),
        width=Cm(14.7 if name == "02_files" and not args.memo else 16.4),
    )
    pic._inline.docPr.set("descr", desc)
    small(desc)


def table(headers, rows, width, txt=(0,), hi=(), size=9.5, pad=73):
    tab = D.add_table(rows=0, cols=len(headers))
    tab.alignment = TAlign.CENTER
    tab.autofit = False
    w = [Cm(16.45 * v / sum(width)) for v in width]
    for col, width_cm in zip(tab.columns, w):
        col.width = width_cm
    prop = tab._tbl.tblPr
    edges = x("tblBorders")
    for name in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        edges.append(x(name, val="single", sz="4", color="D6E0E5"))
    prop.append(edges)
    mar = x("tblCellMar")
    for k, v in [("top", pad), ("bottom", pad), ("left", 82), ("right", 82)]:
        mar.append(x(k, w=v, type="dxa"))
    prop.append(mar)
    for i, vals in enumerate([headers] + rows):
        assert len(vals) == len(headers)
        row = tab.add_row()
        rp = row._tr.get_or_add_trPr()
        rp.append(x("cantSplit"))
        if not i:
            rp.append(x("tblHeader"))
        highlight = i - 1 in hi
        for j, (cell, v) in enumerate(zip(row.cells, vals)):
            cell.width = w[j]
            cell.vertical_alignment = VAlign.CENTER
            cell._tc.get_or_add_tcPr().append(
                x(
                    "shd",
                    fill="294D64"
                    if i == 0
                    else "E2F3F1"
                    if highlight
                    else ("F2F6F8" if i % 2 == 0 else "FFFFFF"),
                )
            )
            pp = cell.paragraphs[0]
            f = pp.paragraph_format
            f.keep_with_next = not i
            f.space_before = f.space_after = Pt(0)
            f.line_spacing = 1.04
            pp.alignment = Align.LEFT if j in txt else Align.RIGHT
            span(
                pp,
                str(v),
                size,
                not i or highlight,
                "FFFFFF" if i == 0 else teal if highlight else ink,
                "微软雅黑" if not i or highlight else "宋体",
            )
    return tab


def get_csv(name):
    with (args.base / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


from docx.opc.constants import RELATIONSHIP_TYPE as RT


def link(label, url, detail):
    p = D.add_paragraph()
    p.paragraph_format.line_spacing = 1.08
    a = x("hyperlink")
    a.set(qn("r:id"), p.part.relate_to(url, RT.HYPERLINK, is_external=True))
    r = span(p, label, 10.3, True, blue, "微软雅黑")
    r.underline = True
    a.append(r._r)
    p._p.append(a)
    span(p, detail, 10.3)


from statistics import mean
from docx.opc.constants import RELATIONSHIP_TYPE as RT

protocols = ["entry", "window"]
cn = ["仅入场", "观测窗"]
labels = {
    "live": "逐帧参考",
    "base": "早期增量",
    "pool": "均匀重放",
    "birth": "短历史重放",
    "phase": "本文方法",
    "axis": "仅响应训练",
    "bridge": "仅补短锚点",
    "axisbridge": "短锚点＋响应",
    "grambridge": "短锚点＋加权",
    "phaseiso": "仅交接配对",
    "release": "真实时钟＋响应",
}
main = ["live", "base", "pool", "birth", "phase"]
seeds = ["1901", "1902", "1903"]
tt = get_csv("totals")
cc = get_csv("comparisons")
times = get_csv("time")
gg = get_csv("gate_summary")
sens = get_csv("sensitivity")
ef = get_csv("interaction")
files = get_csv("by_file")
sel = get_csv("selection")
dec = json.loads((args.base / "decision.json").read_text())
spe = get_csv("train")


def find(data, **kw):
    x = [v for v in data if all(v[k] == str(w) for k, w in kw.items())]
    assert len(x) == 1, (len(x), kw)
    return x[0]


def num(p, k="phase", col="mm", s="mean"):
    return float(find(tt, protocol=p, method=k, seed=s)[col])


def timing(p, k="phase", col="median"):
    return float(find(times, protocol=p, method=k)[col])


def comp(p, k="pool", col="gain_pct", s="mean"):
    return float(find(cc, protocol=p, ref=k, seed=s)[col])


def gate(p, k, g, col="rms"):
    return float(find(gg, protocol=p, method=k, stratum=g)[col])


def tw(fn, fmt=".3f", sep="、"):
    return sep.join(format(fn(p), fmt) for p in protocols)


def eq(t, no):
    p = D.add_paragraph()
    p.alignment = Align.CENTER
    p.paragraph_format.space_after = Pt(7)
    math = OxmlElement("m:oMath")
    r = OxmlElement("m:r")
    txt = OxmlElement("m:t")
    txt.text = t
    r.append(txt)
    math.append(r)
    p._p.append(math)
    span(p, "      (" + str(no) + ")", 10)


def heading(t):
    p = D.add_heading(t, 0)
    p.alignment = Align.CENTER
    D.core_properties.title = t


def totals_table():
    caption("表 1　各文件等权的轨迹偏移（mm）。每格为 12 个时段的均值。")
    data = []
    for p, n in zip(protocols, cn):
        for s in seeds + ["mean"]:
            data.append(
                [n, ("均值" if s == "mean" else s)]
                + [f"{num(p, k, s=s):.3f}" for k in main[1:]]
            )
    table(
        ["观测条件", "种子", "早期增量", "均匀重放", "短历史重放", "本文方法"],
        data,
        [16, 12, 16, 17, 20, 16],
        hi=(3, 7),
    )


def time_table():
    table(
        ["方法", "教师调用", "仅入场 ms", "相对逐帧", "观测窗 ms", "相对逐帧"],
        [
            [labels[k], f"{timing('entry', k, 'calls'):,.0f}"]
            + sum(
                (
                    [f"{timing(p, k):,.2f}", f"{timing(p, k, 'vs_live'):.2f}×"]
                    for p in protocols
                ),
                [],
            )
            for k in main
        ],
        [19, 15, 18, 15, 18, 15],
        hi=(4,),
    )


def gate_table():
    table(
        ["条件", "两端状态", "人帧数", "均匀重放", "短历史重放", "本文方法"],
        [
            [n, l, f"{gate(p, 'phase', s, 'n'):,.0f}"]
            + [f"{gate(p, k, s) * 1000:.3f}" for k in main[2:]]
            for p, n in zip(protocols, cn)
            for s, l in zip(
                ["absent", "short", "cross", "mature"],
                ["锚点缺席", "当前未满", "跨入完整", "两端完整"],
            )
        ],
        [13, 18, 16, 17, 19, 17],
        hi=(2, 6),
    )


def effects(p, k):
    return mean(float(x[k]) for x in ef if x["protocol"] == p)


def references():
    for j, (text, url) in enumerate(
        [
            (
                "Liu Z, Geng X, Xu W, et al. STDDN: A Physics-Guided Deep Learning Framework for Crowd Simulation. ICLR, 2026.",
                "2604.02756",
            ),
            (
                "Sanchez-Gonzalez A, Godwin J, Pfaff T, et al. Learning to Simulate Complex Physics with Graph Networks. ICML, 2020.",
                "https://proceedings.mlr.press/v119/sanchez-gonzalez20a.html",
            ),
            (
                "Habibian A, Ben Yahia H, Abati D, et al. Delta Distillation for Efficient Video Processing. 2022.",
                "2203.09594",
            ),
            (
                "Yuan Z, Zhang H, Lu P, et al. DiTFastAttn: Attention Compression for Diffusion Transformer Models. 2024.",
                "2406.08552",
            ),
            (
                "Long J, Bardaro G, Mentasti S, Matteucci M. A Spatio-temporal Graph Network Allowing Incomplete Trajectory Input for Pedestrian Trajectory Prediction. 2025.",
                "2501.13973",
            ),
            (
                "Srinivas S, Fleuret F. Knowledge Transfer with Jacobian Matching. 2018.",
                "1803.00443",
            ),
            (
                "Meneghetti L, Demo N, Rozza G. A Dimensionality Reduction Approach for Convolutional Neural Networks. 2021.",
                "2110.09163",
            ),
            (
                "Li Y, Gong R, Tan X, et al. BRECQ: Pushing the Limit of Post-Training Quantization by Block Reconstruction. ICLR, 2021.",
                "2102.05426",
            ),
            (
                "Saadi K, Wang D. What Should Feature Distillation Transfer in LLMs? A Task-Tangent Geometry View. arXiv:2507.10155.",
                "2507.10155",
            ),
            (
                "Beyer L, Zhai X, Royer A, et al. Knowledge Distillation: A Good Teacher Is Patient and Consistent. CVPR, 2022.",
                "https://openaccess.thecvf.com/content/CVPR2022/html/Beyer_Knowledge_Distillation_A_Good_Teacher_Is_Patient_and_Consistent_CVPR_2022_paper.html",
            ),
            (
                "PedestrianDynamics. PedPy: Pedestrian Trajectory Analysis. Example and test data, revision 088318d0.",
                "https://github.com/PedestrianDynamics/PedPy/tree/088318d0eb821d5085b58948819cc8ddea5b6ea3",
            ),
            (
                "Ding X, Zhang X, Ma N, et al. RepVGG: Making VGG-Style ConvNets Great Again. CVPR, 2021.",
                "https://openaccess.thecvf.com/content/CVPR2021/html/Ding_RepVGG_Making_VGG-Style_ConvNets_Great_Again_CVPR_2021_paper.html",
            ),
        ],
        1,
    ):
        u = url if url.startswith("https") else "https://arxiv.org/abs/" + url
        p = D.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.74)
        p.paragraph_format.first_line_indent = Cm(-0.74)
        p.paragraph_format.keep_together = True
        span(p, f"[{j}]   ", 10.5)
        a = x("hyperlink")
        a.set(qn("r:id"), p.part.relate_to(u, RT.HYPERLINK, is_external=True))
        r = span(p, text, 10.5, False, ink)
        a.append(r._r)
        p._p.append(a)


def paper():
    heading("面向闭环人群仿真的观测交接感知历史增量蒸馏")
    para(
        f"在人群仿真中，缓存交互特征可以减少计算，却也可能把过时的邻域和不完整的个人历史一同带入后续运动。本文在冻结的 STDDN 上逐步更新空间交互，定期精确计算个人历史，使用轻量网络估计两次精确计算之间的历史增量。针对观测与自主仿真的交接，训练时枚举跨越最近观测的历史对，并利用动作解码器的激活共现统计衡量增量误差。训练变换可合并至已有线性层，部署不增加路由网络。在 12 个按时间留出的录像片段上，三次训练所得模型在仅入场和观测窗条件下，相对逐帧参考的平均位置偏移分别为 {tw(lambda p: num(p))} mm，较均匀重放分别降低 {tw(lambda p: comp(p), '.1f', '% 和 ')}%。在 ETH 开发片段上，相对优化逐帧实现的整段加速比分别为 {tw(lambda p: timing(p, col='vs_live'), '.2f', ' 和 ')} 倍。改善主要体现为对原模型的复现保真度，不能据此认定真实行人轨迹预测更准。",
        "摘要　",
        11.2,
    )
    para("人群仿真；闭环推理；增量蒸馏；观测窗口；推理加速", "关键词　", 10.6)
    p = D.add_paragraph()
    p.alignment = Align.CENTER
    span(
        p,
        "Observation-Aware History Delta Distillation for Closed-Loop Crowd Simulation",
        14,
        True,
    )
    para(
        f"Caching a crowd simulator can leave both social interactions and pedestrian motion histories out of date. We recompute spatial interactions at each step, refresh the frozen history encoder periodically, and learn differences between history windows. Training pairs cover the transition from observed to simulated states. A second moment of decoder activation patterns weights errors by their local effect on actions. Both training transformations are folded into existing layers before inference. On twelve temporally held-out clips, the mean discrepancy from a framewise simulator was {tw(lambda p: num(p), '.3f', ' and ')} mm under entry-only and observation-window conditioning, respectively. Relative to uniform replay, these values represent reductions of {tw(lambda p: comp(p), '.1f', '% and ')}%. On a separate ETH development clip, the complete system achieved {tw(lambda p: timing(p, col='vs_live'), '.2f', '× and ')}× speedups over an optimized framewise implementation. These results concern fidelity to the simulator, not improved accuracy against recorded motion.",
        "Abstract   ",
        11.1,
    )
    para(
        "crowd simulation; closed-loop inference; temporal distillation; feature reuse",
        "Keywords   ",
        10.5,
    )
    title("1　引言")
    para(
        "一个行人刚进入通道，系统还没有他的完整运动历史。若上次刷新发生在他进入之前，缓存中的历史对应空槽。即使几帧后输入已经齐全，这个空槽或短历史仍可能影响增量估计。另一方面，若系统在入场后一段时间内持续接收观测，一些动作刚刚算出就会被下一次观测覆盖。两种条件下，同样大小的历史特征误差未必具有相同的运动后果。"
    )
    para(
        "本文研究的问题是：在不增加昂贵历史编码调用的条件下，如何把有限的近似能力分配给更可能改变闭环运动的误差？STDDN 将个人运动历史与邻域信息联合用于动作计算 [1]。闭环模拟器会将前一步输出写回下一步输入，单帧拟合不足以判断长期质量 [2]。因此我们采用两套独立参照：逐帧模型用于衡量近似偏移，录像用于评估运动误差。"
    )
    para(
        "本文以分支更新和锚定差分为基础，研究一个联合训练问题：哪些跨时历史对值得学习，以及每对误差中哪些方向更重要。我们给出基于观测写回时序的配对规则和冻结动作层的可折叠二次度量，再用同状态干预和闭环仿真区分局部响应、误差传播及真实运动误差。"
    )
    title("2　相关工作")
    sub("2.1　时序复用与缺失历史")
    para(
        "Delta Distillation [3] 以轻量模块学习视频特征差分。DiTFastAttn [4] 的窗口注意力残差共享将完整计算与便宜计算之差缓存下来，代数上与本文的锚定补偿相近。STGN-IT [5] 在行人预测中显式表示历史观测的不完整性。上述研究分别说明，差分、残差缓存和短历史都不是新问题。本文关注的是两端历史与校正时钟、观测覆盖之间的关系，而非仅判断当前输入是否缺帧。"
    )
    sub("2.2　以任务响应衡量特征误差")
    para(
        "Jacobian matching [6] 通过匹配导数传递知识。主动子空间方法 [7] 用梯度二阶矩寻找重要方向，BRECQ [8] 在量化重构中使用敏感性加权。Flex-KD [9] 进一步从教师的任务相关几何讨论哪些特征值得传递。本文不要求学生与教师输入雅可比一致，也不把特征加权本身列为原创。我们针对锚定差分推导固定解码器的门共现度量，并将其与观测交接样本交叉检验。"
    )
    title("3　方法")
    sub("3.1　分支更新与锚定推理")
    para(
        "令 xₜ 为同一行人最近八帧的位置、速度和加速度，展平后为 48 维。L 表示冻结历史编码器；P 是两层宽度为 96、采用 SiLU 激活的轻量网络。r 为最近一次精确更新时刻，即本段起点或其后绝对帧号为 8 的倍数的最近一帧。邻域、障碍物交互和目标驱动力仍按当前状态计算。"
    )
    eq("L̂ₜ = L(xᵣ) + P(xₜ) − P(xᵣ)   ,     r ≤ t < r + 8", 1)
    para(
        "刷新时直接输出教师编码并缓存教师与学生的差，以后每步只需一次学生前向。空间分支沿用项目已有的邻域计算和融合实现。锚点不根据未来轨迹或误差选取。式（1）在刷新帧恢复的是当前模拟状态下的教师输出，不会把已经偏离参考的行人位置拉回。"
    )
    fig(
        "01_method",
        "图 1　同一行人的两个历史窗口与训练过程。示例中，锚点历史未满，当前历史已满。橙色表示观测写入，绿色表示自主模拟，灰色表示缺席。",
    )
    sub("3.2　观测交接配对")
    para(
        "仅入场协议只在行人出现时写入状态；观测窗协议在非预测的已知时刻连续写入。记 Iₜ 表示时刻 t 有观测写回，u 是截至当前最近的写回时刻。若下一时刻注入观测，当前候选加速度会被覆盖。对当前在场且存在下一步的训练状态，枚举间隔 j，保留满足下式的配对。"
    )
    eq("1 ≤ j ≤ 7  ,    r = t − j  ,    r − 7 ≤ u ≤ t  ,    Iₜ₊₁ = 0", 2)
    para(
        "两段窗口有重叠，因此式（2）要求最近一次写回落在窗口并集内。采集时还要求锚点前七步可追溯。枚举不同间隔只改变训练配对，不生成反事实运动。下一步的写回标记只在离线采样时使用。若只对当前历史不全的行人过采样，会漏掉锚点尚不完整而当前已满的情形；若只看两个窗口是否齐全，又会漏掉具有连续观测的交接。"
    )
    para(
        "从两个协议的三段 ETH 训练数据得到 33,828 对交接样本，其中 17,902 对的两端历史均已完整。用有放回抽样替换训练库四分之一的配对，保留其余正常运动样本。每个原始对另生成一个共享旋转和平移的副本，速度和加速度仅旋转。交接样本用真实有效位保护缺席槽，变换后重新查询冻结教师，不假定教师对坐标变换等变 [10]。"
    )
    sub("3.3　动作响应度量")
    para(
        "固定当前空间作用和其他输入。记 W 为历史特征进入拼接线性层的权重块，B 为 ReLU 后读取动作的线性权重，z 是教师的预激活。以 D 表示教师历史特征标准差的对角阵，e 表示学生与教师的标准化增量之差。令 M = WD，d = Me。历史近似引起的动作变化为"
    )
    eq("Δa = B [ReLU(z + d) − ReLU(z)] .", 3)
    para(
        "当激活符号不变时，式（3）化为 B diag(g) Me，其中 g 为 z 的正值指示向量。取 ETH 训练状态的 n 个门向量叠成矩阵 G，保留同一时刻不同通道共同开启的频率。定义"
    )
    eq("K = (Bᵀ B) ⊙ (Gᵀ G / n)  ,     H = Mᵀ K M .", 4)
    para(
        "对固定的增量误差 e，让它依次通过每个门型，将动作变化平方展开，通道 i、j 的交叉项系数是 B 两列的内积乘以两门共同开启的频率。因此线性动作变化的平方均值恰为 eᵀHe，H 半正定。这里平均的是交叉配对结果，不能当成门型与运动误差天然独立的证据。"
    )
    para(
        "训练将 H 正交对角化，旋转标准化目标和学生末层初值，不截断特征方向。以 m 表示教师特征维数，A 表示两个端点上的标准化特征均方误差，最小化"
    )
    eq("ℒ = 0.9 eᵀ H e / tr(H) + 0.1 ‖e‖² / m + 0.03 A .", 5)
    para(
        "第一项优先压低会改变动作的增量误差；后两项约束被投影弱化的通道和端点漂移。旋转前后对应同一实数二次型，但逐坐标自适应优化不一定产生同样的参数轨迹。训练与部署采用不同参数化的思路已有先例 [12]。本文在导出时将逆旋转、尺度和 W 合并到学生末层，教师保留投影后的偏置。"
    )
    sub("3.4　等价条件与有限误差")
    para(
        "两个学生在任意给定历史配对集合上产生相同预激活，当且仅当其投影输出之差在配对图每个连通分量上为常量。证明只需将式（1）相减：每条边两端的投影差相等，沿边传递即得必要性，反向代入即得充分性。因此学生末层常偏置可以删除。该性质依赖同一学生作用于两个端点，不能将无偏置输出当独立历史估计。"
    )
    para(
        "跨过 ReLU 零点时，令 h 为实际激活变化减去线性项。逐坐标检查可知，穿零时 h 等于扰动绝对值减去距零点的距离，否则为零，零点按未激活处理。此时式（3）的线性化余项为 Bh。若允许其他输入自由改变预激活，对固定 d 可得"
    )
    eq("sup ‖Δa‖∞ = ½ maxⱼ { (|B| |d|)ⱼ + |(Bd)ⱼ| } .", 6)
    para(
        "任一坐标的有效斜率介于 0 与 1 之间。对任一输出行，分别只打开同号的正项或负项就能取到两个端点，较大绝对值即为式（6）。真实场景中这些门未必能独立控制，且 d 本身需要教师参照。这个界用于事后核查，不能充当在线刷新器，更不等于长期轨迹上界。"
    )
    title("4　实验设计")
    sub("4.1　训练与时间留出")
    para(
        "冻结 ETH 场景的 STDDN 教师及空间、解码参数。用三个原训练片段构造历史库，以 8,529 个观测窗训练状态估计门共现矩阵。部署端的教师历史接口从 64 维投影到 32 维，轻量网络含 17,120 个参数。所有新候选均从同一已有代理初始化，使用 262,144 对样本，每批 512 对，训练 6,000 步。AdamW 初始学习率为 0.001，在第 4,200 和 5,400 步各乘 0.25，权重衰减为 0.0001，梯度范数上限为 2。"
    )
    para(
        "外部片段取自 PedPy 示例和测试文件 [11]。前期已使用部分时段，故按原始帧切分，再在段内重采样。对先前用过前 80 s 的文件从 80 s 开始，对此前只用过前 40 s 的文件从 40 s 开始。保留剩余至少 20 s 的全部文件，每段最多 40 s。12 个合格文件中 5 个来自早期两批，7 个来自同一单向通道系列。每段重新初始化，按 0.08 s 采样，不跨缺口插值，保留至少 32 帧的连续轨迹，共 1,770 个轨迹段。"
    )
    para(
        "每条外部轨迹使用已知片段终点作为目标，未提供外部墙体。同一原始录像的不同时段可能出现相同行人，因此这里检验时段迁移，不是新城市泛化。两种协议的区别仅在于观测写回，不能将仅入场解释为完全没有未来元数据的预测。"
    )
    sub("4.2　对照与选择规则")
    para(
        "逐帧参考对每一步都运行完整历史编码。早期增量方案和两个直接前代方案沿用同一八帧时钟及逐步空间交互。均匀重放从真实时钟的全部合格历史对中抽样；短历史重放只抽取当前历史不足八帧的样本。除早期增量外，这些轻量模型都使用相同的折叠接口。"
    )
    para(
        "在四个已开放片段上，用种子 1901 比较 16 个候选。对每个协议，先对文件取平均偏移，再除以同协议均匀重放的平均偏移。选择两个比值中较大者最小的候选，锁定后才打开上述 12 段结果。入选值 0.9271，次优值 0.9279，二者十分接近。主比较使用 1901、1902 和 1903 三个训练种子，同时保留更简单但可能更好的消融。"
    )
    sub("4.3　指标与测量")
    para(
        "主指标是预测标签范围内相对同批逐帧参考的平均位置欧氏距离。提前退出者用目的地补齐。另报两条轨迹共同在场时的偏移、未补齐峰值和相对录像的平均、末帧位置误差。近距离判定在五种主要方法均在场的人对上，统计距离是否小于 0.5 m 与逐帧参考不一致的次数。它不是碰撞次数。"
    )
    para(
        "每个文件等权，先对同一文件的三个训练种子取平均，再以文件为单位做 20,000 次配对重采样，报告均值差的百分位区间。文件有共同来源，区间只描述这组录像的敏感性。主要判据为两协议下每个训练种子的文件平均偏移都低于两个前代方案，按种子平均后各自获胜文件过半，且 ETH 两协议中的时间中位数均不超过均匀重放的 105%。"
    )
    para(
        "计时使用 NVIDIA RTX 3090、CUDA 12.4、PyTorch 2.3.0a0、FP32 和批量 1。每个协议启动五个独立进程，逐轮改变顺序，每种方法先预热一轮再同步测量完整仿真。计时包含本次仿真中的图捕获与回放，不含读取、离线训练、投影合并、准备数据批和事后计分。时间与质量使用不同片段。"
    )
    title("5　结果与分析")
    sub("5.1　两种观测条件下的闭环保真度")
    totals_table()
    para(
        "仅入场时，相比均匀重放，平均偏移降低 29.52%，绝对差为 0.250 mm，文件重采样的 95% 区间为 [0.200, 0.305] mm。观测窗下相应数值为 24.38%、0.199 mm 和 [0.163, 0.238] mm。相对短历史重放，两种条件分别降低 32.42% 和 27.96%。每个种子和协议下，12 个时段都优于这两个前代方案。"
    )
    fig(
        "02_files",
        "图 2　12 个时段的闭环偏移。点为三种子均值，同色短线为种子极差，浅灰线连接同一文件的均值。虚线下为同系列单向通道。",
    )
    para(
        "只在共同在场的原始位置上比较，本文方法的平均偏移分别为 0.680 和 0.708 mm，仍比均匀重放低 28.35% 和 23.31%。删除任一文件时，两个协议下的平均绝对改善分别不小于 0.231 和 0.186 mm。结果并非由某一个大文件或终点补齐单独造成。"
    )
    para(
        "将五个较长的早期录像与七个同系列通道录像分开，本文方法相对均匀重放的偏移降幅分别为：仅入场 30.86% 和 28.65%，观测窗 21.85% 和 25.96%。这种拆分能检查单个系列的影响，但没有增加独立来源数。"
    )
    sub("5.2　训练方法中哪些部分起作用")
    fig(
        "03_controls",
        "图 3　种子 1901 的对照。第二行仅替换训练对，第三行只更改响应训练，第四行只用真实时钟下的交接对。所有行的部署结构及教师调用时刻相同。",
    )
    para(
        "固定交接配对，仅改变目标权重和训练坐标，两个协议下的平均偏移分别从 0.839 和 0.753 mm 降至 0.618 和 0.630 mm。固定为均匀配对，响应训练也分别降低 0.195 和 0.182 mm。反过来，固定响应训练后，交接配对的额外平均收益只有 0.037 和 0.013 mm。由此不能把主要改善归因于新行人采样，也不能把旋转和加权分别视为已经独立证实的贡献。"
    )
    para(
        "一个与开发集排序不一致的现象是，只在真实校正时钟下采样交接对时，种子 1901 的两个均值反而低至 0.587 和 0.609 mm。为检查这一差异是否随种子改变，我们在查阅结果之后追加种子 1902、1903 的对照，不据此改选主方法。"
    )
    replication_text()
    sub("5.3　同状态下的动作误差")
    para(
        "对逐帧参考编码器记录的状态进行干预。固定当前交互和其他输入，只替换历史增量；按锚点与当前在场掩码分层。只计非校正帧，且要求锚点能完整回看七步。此诊断包括主评分区间以前的入场动作，不能与标签上的轨迹误差合并。"
    )
    caption("表 3　同状态动作偏差的均方根（×10⁻³，种子 1901）。")
    gate_table()
    gate_interpretation()
    para(
        "为区分两种近似来源，记实际动作差为 A，使用同一状态真实门型的线性动作差为 T。对每组样本取均值后，实际动作能量与独立门型估计之差可分解为两项："
    )
    eq("E‖A‖² − E[dᵀ K d] = E[‖A‖² − ‖T‖²] + E[‖T‖² − dᵀ K d] .", 7)
    para(
        "第一项刻画穿零引起的能量变化；第二项同时包含门分布变化及误差与门型之间的依赖。观测窗下，本文方法独立配对、实际门型线性化和非线性计算的动作均方根分别为 0.000608、0.000730 和 0.000725，差异方向与仅入场一致。"
    )
    para(
        "对两个协议共 546,733 个诊断人帧，逐一检查四种代理的有限扰动。实际变化均满足式（6）的上界。以双精度重建的动作差与单精度直接解码之差的最大绝对值低于 7.2 × 10⁻⁷。两个协议含相同录像，该数量是核查次数的基础，不是独立样本量。"
    )
    sub("5.4　行为阈值与真实运动误差")
    caption(
        "表 4　录像位置误差与逐帧保真度。前三项采用文件及种子等权，峰值取所有共同点的最大值。"
    )
    table(
        ["条件", "方法", "MAE / m", "FDE / m", "P99 / mm", "峰值 / mm"],
        [
            [n, labels[k]]
            + [
                f"{num(p, k, j):.{a}f}"
                for j, a in [("mae", 5), ("fde", 5), ("p99", 2), ("max_peak", 2)]
            ]
            for p, n in zip(protocols, cn)
            for k in ["live", "pool", "birth", "phase"]
        ],
        [13, 19, 17, 17, 17, 17],
        txt=(0, 1),
        hi=(3, 7),
    )
    para(
        "本文方法相对录像的平均误差与逐帧参考相差不到 0.05 mm，不能证明行人行为预测能力提高。最大偏移仍约为 20 mm，出现在通道片段，故平均偏移不足 1 mm 不等于对所有行人的逐点承诺。两种协议下，本文方法在有效标签上的未补齐覆盖率分别为 85.96% 和 86.75%。"
    )
    para(
        "在三个训练种子的累计比较中，仅入场下 28,702,936 个人对帧内，均匀重放和本文方法分别有 1,859 和 1,339 个近距离判定与参考不符。观测窗下 29,326,328 个人对帧内，相应次数从 1,634 变为 1,312。相同录像跨种子重复计数，不能把这些人对帧看作独立安全事件。"
    )
    sub("5.5　推理耗时")
    caption("表 5　ETH 独立开发片段的整段耗时中位数与同批加速比。")
    time_table()
    fig(
        "04_time",
        "图 4　各方法的五个独立进程计时。点表示原始样本，水平线表示中位数。V17、Pool 和 Birth 分别指早期增量、均匀重放和短历史重放。",
    )
    para(
        "与逐帧参考相比，完整历史编码从 1,451 次降至 183 次，整体分别加速 3.31 和 3.36 倍。与均匀重放相比，本文方法的时间中位数反而高 2.93% 和 0.51%，均在预设容差内。两者执行相同结构，五次测量不能把这一差距归因于训练机制。本文改善的是相近推理成本下的保真度，没有证据表明它让主干训练或同结构学生推理更快。"
    )
    title("6　讨论与局限")
    para(
        "在当前教师上，响应矩阵最大两个特征值约占迹的 84.8%。这解释了为何均匀地压低所有通道误差可能不是最有效的策略，但不能推出只保留两维就足够。不同门型读取不同方向，低能量分量仍可能在特定运动状态下起作用。即使边际门分布相同，门与误差的关联改变也足以使实际动作误差偏离二次度量。"
    )
    para(
        "相对于均匀重放，绝对改善只有约 0.2 至 0.25 mm。若应用只关心米级的真实轨迹误差，当前结果不足以证明新增离线训练值得采用。若目标是复现同一个模拟器的相互作用和阈值统计，偏移和近距离判定的共同改善更有意义。尚需由应用方确定可接受的误差及成本范围。"
    )
    para(
        "实验限于一个冻结的 ETH 教师、同一实现和一块 GPU。外部测试未覆盖完整障碍物地图，录像间存在场景与行人相关性。训练增强也没有重新模拟整个旋转场景。对不具备线性历史接口、具有注意力耦合或直接预测轨迹分布的网络，需要重新推导近似对象。不能据此声称已有跨模型的无缝加速方案。"
    )
    title("7　结论")
    para(
        "本文在逐步更新空间交互的基础上，将周期校正之间的历史误差作为学习对象。把观测交接和动作响应纳入训练后，轻量模型在两个观测协议下均较强重放基线稳定减小了闭环偏移，且无须增加推理分支。最有力的证据来自固定样本后的响应训练对照，而非更复杂的时钟枚举。后续验证应优先使用独立场地、第二类解码器及与应用决策相关的误差阈值。"
    )
    D.add_heading("参考文献", 1).paragraph_format.page_break_before = True
    references()


def replication_text():
    rows = get_csv("replication")
    mean_rows = [x for x in rows if x["seed"] == "mean"]
    assert len(mean_rows) == 2
    caption(
        "追加复核　相同 12 个时段的平均偏移（mm），不用于改选。"
        if args.memo
        else "表 2　追加消融复核。两种配对与响应训练的三种子均值（mm）。"
    )
    table(
        ["条件", "种子", "仅响应", "仅交接", "真实时钟", "枚举时钟"],
        [
            [
                cn[protocols.index(x["protocol"])],
                x["seed"] if x["seed"] != "mean" else "均值",
            ]
            + [f"{float(x[k]):.3f}" for k in ["axis", "phaseiso", "release", "phase"]]
            for x in (rows if args.memo else mean_rows)
        ],
        [14, 12, 16, 16, 19, 19],
        hi=(3, 7) if args.memo else (),
    )

    def less(a, b):
        return sum(float(x[a]) < float(x[b]) for x in rows if x["seed"] != "mean")

    para(
        f"保持交接配对不变，响应训练使两种协议的三种子平均偏移分别减少 28.80% 和 17.48%；在协议与种子的 6 种组合中，有 {less('phase', 'phaseiso')} 个均值降低。保持响应训练不变，加入交接配对后，平均偏移再降 5.79% 和 4.52%，有 {less('phase', 'axis')} 个均值降低。与真实时钟相比，枚举时钟只有 {less('phase', 'release')} 个均值降低，未显示稳定优势。另两个种子的消融在查看种子 1901 后才追加，属于解释性分析。"
    )


def gate_interpretation():
    pa = "entry"
    pb = "window"
    G = lambda p, s: 100 * (gate(p, "phase", s) / gate(p, "pool", s) - 1)
    para(
        f"仅入场时，锚点缺席、当前未满、刚跨入完整的动作偏差分别比均匀重放低 {-G(pa, 'absent'):.1f}%、{-G(pa, 'short'):.1f}% 和 {-G(pa, 'cross'):.1f}%。两端均完整时，偏差反而高 {G(pa, 'mature'):.1f}%。在观测窗条件下，两端完整时相对变化为 {G(pb, 'mature'):+.1f}%。因此，闭环轨迹整体改善不意味着每个状态的动作近似更好。"
    )
    para(
        f"在仅入场的 {gate(pa, 'phase', 'all', 'n'):,.0f} 个诊断人帧中，{gate(pa, 'phase', 'all', 'switches'):,.0f} 个至少一个通道跨过激活零点。将训练门型与误差独立配对，得到动作均方根估计 {gate(pa, 'phase', 'all', 'blind'):.6f}；使用实际配对门型的线性结果为 {gate(pa, 'phase', 'all', 'linear'):.6f}，实际非线性结果为 {gate(pa, 'phase', 'all'):.6f}。在这批状态中，独立配对带来的差异大于使用实际门型后的线性化差异，故门共现矩阵给出的是训练度量，不是可靠的在线误差读数。"
    )


def memo():
    heading("STDDN 推理研究：最终实验与创新复核")
    para(
        "可以把这一版作为小论文的主实验。推荐题目为《面向闭环人群仿真的观测交接感知历史增量蒸馏》。主张应落在相近推理成本下更忠实地复现原模拟器，而非再次刷新速度纪录。",
        "结论　",
    )
    sub("可以直接这样向导师汇报")
    para(
        "“我原来研究隔多久重算一次，现在解决的是不重算的几帧怎么算准。每一步仍按当前人群关系更新交互，个人历史每八帧精算一次。训练时专门找出行人从观测交给模型控制的那几步，再看哪些特征误差会让行人真的改变动作。上线仍然只跑一个小网络。和原来耗时相近的强对照相比，两个观测条件下，复现原模拟器的偏移分别减少了约 30% 和 24%。但这不是录像预测准确率提高了 30%。”"
    )
    caption("本轮可直接引用的实测值")
    table(
        ["项目", "仅入场", "观测窗"],
        [
            ["均匀重放 → 本文 / mm", "0.847 → 0.597", "0.818 → 0.619"],
            ["相对均匀重放减少", "29.52%", "24.38%"],
            ["相对短历史重放减少", "32.42%", "27.96%"],
            ["胜出时段（两个对照各自）", "12 / 12", "12 / 12"],
            ["ETH 对优化逐帧加速", "3.31×", "3.36×"],
            ["ETH 比均匀重放多耗时", "2.93%", "0.51%"],
        ],
        [49, 26, 25],
        hi=(1,),
    )
    small(
        "前四行：ETH 教师固定，12 个留出时段，三种子等权。后两行：另一个 ETH 开发片段、五进程中位数。不可把时间与外部质量拼成单条测试记录。"
    )
    sub("重要的反面结果")
    para(
        "仅入场时，两端历史均完整的人帧动作偏差仍比均匀重放略高。单独增加采样复杂度也不是稳定增益。论文应给出这两个反例，而不是再换一个更弱的基线。"
    )
    title("1　相对原来的工作，究竟新增了什么")
    table(
        ["阶段", "实际变化", "可主张的边界"],
        [
            [
                "原模型",
                "利用运动历史、邻域和目标驱动更新行人。",
                "研究对象，不计入本人工作。",
            ],
            [
                "早期刷新",
                "隔帧复用与刷新，试验风险分数、周期和缓存策略。",
                "证明可复用，不证明风险分数最优。",
            ],
            [
                "分支更新",
                "当前空间交互逐步算，个人历史周期校正，轻量网估计增量。",
                "改变历史近似的对象，重用旧空间实现。",
            ],
            [
                "前一版",
                "变换前后成对监督、线性层合并、短历史重放。",
                "压缩不等于精度提升；新增入场样本仍有取舍。",
            ],
            [
                "最终版",
                "用观测何时写回确定训练边，用动作响应衡量边上的误差。",
                "同一推理实现、不同训练目标。验证保真度，而非主干训练提速。",
            ],
        ],
        [17, 42, 41],
        txt=(0, 1, 2),
        hi=(4,),
        size=10,
    )
    fig(
        "01_method",
        "图 1　示例中当前八帧已完整，但较早缓存仍含空槽。两组历史必须作为一对看待。",
    )
    para(
        "第一步先问“这次算出的动作会被保留下来吗”。训练时若下一步用观测完整覆盖，便不把这一步当成交接重点。第二步再问“哪些误差会改变速度方向”。利用冻结解码器统计通道共同开启的频率，把更重要的误差在训练时计得更重。两步解决同一个近似问题，不是两个互相独立的新模块。"
    )
    small(
        "观测标记仅用于离线筛选。在线不预测下一次刷新；起始帧及绝对帧号为 8 的倍数时精算。外部仿真提供轨迹终点，不得笼统宣称部署完全没有未来信息。"
    )
    title("2　从 16 个候选到一次锁定")
    para(
        "先用已经开放的四个片段比较训练配方。每列对四个文件等权，末列是两种观测条件相对均匀重放的较差比值，越小越好。只读此表选型。以下名字可直接对应代码和权重。"
    )
    rows = [x for x in sel if x["method"] not in ["live", "base", "birth"]]
    table(
        ["训练键", "仅入场 / mm", "观测窗 / mm", "最差比"],
        [
            [x["method"]] + [f"{float(x[k]):.4f}" for k in ["entry", "window", "worst"]]
            for x in rows
        ],
        [31, 24, 24, 21],
        hi=(0,),
        pad=41,
        size=9.3,
    )
    small(
        "axis：响应加权及转轴；gram：只加权；rotate：只转轴；diag：只保留对角；open：假定门全开；soft：弱化特征值差异；bridge：锚点未满；birth：当前未满；release：真实校正时钟交接；phase：枚举时钟交接。iso 表示去掉响应加权和转轴。"
    )
    para(
        "phase 以 0.9271 对 0.9279 微弱领先。仅入场的最优者与观测窗的最优者不同，因此预先使用较差一侧来做选择。留出集不再换最优方法。三次主训练均从同一代理初始化，只改变配对及训练顺序。"
    )
    title("3　主实验与证据强度")
    totals_table()
    fig(
        "02_files",
        "图 2　同一文件横向比较，偏移越小越好。短横线为训练种子极差，不是置信区间。",
    )
    small(
        "三次训练在两个协议上均逐文件胜过均匀与短历史重放。对均匀重放的文件配对差区间：仅入场 [0.200, 0.305] mm，观测窗 [0.163, 0.238] mm。七个同系列文件并非七个独立实验室。"
    )
    title("4　真正有效的部分与反例")
    fig("03_controls", "图 3　主种子 1901，交接样本和响应训练交叉比较。数值更小更好。")
    replication_text()
    small(
        "这一页要主动给导师看。主要收益来自按动作影响训练。用更简单的真实时钟并不一定差；枚举时钟不宜单列成原创贡献。前两列“仅响应、仅交接”与“真实时钟、枚举时钟”均部署相同规格的一个小网络。"
    )
    title("5　成熟行人真的不再受损了吗")
    gate_table()
    small(
        "动作均方根乘 1,000；与轨迹毫米不是同一个量。跨入完整：当前已有八帧，但上次刷新时尚不足八帧。用相同逐帧状态替换历史增量，隔离这一条分支的作用。"
    )
    gate_interpretation()
    fig(
        "05_states",
        "图 4　同一逐帧状态上的动作偏差。仅入场的两端完整组是没有同时改善的反例。",
    )
    small(
        "严谨推导、门型反例和自由上下文最坏界见 repo/docs/THEORY_V22.md。最终版不能宣称每一步都优于旧方案。"
    )
    title("6　不要把加速比和真实误差混在一起")
    time_table()
    fig(
        "04_time",
        "图 5　ETH 同一开发片段的五进程整段计时。本轮真实计时样本 50 个，另有 50 个预热。",
    )
    para(
        "同机复核早期的 8、8、9 间隔缓存，采用恢复的逐帧分支作参照时为 7.39 倍。优化逐帧路径本身就比恢复逐帧快 22.11 倍。上轮四场景折叠方案相对优化逐帧为 2.64 倍。本次 3.31 和 3.36 倍则来自单个 ETH 片段。三组数字都可以保留，但不能相乘或据此断言换版后加速缩水。"
    )
    para(
        "仅入场的对录像的平均误差为 0.87027 m，逐帧为 0.87023 m；有窗时为 0.79305 m 和 0.79301 m。阈值不一致次数分别从 1,859 降至 1,339、从 1,634 降至 1,312。其含义是更接近参考模拟器的距离判断，绝非真实事故减少。"
    )
    title("7　原创性判断与写作建议")
    para(
        "按本机 CCF 研究技能的思路进行单人证据复核，不替代同行评审。我的判断是：方法比上一版更有内容，最强的新增证据是动作响应损失在固定样本下仍有效。广义的“用下游影响挑重要方向”已有直接先例，不能把这个概念写成首创。"
    )
    table(
        ["最接近的已有工作", "已覆盖的部分", "本文应该说清的差别"],
        [
            [
                "Delta Distillation；DiTFastAttn",
                "时序差分、轻重路径残差复用。",
                "误差进入闭环；以观测交接和两个历史端点界定样本。",
            ],
            [
                "主动子空间；BRECQ；Flex-KD",
                "敏感方向、特征重要性以及面向任务的蒸馏。",
                "固定 ReLU 动作层的共现度量，作用于锚定误差，可折回原接口。",
            ],
            [
                "STGN-IT",
                "不完整观测历史的建模。",
                "样本的选择取决于写回与动作能否传递，完整历史也可能处于交接。",
            ],
        ],
        [27, 32, 41],
        txt=(0, 1, 2),
        size=10,
    )
    sub("论文应当坚持的结论")
    para(
        "新颖性来自问题定义、在该结构上的可检验推导与受控证据的组合。已有工作没有因应用领域不同就失去相关性。研究可以进入写作阶段，但没有足够依据说它是通用理论突破，也不宜给出“原创性满分”或期刊录用概率。"
    )
    sub("为什么到这里停止")
    para(
        "两个协议、三种子、最强旧版对照、同状态动作拆分和真实计时都已完成。继续围绕这 12 段挑配方只会增加选择偏差。要扩大结论，应换独立场地、另一种解码器，或由应用方提供阈值。它们需要新的外部证据，而不是这一批录像上的更多参数组合。"
    )
    small(
        "文件入口：论文初稿含完整方法、数据和 12 条参考文献。压缩包内先看 README.md，再看 tables/decision.json、totals.csv、replication.csv、gate_summary.csv 和 time.csv。全部训练配方与失败记录保留，第三方数据和模型只作内部复核。"
    )


if args.memo:
    memo()
else:
    paper()
D.save(str(args.out))
