"""Produce a Chinese paper-writing reference from the archived V17 JSON/CSV and plots."""

from pathlib import Path
import csv
import json
import statistics as st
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
P.add_argument("--preview", action="store_true")
args = P.parse_args()
D = Document()
sec = D.sections[0]
sec.page_width = Cm(21)
sec.page_height = Cm(29.7)
sec.top_margin = Cm(2.04)
sec.bottom_margin = Cm(1.94)
sec.left_margin = sec.right_margin = Cm(2.1)
sec.header_distance = Cm(0.88)
sec.footer_distance = Cm(0.84)
ink = "192733"
muted = "425768"
teal = "065E64"
blue = "20517B"


def x(tag, **kw):
    el = OxmlElement("w:" + tag)
    for k, v in kw.items():
        el.set(qn("w:" + k), str(v))
    return el


def font(target, size, bold=False, color=ink, cn="宋体", latin="Arial"):
    target.font.name = latin
    target.font.size = Pt(size)
    target.font.color.rgb = RGBColor.from_string(color)
    target.font.bold = bold
    f = target._element.get_or_add_rPr().rFonts
    for k in ["asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"]:
        f.attrib.pop(qn("w:" + k), None)
    f.set(qn("w:eastAsia"), cn)


for name, size in [
    ("Normal", 11),
    ("Title", 19),
    ("Heading 1", 16),
    ("Heading 2", 12.5),
    ("Caption", 9),
]:
    s = D.styles[name]
    hd = name.startswith("Heading") or name == "Title"
    font(s, size, hd, "111B25" if hd else ink, "微软雅黑" if hd else "宋体")
    s.font.italic = False
    pr = s.paragraph_format
    pr.line_spacing = 1.12
    pr.space_after = Pt(6)
    pr.space_before = Pt(8 if name == "Heading 2" else 0)
    pr.keep_with_next = hd
    for edge in s.element.xpath("./w:pPr/w:pBdr"):
        edge.getparent().remove(edge)
    s.element.get_or_add_pPr().append(x("snapToGrid", val="0"))
D.core_properties.title = "STDDN 人群仿真推理加速：统一基线实验与论文写作参考"
D.core_properties.author = "STDDN"
D.core_properties.subject = "推理耗时、空间交互重构与仿真保真度"


def span(p, t, size=11, bold=False, color=ink, cn="宋体", latin="Arial"):
    r = p.add_run(str(t))
    font(r, size, bold, color, cn, latin)
    return r


header = sec.header.paragraphs[0]
header.style = D.styles["Normal"]
header.paragraph_format.space_after = Pt(0)
span(header, "STDDN    /    人群仿真推理加速研究", 9, True, muted, "微软雅黑")
header.paragraph_format.tab_stops.add_tab_stop(Cm(14.15))
span(header, "\t实验记录   V17", 9, False, muted, "微软雅黑")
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


def para(t, lead="", size=11.25):
    p = D.add_paragraph()
    p.paragraph_format.line_spacing = 1.22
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
    p.paragraph_format.page_break_before = True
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
    pic = p.add_run().add_picture(str(args.fig / (name + ".png")), width=Cm(16.55))
    pic._inline.docPr.set("descr", desc)
    small(desc)


def table(headers, rows, width, txt=(0,), hi=(), size=9.5, pad=73):
    tab = D.add_table(rows=0, cols=len(headers))
    tab.alignment = TAlign.CENTER
    tab.autofit = False
    w = [Cm(16.7 * v / sum(width)) for v in width]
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


j = json.loads((args.base / "summary.json").read_text(encoding="utf8"))
main = j["main"]
m = main["overall"]
sc = main["scenes"]
ds = ["gc", "ucy", "eth", "hotel"]
labels = [s.upper() for s in ds]
dist = get_csv("distributions")
K = [
    "full",
    "paper",
    "risk",
    "early",
    "live",
    "fixed",
    "old",
    "spatial",
    "both_8",
    "both_12",
]
cn = dict(
    zip(
        K,
        [
            "原始逐帧",
            "早期固定缓存",
            "原风险预算",
            "分步工程版",
            "优化逐帧",
            "同间隔固定",
            "优化风险预算",
            "仅空间重构",
            "新版 8 帧",
            "新版 12 帧",
        ],
    )
)


def frac(b, k, which=main):
    return which["compare"][b + "-" + k]


def ratio(b, k, which=main):
    return f"{frac(b, k, which)['speed']:.2f}×"


def saving(b, k, which=main):
    v = frac(b, k, which)["saved"]
    return ("节时" if v > 0 else "多用时") + f" {abs(v):.2f}%"


def ms(k):
    return f"{m[k]['ms']:,.2f}"


def drift(k):
    return f"{m[k]['mm']:.6f}" if k == "spatial" else f"{m[k]['mm']:.3f}"


def quality(k, metric):
    return st.mean(float(v[metric]) for v in dist if v["method"] == k)


def drop(b, k):
    return f"{100 * (1 - m[k]['mm'] / m[b]['mm']):.2f}%"


def delta(b, k):
    return f"{m[k]['mae'] - m[b]['mae']:+.5f}"


def val(k, d, f="ms"):
    return sc[d][k][f]


old8 = frac("old", "both_8")
old12 = frac("old", "both_12")
D.add_paragraph("STDDN 推理加速：统一基线实验报告", style="Title")
para(
    f"在同一张 RTX 3090 上，新版每 8 帧校正一次历史特征，完成一段仿真平均用时 {ms('both_8')} 毫秒。与项目恢复的逐帧实现相比，加速 {ratio('full', 'both_8')}；与已做工程优化的逐帧实现相比，加速 {ratio('live', 'both_8')}。这两个倍数描述同一方案，参照对象不同。"
)
para(
    f"与优化后的原风险预算相比，新版 8 帧配置{saving('old', 'both_8')}，20 组计时中有 {old8['wins']} 组更快。更稳定的收益是轨迹对原模型的平均偏移从 {drift('old')} 毫米降至 {drift('both_8')} 毫米，降幅为 {drop('old', 'both_8')}。",
    "核心结论：",
)
caption("表 1  新版 8 帧配置相对不同参照的表现")
rows = []
for k in ["full", "paper", "risk", "live", "old"]:
    rows.append(
        [
            cn[k],
            ms(k),
            (
                f"{frac(k, 'both_8')['speed']:.3f}×"
                if k == "old"
                else ratio(k, "both_8")
            ),
            drift(k),
            {
                "full": "整套系统提升",
                "paper": "相对早期缓存",
                "risk": "含执行方式变化",
                "live": "相对强逐帧基线",
                "old": "新旧快速方案",
            }[k],
        ]
    )
table(
    ["参照方案", "参照耗时 / ms", "新版加速比", "参照偏移 / mm", "比较含义"],
    rows,
    [3.3, 3.25, 2.9, 3.25, 4.0],
    (0, 4),
    (3,),
    9.25,
    66,
)
fig(
    "01_runtime",
    "图 1  左图为四场景平均耗时，横轴取对数。右图为快速方案在各场景的进程中位数，横线覆盖五个独立进程的最小值至最大值。时间越短越好。",
)
sub("建议用于论文的主结果")
para(
    f"建议以“相对优化逐帧版本加速 {ratio('live', 'both_8')}，平均偏移 {drift('both_8')} 毫米”为主结论。把相对原始实现的整体倍数放在系统对照中。早期 9 倍来自另一次实验，不与本表连乘。相同历史调用帧的对照见第 7 节。"
)
small(
    "本报告只讨论 STDDN 闭环推理。主表耗时均指一段仿真，不含数据加载、离线训练和评测。轨迹偏移以原模型为参照，录像误差另见第 6 节。"
)

title("2  从整块复用到逐帧更新空间交互")
para(
    "两名行人原本相向行走，其中一人突然避让。若两人的交互特征仍沿用转向前的结果，解码器即便每帧运行，也可能继续依据过期关系作出反应。新版把空间交互和个人历史分开处理：前者按眼下的邻居计算，后者允许低成本近似。"
)
sub("空间分支：保留当前交互，减少重复运算")
para(
    "速度、加速度的模长和固定时间向量先进入线性编码。将连续仿射变换合并后，行人 i 的初始表示可写成一个常数项加上两个加权标量。每条邻接边都需要的接收者投影只计算一次，再与邻居投影和当前距离项相加。"
)
para(
    "每帧依据视野和距离选取当前邻居，在专用核函数中计算两层消息。第一层保留更新后的坐标和隐藏状态，第二层使用更新后的距离。存在障碍物时还计算对应支路。没有改主干权重，也没有把完整非线性替换成查表。"
)
small(
    "适用条件：固定权重、相同有序邻居和掩码。浮点运算顺序、距离并列和视野边界都可能带来细微差异。当前邻居搜索仍扫描全部候选，不能据此声称整体复杂度已降为线性。"
)
sub("历史分支：保存上一次精确值与轻量估计的差")
para(
    "设 h(t) 为原 LSTM 的历史特征，g(t) 为小网络根据最近 8 帧状态给出的估计。若最近一次精确校正发生在 r 帧，当前历史特征取："
)
pp = D.add_paragraph()
pp.alignment = Align.CENTER
span(pp, "ĥ(t) = g(t) + [h(r) − g(r)]", 15, True, blue, "宋体", "Cambria")
para(
    "在校正帧直接使用 h(r)，同时保存方括号内的残差。下一帧只更新 g(t)，无需读取未来行人轨迹。校正时刻为起始帧和绝对帧号能被 8 或 12 整除的帧，首段不一定正好满一个周期。这里的周期是预先设定的，不是风险分数自动学出的。"
)
sub("这项改动与原自刷新方法的关系")
para(
    "早期固定缓存和风险预算决定何时重算整块交互特征。新版把可复用的量缩小为历史残差，空间部分逐帧计算。因此两者是同一推理加速问题的两种实现，完整方案没有在旧风险开关上再叠加一次跳帧。"
)
para(
    "每个场景沿用种子 830 的历史代理，输入为 8 帧的二维位置、速度、加速度，共 48 个数，两个隐藏层各 96 维。主干冻结，但完整快速方案依赖已训练的代理。单独的空间重构不依赖代理。"
)
para(
    "例如 A 只见到 B，B 又能看见 C。即使 A 的直接邻居名单未变，C 的加速也会经 B 影响 A 的第二层输出。因此不能只凭邻居名单没变就判定旧交互特征仍然有效。",
    "为何保留两层消息？",
)
small(
    "实现定位：repair_v15.py、obstacle_v15.py、transport_v8.py 和 topology_v9.py。历史近似与校正沿用项目已有机制，本次新增的是统一对照与复核。"
)

title("3  实验对象与公平比较条件")
para(
    "在 GC、UCY、ETH、HOTEL 四段既有验证序列上分别运行完整闭环仿真。每个场景只加载一次主模型和历史代理，再逐方法复制未被改写的输入。固定权重、初始状态、目标、观测注入和计分范围，逐次核对注入的位置、速度和加速度。"
)
caption("表 2  主实验输入与实际工作量")
rows = []
for s in ds:
    v = main["meta"][s]
    rows.append(
        [
            s.upper(),
            str(v["start"]),
            str(v["shape"][0] - v["start"]),
            v["shape"][1],
            f"{sc[s]['full']['n']:,}",
            f"{sc[s]['old']['space']}",
            str(sc[s]["both_8"]["history"]),
        ]
    )
table(
    ["场景", "起始帧", "仿真步数", "行人槽位", "计分点", "风险编码", "8 帧校正"],
    rows,
    [2.2, 1.9, 2.5, 2.6, 2.35, 2.45, 2.7],
    size=9.2,
)
small(
    "槽位是输入张量可容纳的行人数，不代表同时在场人数。计分点是有效行人帧。风险编码指优化风险预算的整块编码次数；8 帧校正列仅统计完整 LSTM 次数，空间分支仍逐步运行。"
)
sub("硬件与计时")
para(
    "单张 RTX 3090（24 GB），Xeon Silver 4314，PyTorch 2.3.0a0，CUDA 12.4，批量 1，输入 FP32，PyTorch CPU 线程数 1。场景时间步长为 0.08 秒。主对照中，每个进程按轮换顺序对各方法预热和正式测量各一次，前后同步 GPU，计量整段墙钟时间。"
)
para(
    "计入仿真内的张量准备、CPU 调度、GPU 计算与图捕获回放。保留旧循环自带的进度显示。不计读取数据和权重、复制输入、预先合并权重与建表、指标计算和文件保存。所得结果适用于模型已加载时的仿真，不代表冷启动或纯 GPU 核函数时间。"
)
sub("三组实验分别回答什么问题")
rows = [
    ["主对照", "4 场景，每场景 5 进程，10 方法", "200", "完整系统和各阶段的相对收益"],
    [
        "同周期",
        "4 场景，每场景 5 进程，7 方法，每法计时 2 次",
        "280",
        "控制原 LSTM 调用帧后，比较缓存内容",
    ],
    [
        "入场注入",
        "4 场景，每场景 1 进程，10 方法",
        "0",
        "40 次独立质量检查，不提供测速结论",
    ],
]
table(
    ["组别", "结构", "正式计时", "用途"],
    rows,
    [2.25, 6.1, 2.2, 6.15],
    (0, 1, 3),
    size=9.3,
    pad=62,
)
para(
    "主对照和同周期组的每个场景取 5 个进程的时间中位数，同周期组先取进程内两次均值，再对四场景等权平均。加速比为参照平均时间除以候选平均时间。20 个配对仅用于判断计时稳定性，不能视作 20 个独立场景。"
)
small(
    "STDDN 论文附录 A.6 的 Latency 指 RTX 4090 上的单帧预测延迟。本报告测的是 RTX 3090 上整段仿真，不能用论文表格中的毫秒数直接相除。[[FN]]"
)

title("4  端到端耗时与基线拆解")
caption("表 3  每段仿真耗时，单位为毫秒。末列以本项目恢复版逐帧分支为参照")
rows = [[cn[k], *[f"{val(k, d):,.2f}" for d in ds], ms(k), ratio("full", k)] for k in K]
table(
    ["实现", *labels, "等权均值", "加速比"],
    rows,
    [3.42, 2.2, 2.2, 2.2, 2.25, 2.35, 2.0],
    hi=(8,),
    size=9.0,
    pad=54,
)
small(
    "分步工程版只在有活跃行人时编码，ETH 有 1,282 次编码和 1,451 个时间步。优化逐帧版保留全部时间步。两者与原始逐帧在本批四段上的位置及有效掩码均逐元素相同。"
)
fig(
    "02_paired",
    "图 2  同进程相对优化风险预算的节时百分比。空心圆是 5 次进程配对，实心菱形由两种方法的场景中位数计算。零线左侧比旧方案慢。",
)
para(
    f"旧循环与优化逐帧版分别耗时 {ms('full')} 和 {ms('live')} 毫秒，相差 {ratio('full', 'live')}。这是朝向计算、历史维护、调度、图回放和冗余计算裁剪的共同收益。旧风险预算也从 2,423.33 降至 321.86 毫秒，位置输出未变。",
    "为什么倍数相差很大？",
)
para(
    f"逐帧使用原 LSTM 时，仅重构空间计算可使耗时从 {ms('live')} 降到 {ms('spatial')} 毫秒，加速 {ratio('live', 'spatial')}，{frac('live', 'spatial')['wins']}/20 组更快。再加入 8 帧历史校正，耗时降至 {ms('both_8')} 毫秒。",
    "核心计算改动是否有效？",
)
para(
    f"本轮早期缓存相对恢复版逐帧加速 {ratio('full', 'paper')}，其中 GC 为 {frac('full', 'paper')['scene']['gc']['speed']:.2f}×。历史 GC 的 9.73× 来自 17.426 秒与 1.791 秒，单列为历史记录，不作为本次计算输入。",
    "原来的 9 倍在哪里？",
)

title("5  相对完整仿真的轨迹偏移")
para(
    "偏移度量加速实现对原模型行为的改变。全标签均值使用项目既有的到达后终点补齐规则。为排除补齐对结论的影响，另计算共同有效的行人位置、尾部误差和掩码变化。数值越小，仿真越接近完整模型。"
)
caption("表 4  轨迹偏移（毫米）与有效掩码变化")
rows = []
for k in ["paper", "old", "spatial", "both_8", "both_12"]:
    v = m[k]
    rows.append(
        [
            cn[k],
            drift(k),
            f"{v['matched_mm']:.5f}",
            f"{v['p99_mm']:.4f}",
            f"{v['peak_mm']:.4f}",
            v["mask_diff"],
        ]
    )
table(
    ["实现", "全标签均值", "共同点均值", "P99", "最大值", "掩码差 / 点"],
    rows,
    [3.3, 2.8, 2.9, 2.3, 2.7, 2.7],
    hi=(3,),
    size=9.3,
)
small(
    f"全标签共 {m['full']['n']:,} 点，十种方法均有效的交集为 {m['full']['matched_n']:,} 点。P99 先在各方法与原始逐帧共同有效的位置内计算，再对四场景平均；最大值取四场景最大单点。掩码差为与逐帧参照不一致的计分点总数。"
)
fig(
    "03_fidelity",
    "图 3  左图为各场景平均偏移，右图为 UCY 按仿真时间每秒分组的平均偏移。每个时间段内按有效行人帧计权，非正数不在对数轴上显示。",
)
sub("平均值没有体现的场景差异")
para(
    "8 帧配置在 GC、ETH 和 HOTEL 的平均偏移依次为 0.249、0.344 和 0.214 毫米，在 UCY 达到 2.294 毫米。四场景平均不足 1 毫米，不表示每个场景或每个行人的偏移都不足 1 毫米。"
)
para(
    "最大偏移发生在 UCY 第 414 帧的第 105 号槽位（从 0 计），约 27.816 毫米。该配置与逐帧模型有 2 处有效掩码不同，不能写成完全无损。12 帧配置把最大偏移增至 29.733 毫米。"
)
small(
    "定位数据：peaks.csv、per_frame.csv 与 main/ucy_0.npz。峰值只说明误差出现的位置，不足以判定某次避让、出场或邻居变化是原因。"
)

title("6  与真实录像相比，预测质量有何变化")
para(
    "前一节以完整模型为参照，这里改用真实行人位置。MAE 是全部有效标签上的二维欧氏距离均值；FDE 是每名行人最后一个有效标签时刻的位置误差均值。两者都对缺失预测使用目的地补齐。"
)
caption("表 5  对真实录像的误差与分布指标，四场景等权平均")
rows = []
for k in ["full", "paper", "old", "spatial", "both_8", "both_12"]:
    v = m[k]
    rows.append(
        [
            cn[k],
            f"{v['mae']:.5f}",
            f"{v['fde']:.5f}",
            f"{quality(k, 'ot_m2'):.5f}",
            f"{quality(k, 'mmd'):.5f}",
            f"{v['coverage']:.2f}%",
        ]
    )
table(
    ["实现", "MAE / m", "FDE / m", "OT / m²", "MMD", "原始覆盖率"],
    rows,
    [3.4, 2.55, 2.55, 2.45, 2.3, 2.8],
    hi=(4,),
    size=9.3,
)
small(
    "OT 采用平方欧氏代价和项目原有 Sinkhorn 求解器（正则系数 0.1，至多 100 轮）；MMD 沿用多尺度高斯核。两者只对超过 1 个有效标签的帧求平均，用已保存坐标在 CPU 离线复算，不计入速度。覆盖率指补齐前有有限预测的位置占比。"
)
caption("表 6  不同场景的录像 MAE，单位为米")
table(
    ["场景", "原始逐帧", "早期固定缓存", "优化风险预算", "新版 8 帧", "新版 12 帧"],
    [
        [
            s.upper(),
            *[
                f"{sc[s][k]['mae']:.5f}"
                for k in ["full", "paper", "old", "both_8", "both_12"]
            ],
        ]
        for s in ds
    ],
    [2.1, 2.55, 3.25, 3.25, 2.8, 2.75],
    size=9.2,
    pad=68,
)
sub("哪些结论成立")
para(
    f"8 帧配置相对优化风险预算的录像 MAE 变化为 {delta('old', 'both_8')} 米，相对完整模型则为 {delta('full', 'both_8')} 米。GC 上原风险预算的 MAE 更低；四场景平均 FDE 也是原风险预算更低。主要收益在还原原模型行为，不是提高所有预测指标。"
)
para(
    "以两人距离小于 0.5 米为一次近距离人对帧，在十种方法共同有效的点上比较。原始逐帧的误报和漏报为 1,087 和 481，优化风险预算为 1,152 和 476，新版 8 帧为 1,089 和 479。误报减少而漏报略增，不能据此宣称安全性全面提高。"
)
small(
    "连续多帧接近会重复计数，不能解释为独立碰撞事故。指标实现见 benchmark_state_v7.py、benchmark_v8.py 与 utils/metrics.py。表 5 的 OT 和 MMD 是本次新增的离线检查。"
)
if args.preview:
    D.core_properties.title = "Layout preview (not for reporting)"
    D.save(args.out)
    raise SystemExit

same = j["matched"]
a = same["overall"]
entry = j["entry"]["overall"]
title("7  相同校正时刻下，整块缓存与新版的差别")
para(
    "风险预算的检查间隔因场景而异。如果它比新版更少调用 LSTM，轨迹偏移的差异可能只是因为校正频率不同。为排除这一解释，追加了同周期对照，让两种方法使用相同的执行框架和完全相同的 LSTM 调用帧。"
)
caption("表 7  同周期补充实验。每种配置单独实测，时间不与表 3 混用")
keynames = [
    ("live", "逐帧重算"),
    ("features_4", "整块缓存 4 帧"),
    ("features_8", "整块缓存 8 帧"),
    ("both_8", "新版 8 帧"),
    ("features_12", "整块缓存 12 帧"),
    ("both_12", "新版 12 帧"),
]
table(
    ["配置", "时间 / ms", "相对逐帧", "偏移 / mm", "最大值 / mm", "录像 MAE / m"],
    [
        [
            label,
            f"{a[k]['ms']:.2f}",
            ratio("live", k, same),
            f"{a[k]['mm']:.3f}",
            f"{a[k]['peak_mm']:.3f}",
            f"{a[k]['mae']:.5f}",
        ]
        for k, label in keynames
    ],
    [3.55, 2.3, 2.4, 2.55, 2.9, 3.0],
    hi=(3,),
    size=9.1,
    pad=63,
)
fig(
    "04_clock",
    "图 4  左图为每段平均耗时，右图为相对完整逐帧模型的平均偏移。灰色为整块缓存，蓝色与绿色为两档历史校正。两图越短越好。",
)
for n in [8, 12]:
    b, k = f"features_{n}", f"both_{n}"
    f = frac(b, k, same)
    para(
        f"相对同周期整块缓存，新版{saving(b, k, same)}，20 组配对中有 {f['wins']} 组更快。平均偏移由 {a[b]['mm']:.3f} 降至 {a[k]['mm']:.3f} 毫米，下降 {100 * (1 - a[k]['mm'] / a[b]['mm']):.2f}%。",
        f"{n} 帧对照。",
    )
para(
    f"每 4 帧刷新整块特征是更密集的简单对照。新版 8 帧相对它{saving('features_4', 'both_8', same)}，两者偏移分别为 {a['both_8']['mm']:.3f} 和 {a['features_4']['mm']:.3f} 毫米。"
)
small(
    "本组控制了完整历史调用的时间点，但同时改变了空间计算和校正帧之间的历史更新方式。它能检验组合方案，不能把全部改善都归因于单个组件。"
)

title("8  更换观测规则与迁移模型后的适用范围")
para(
    "主实验在记录中有效且尚未进入预测范围的观测窗内注入状态。另一组仅在行人进入场景时注入，不在整段观测窗内覆盖模型输出。两组均使用各自的完整逐帧结果作为偏移参照，并保持同一组权重。"
)
caption("表 8  同一方案在两种观测协议下的质量。入场组不用于速度比较")
ks = ["full", "paper", "old", "spatial", "both_8", "both_12"]
table(
    ["实现", "观测窗偏移 / mm", "入场偏移 / mm", "观测窗 MAE / m", "入场 MAE / m"],
    [
        [
            cn[k],
            f"{m[k]['mm']:.4f}",
            f"{entry[k]['mm']:.4f}",
            f"{m[k]['mae']:.5f}",
            f"{entry[k]['mae']:.5f}",
        ]
        for k in ks
    ],
    [3.1, 3.6, 3.3, 3.6, 3.1],
    hi=(4,),
    size=9.2,
    pad=71,
)
para(
    f"仅入场注入时，优化风险预算与新版 8 帧的平均偏移分别为 {entry['old']['mm']:.3f} 和 {entry['both_8']['mm']:.3f} 毫米。这一条件下，8 帧配置的录像 MAE 反而比优化风险预算高 0.00806 米。因此，轨迹偏移的改善能保留，录像准确度的优势不能外推。"
)
sub("前期的 34 段验证与跨模型结果")
para(
    "此前 34 段同周期对照中，完整空间计算配 8 帧历史校正的平均偏移为 0.4566 毫米，一阶校正版为 0.4810 毫米，26 段偏移降低。但最大共同有效点偏移从 25.85 增至 27.82 毫米。重叠窗口和同源录像不能当作独立样本，也不能替代本轮对原始实现的直接计时。"
)
caption("表 9  仅迁移“按当前有效邻居计算”的既有结果")
table(
    ["模型与设备", "GC 节时", "UCY 节时", "成立范围"],
    [
        ["SPDiff，RTX 3090", "12.18%", "4.15%", "试训权重，两批 20 组坐标与掩码一致"],
        [
            "TEC-RL，单线程 CPU",
            "4.60%",
            "3.53%",
            "示范权重，20 个窗口最大偏移约 0.107 mm",
        ],
    ],
    [4.4, 2.3, 2.55, 7.45],
    (0, 3),
    size=9.3,
    pad=74,
)
para(
    "SPDiff 上另加历史代理后，GC、UCY 只再节省 0.79% 和 0.56% 的时间。UCY 有两组参考轨迹已经失稳，另有两组在参考误差较低时代理方案失稳。跨模型证据仅支持按有效邻居计算，不支持历史代理、专用内核或完整方案无缝迁移。"
)
small(
    "表 9 和 34 段比较来自前期 V16、V15 归档，已重新做离线复核，本轮没有重训或重复计时这两种其他模型。详见 TASK1_V15.md、TASK1_V16.md。"
)

title("9  论文实验章节的建议写法")
para(
    "建议题目：面向闭环人群仿真的逐帧空间交互重构与历史残差校正。研究问题是如何在有限的仿真时间内保留当前交互关系，并限制跨帧复用导致的轨迹漂移。"
)
sub("方法段落")
para(
    "闭环人群仿真中，跨帧缓存可以减少交互网络调用，却可能让当前动作依赖过期的邻域信息。本文区分空间交互与个体历史的更新需求。空间分支按当前帧重建邻域，将连续线性变换预先合并，在有效边上执行两层非线性消息传递。历史分支逐帧估计个体运动表示，并周期性地用原历史编码器校正残差。该方案保持预训练主干权重和运动更新方程不变。"
)
sub("主实验段落")
para(
    f"在四个场景、单卡 RTX 3090 和相同观测协议下，优化逐帧基线的平均仿真耗时为 {ms('live')} 毫秒。采用逐帧空间计算和 8 帧历史校正后，平均耗时降至 {ms('both_8')} 毫秒，对应 {ratio('live', 'both_8')} 的加速。相对优化风险预算，平均轨迹偏移由 {drift('old')} 降至 {drift('both_8')} 毫米，最大共同有效点偏移由 {m['old']['peak_mm']:.2f} 降至 {m['both_8']['peak_mm']:.2f} 毫米。与真实录像比较，完整逐帧和本文方案的 MAE 分别为 {m['full']['mae']:.5f} 和 {m['both_8']['mae']:.5f} 米。"
)
sub("讨论段落")
para(
    f"控制原 LSTM 在相同帧运行后，8 帧新版比整块缓存的平均偏移低 94.48%，说明差异不能仅用校正频率解释。去掉历史近似、每帧运行原始 LSTM 后，空间重构仍获得 {ratio('live', 'spatial')} 的端到端加速，平均轨迹偏移为 {drift('spatial')} 毫米。8 帧配置与优化风险预算的平均耗时接近，但在 GC 和 HOTEL 上分别慢 15.05% 和 13.77%，在 UCY 和 ETH 上分别节时 3.76% 和 12.46%。12 帧配置平均{saving('old', 'both_12')}，但仅 {old12['wins']}/20 组计时更快。去掉 ETH 后，12 帧和 8 帧配置分别比优化风险预算多用时 4.48% 和 8.72%。平均节时依赖场景构成。"
)
sub("需要保留的反例与限制")
para(
    "四段主场景中，工程版固定时钟与优化风险预算给出的坐标一致。这削弱了“风险分数本身带来主要收益”的解释。工程版固定时钟的间隔为 GC 和 UCY 各 24 帧，ETH 16 帧，HOTEL 64 帧。不能用 8、8、9 轮换缓存与长周期风险预算的速度差来单独证明自适应触发的价值。"
)
para(
    "四个场景参与过方法开发，每个场景只有一份主序列和一组主干权重。五次进程重复衡量运行时间波动，不能证明跨场景统计显著性。历史代理的训练和一次性预处理成本不在主表内。"
)
small(
    "推荐正文保留表 3、表 4、表 5 和表 7；工程细节、跨协议与迁移结果放在补充材料。对外发表前应依实际写作补齐数据许可、引用和作者信息。"
)

title("10  数据、复核和复现实验")
para(
    "主实验及补充实验合计 44 个独立进程，执行 860 次仿真。其中 480 次为正式计时，340 次用于预热，40 次仅检查入场观测协议下的质量。每组保留首进程坐标，合计 108 条方法与场景轨迹；其余进程保留计时样本、指标和配置。"
)
caption("表 10  研究包中的文件对应关系")
table(
    ["需要查找的内容", "文件或路径", "用途"],
    [
        [
            "主表与对比",
            "metrics.csv、comparisons.csv",
            "查各场景指标、加速比、节时和配对胜次",
        ],
        ["逐次计时", "samples.csv", "按 phase 筛选组别，round ≥ 0 才是正式计时"],
        ["场景分布指标", "distributions.csv", "按帧计算的 OT、MMD 汇总和有效帧数"],
        [
            "轨迹案例",
            "peaks.csv、per_frame.csv",
            "最大点的位置与每帧偏移，可重画时间曲线",
        ],
        [
            "原始轨迹",
            "raw/main、raw/entry、raw/matched",
            "含坐标和标签的 NPZ 以及对应 JSON",
        ],
        ["论文插图", "figures/", "英文 PDF、SVG 与 600 dpi PNG"],
        [
            "程序与版本",
            "repo/、source.bundle",
            "源码、复核程序、运行协议和可离线读取的历史",
        ],
    ],
    [3.35, 6.2, 7.15],
    (0, 1, 2),
    size=9.35,
    pad=78,
)
sub("复核已保存的数据")
para(
    "从研究包内的 repo 目录执行以下命令。第一条仅需 Python；第二条还需 NumPy，按坐标复查共同有效点、轨迹偏移和人对计数。第三条用原评测函数重新计算分布指标，需要 CPU 版 PyTorch 等依赖。"
)
for command in [
    "python scripts/verify_v17.py",
    "python scripts/verify_v17.py --traces ../raw",
    "python scripts/quality_v17.py --traces ../raw --out ../recheck",
]:
    pp = D.add_paragraph()
    pp.paragraph_format.space_after = Pt(3)
    span(pp, command, 10, False, blue, "宋体", "Consolas")
sub("重新做 GPU 实验")
para(
    "先按研究包中的 README 恢复模型、缓存与依赖，再执行 run_v17.sh 和 matched_v17.sh。两个脚本使用同一个新输出目录，依次运行，不要并行争用 GPU。保留完整输出，核对 4 个场景的场景指纹、主干权重和历史代理权重后再比较时间。"
)
small(
    "代码基线 c606c98，统一入口 0cccd1f，空帧断言修订及同周期对照 e93fb43。前两个进程使用初版入口，之后仅调整中间工程版的计时后断言，允许 ETH 空帧不编码。模型、计时逻辑与评分规则未改变。"
)
small(
    "表格和曲线均由原始记录生成。实验数据包含第三方权重、录像衍生轨迹与预处理缓存，限研究复核使用，公开分发前应另行核对许可。"
)
D.save(args.out)
