"""Produce a Chinese paper-writing reference from the archived V20 JSON/CSV and plots."""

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
D.core_properties.title = "STDDN 人群仿真推理加速：历史增量校正与推理保真度"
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
header.paragraph_format.tab_stops.add_tab_stop(Cm(13.1))
span(header, "\t实验记录   V18–V21", 9, False, muted, "微软雅黑")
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


j = json.loads((args.base / "summary.json").read_text(encoding="utf8"))
s = j["results"]
stats = j["stats"]
dev = ["gc", "ucy", "eth", "hotel"]
cs = get_csv("comparisons")
events = get_csv("behavior")
mech = get_csv("interaction")
act = get_csv("active")
lag = get_csv("diagnostics")


def avg(ph, k):
    return s[ph]["average"][k]


def comp(ph, k, ref="base"):
    return next(
        r
        for r in cs
        if r["phase"] == ph and r["candidate"] == k and r["reference"] == ref
    )


def row(ph, d, k):
    return s[ph]["recordings"][d][k]


def mm(ph, k):
    return avg(ph, k)["mm"]


def pc(ph, k, ref="base"):
    return 100 * (1 - mm(ph, k) / mm(ph, ref))


def rate(ph, k, ref="live"):
    return avg(ph, ref)["ms"] / avg(ph, k)["ms"]


def ev(ph, k, name="xor", r=0.5, rule="all"):
    return sum(
        int(x[name])
        for x in events
        if x["phase"] == ph
        and x["method"] == k
        and float(x["radius"]) == r
        and x["rule"] == rule
    )


def call(ph, k):
    return avg(ph, k)["calls"]


def num(a):
    return f"{a:.3f}"


def smallnum(a):
    return f"{a:.5f}"


D.add_heading("STDDN 推理加速：历史增量校正与保真度", 0)
para(
    "值得继续研究的部分，是在不增加原历史网络调用的前提下，让快速仿真更忠实地保留原模型的行为。结果不支持把新版本写成又一次大幅提速。",
    "核心判断。",
)
sub("原方法保留了什么，新方法改了什么")
para(
    "以前省时间主要靠隔几帧重算一次。现在每步都根据当前位置、速度和加速度更新人与人的交互，个人历史则隔八步精确校正。这次把一对历史窗口换到同一个新坐标系，再向原网络查询，让轻量网络学习两帧之间的输出差。部署时只传递会影响动作解码器的增量。"
)
caption("表 1　同一批次内比较，均值按场景或文件等权")
rows = []
for ph, label in [
    ("lmain", "原四段，观测窗"),
    ("uo", "新九段，观测窗"),
    ("uo_entry", "同九段，仅入场"),
]:
    rows.append(
        [
            label,
            num(mm(ph, "base")),
            num(mm(ph, "lift")),
            f"{pc(ph, 'lift'):+.2f}%",
            f"{comp(ph, 'lift')['lower_drift']}/{len(s[ph]['recordings'])}",
        ]
    )
table(
    ["组别", "V17 / mm", "V20 / mm", "偏移降低", "改善文件"],
    rows,
    [33, 17, 17, 17, 16],
    hi=(1,),
    size=10,
)
small(
    "偏移是相对优化逐帧仿真的平均位置差，缺失时用目的地补齐。正值表示下降。外部九段来自同系列单向通道实验，不能当成九座城市。"
)
para(
    "观测窗表示新行人在观测期内连续使用给定状态；仅入场表示入场后立刻由模型滚动。两组都给定目的地，后者也不是对未知目的地的预测。"
)
sub("给导师的简要说明")
para(
    f"原来我在研究多久刷新一次。现在我进一步研究哪些内容必须每一步更新，哪些内容即便不传也不会改变动作。原四段上，完整方案相对优化后的逐帧模型约 {rate('lmain', 'lift'):.2f} 倍快。新九段有观测窗时，相比上一个快速方案，轨迹偏移减少约七成。只给入场状态时 V20 反而退步。随后单独补学刚入场时的历史变化，在另外十个后续时段中，V21 比 V17 的偏移降低 50.94%，没有拿原九段重选方法。"
)
sub("论文建议")
para(
    "建议以“面向闭环人群仿真的空间逐步更新与历史增量校正”为主线。重点解释不完整历史对校正的影响。风险打分、位移损失和直接小维训练放到对照实验，不把它们各自包装成一个创新点。"
)
small(
    "阅读顺序：第 01–04 节为方法与机制，05–09 节为外部验证与消融，10–12 节为计时、创新评审和复核，13–14 节为短历史补充试验和独立计时。"
)

title("01　模型在每一步究竟做了什么")
para(
    "以一名行人为例。即便他自己匀速走，旁边也可能有人突然靠近。如果把上一帧的全部信息直接抄过来，仿真就看不到这个变化。反过来，他近八帧的运动历史有七帧与上一次重叠，不一定需要每次都跑完整的循环网络。"
)
caption("表 2　四个阶段属于同一条推理研究线")
table(
    ["阶段", "空间交互", "历史信息", "本轮定位"],
    [
        ["早期缓存", "整块保留", "与空间共同刷新", "旧速度对照"],
        ["V17", "按当前图逐步算", "既有轻量代理加八帧校正", "本轮改进起点"],
        ["V18", "沿用 V17", "用动作与位移监督代理", "未通过外部检验"],
        ["V19", "沿用 V17", "配对坐标变换、直接小维训练", "四段只赢两段"],
        ["V20", "沿用 V17", "全维训练、部署折叠、八帧校正", "九段窗口主试验"],
    ],
    [14, 23, 37, 26],
    txt=(0, 1, 2, 3),
    hi=(4,),
)
sub("一帧的计算顺序")
para(
    "先用当前状态选择邻居，保留空间网络的非线性消息和坐标更新。空间计算沿用已有的参数合并与专用实现。这不是只查一次邻居，也不是本轮重新发明的图卷积。"
)
para(
    "首帧及仿真数组帧号为 8 的倍数时，运行原 LSTM，记录精确历史与轻量历史之间的差。下一次校正前，用当前轻量输出加上这个差。校正时不看未来的运动结果。目的地、入场信息和观测窗是仿真协议提供的条件。"
)
para(
    "把当前空间状态和校正后的历史一起送往原动作解码器，加上目标力，依次更新加速度、速度和位置。下一帧用模拟后的新状态继续计算，因此一次小误差可能改变之后的邻居关系。"
)
sub("训练和推理分开算")
para(
    "原 STDDN 主干和解码器权重冻结。四套场景配置各取三个训练片段，共得到 124,947 个符合连续性要求的配对终点，窗口彼此重叠。微调的是额外轻量网络，不是给 STDDN 的训练过程加速。"
)
small(
    "外部迁移固定使用 ETH 主干与 ETH 学生，不在外部文件上拟合。没有修改其他模型的结构，也没有为大论文的另一研究方向添加模块。"
)

title("02　哪些历史信息可以删掉")
para(
    "原历史网络输出的是一串特征。解码器不会逐个直接使用它们，而是先乘一个矩阵，再与空间信息合并。能在这一步得到相同结果的两串特征，对后面的动作计算就是等价的。"
)
sub("两个可以严格说明的消除操作")
para(
    "设原历史编码为 L，轻量网络为 P，r 是最近的校正帧，t 是当前帧。锚定近似是 L(r) + P(t) − P(r)。P 的末层无论加上什么固定偏置，两次相减都抵消。这个结论只对成对校正成立，不能将去偏置的学生拿去独立预测。",
    "时间维。",
)
para(
    "记 W 为动作层读取历史信息的权重。只要 W 乘出来相同，就无须恢复原特征的全部坐标。把 W 分别与原历史网络及轻量网络的最后一层预先合并，部署时直接传递 W L(r) + W P(t) − W P(r)。其他输入、空间计算和目标力不变。",
    "通道维。",
)
rank = get_csv("rank")
caption("表 3　从四个真实检查点提取的矩阵秩")
table(
    ["场景", "循环隐维", "历史输出", "部署宽度", "宽度减少", "最小奇异值"],
    [
        [
            x["scene"].upper(),
            x["hidden"],
            x["output"],
            x["rank"],
            f"{100 * (1 - int(x['rank']) / int(x['output'])):.0f}%",
            f"{float(x['sigma_min']):.4f}",
        ]
        for x in rank
    ],
    [18, 15, 16, 16, 16, 19],
    size=9.6,
)
small(
    "最小奇异值取自 W 与教师末层权重的乘积。宽度减少不是全模型参数量或执行时间按同比例减少。"
)
sub("为什么不直接只学小维度")
para(
    "小维度足够用于部署，不意味着它是最合适的训练目标。先学习完整历史，再压缩，能让共享的隐藏层受到更多方向的监督。直接学小维度则只关注部署输出。两者没有普遍优劣，必须保留同训练预算对照。"
)
para(
    "若要求对任意循环隐状态都精确保留第一层预激活，任何线性编码的宽度都不能低于表中的秩。实际运动可能只落在较小的集合上，不能据此说整个模型已达到压缩极限。"
)
small(
    "完整证明、充分必要条件和反例见 repo/docs/THEORY_V20.md。原始网络参数不变，部署改的是等价的矩阵表示。"
)

title("03　校正为什么有效，何时会失效")
para(
    "把轻量历史与原历史投影后的误差记作 e。直接用轻量网络，误差为当前的 e(t)；加上最近一次校正，误差变为 e(t) − e(r)。只有当前误差和锚点误差有足够多的共同部分，做减法才有帮助。"
)
para(
    "令 B 为锚点误差的平均平方长度，C 为两次误差的平均内积。完整校正优于直接替换的充要条件是 2C > B。仅凭“正相关”不够：如果锚点误差正好是当前的三倍，校正反而会使误差平方变成四倍。"
)
fig(
    "03_mechanisms",
    "图 1　左：与直接替换相比，V17 在动作可见通道上的误差平方降幅。右：全维坐标增强与自然训练的误差比，低于 1 表示增强更好。",
)
sub("用实际状态验证，而不是把公式当作结果")
para(
    "从四个开发文件和前十个外部文件提取 217,111 个可配对人帧，要求锚点至当前连续有效。V17 在 14 段 × 7 个滞后共 98 个分组中均降低局部误差平方。到第七步收益已明显变小。这些配对不含锚点缺席的新行人。该结果解释了为什么做校正，不能证明八帧是全局最优。"
)
para(
    "另用开发段的逐帧模拟位置回推运动窗口，仅作离线诊断。每段最多取 2,048 对，测试四种旋转和有无平移。变换后重新询问原 LSTM。ETH、HOTEL 和 UCY 的代理在变换后获益，GC 反而变差。原模型没有被假设为旋转等变。"
)
small(
    "离线诊断使用完整参考轨迹，不参与真实推理。近似误差与闭环轨迹偏移不同；这里的 98 个分组也不是 98 次独立实验。"
)

title("04　空间和历史不是两个随意拼接的模块")
para(
    "用同一套空间计算实现、同一组原历史网络调用时刻，只改变两件事：空间信息是否每帧更新，历史信息在非锚点是否加入轻量增量。四个开发文件中，每种组合运行原 LSTM 共 497 次。"
)
fig(
    "01_interventions",
    "图 2　两因素消融。纵轴是相对逐帧仿真的平均位置偏移。每个面板内，横轴区分是否更新空间信息，两条线区分是否校正历史。",
)
caption("表 4　四种配置的闭环偏移，单位 mm")
keys = ["base-block", "base-space", "base-history", "base"]
labels = ["两路都冻结", "只更新空间", "只校正历史", "两路都更新"]
table(
    ["配置", "四段观测窗", "四段仅入场", "外部 A 观测窗", "外部 A 仅入场"],
    [
        [name] + [num(mm(ph, k)) for ph in ["main", "entry", "held", "held_entry"]]
        for k, name in zip(keys, labels)
    ],
    [23, 18, 18, 21, 20],
    hi=(3,),
)
sub("进一步检查同一步的动作输出")
para(
    "固定当前状态，把空间或历史增量分别加入、共同加入，并与两者都不加入对比。如果四次输入都在同一段线性区域，两种增量对动作的影响可相加；跨越激活门限时则可能无法相加。"
)
para(
    "在 31,136 个开发人帧中，5,652 个出现非零的动作交叉项，约占 18.2%。用两种方式独立计算激活区间的重叠长度，都能复核四次前向的混合差。其余样本不应被说成也有强烈的非线性耦合。"
)
small(
    "四分支局部试验固定教师状态；上表各分支独立闭环。范数本身是非线性的，不能仅凭上表反推出动作交叉项。"
)
title("05　先后验证了三种想法，保留失败记录")
para(
    "三轮各自先确定主方案、文件清单和判定条件，再查看对应的新文件结果。必须同时降低等权平均偏移，并在严格多数文件中胜过 V17。已经看过的文件再次使用时，只作探索分析。"
)
caption("表 5　各轮首次外部检验，单位 mm")
table(
    ["主候选", "文件组", "V17", "候选", "较优文件", "结果"],
    [
        [
            k,
            g,
            num(mm(ph, "base")),
            num(mm(ph, m)),
            f"{comp(ph, m)['lower_drift']}/{len(s[ph]['recordings'])}",
            v,
        ]
        for k, g, ph, m, v in [
            ("V18 位移矩", "A，六段", "held", "impulse", "未通过"),
            ("V19 直接小维", "B，四段", "qfinal", "orbit", "未通过"),
            ("V20 全维再折叠", "C，九段", "uo", "lift", "通过"),
        ]
    ],
    [27, 18, 13, 13, 15, 14],
    txt=(0, 1, 5),
    hi=(2,),
)
sub("第一轮：让代理直接对动作和位移负责")
para(
    "把原解码器冻结，比较只学特征、增加加速度监督、再加位移矩三种等预算训练。后者对七次动作偏差按 7 到 1 加权，近似它们在延迟积分下的位移影响。开发四段上偏移从 0.775 降至 0.546 mm，但低于只学加速度的收益；换到外部 A 组则六段全输。"
)
caption("表 6　重复轻量训练，位移矩仍未显示额外优势")
r = []
for ph, tag in [("main", "开发"), ("held", "外部 A")]:
    for i in (1801, 1802, 1803):
        key = ph if i == 1801 else ("seed" if ph == "main" else "held") + str(i)
        r.append(
            [tag, str(i)] + [num(mm(key, k)) for k in ["feature", "force", "impulse"]]
        )
table(
    ["组别", "种子", "仅特征", "加速度", "加速度＋位移矩"],
    r,
    [17, 16, 19, 19, 29],
    pad=54,
)
sub("第二轮：只预测解码器可见的特征")
para(
    "B 组中，直接小维训练的轨迹偏移平均降低 70.2%，但只在 bottleneck 和 corner 两段改善。030 与 corridor 两段反而退步，因此按预设规则仍判为未通过。完整维度训练的结果促成下一轮，但不能回头把它改成 B 组主方法。"
)
small(
    "三个种子共享主干与初始代理，不是三次独立训练原模型。A、B、C 三组不能合并为一次独立测试。"
)

title("06　第三轮：坐标变换有贡献，折叠不等于提精度")
para(
    "给同一段历史和它的锚点施加相同的旋转与平移。位置绕锚点旋转，速度和加速度只旋转。重新询问冻结教师，学习变化后的增量。这样训练的目的，是避免学生只在原采集区域、原行走方向上模仿得好。"
)
caption("表 7　等预算训练与部署对照，单位 mm")
r = []
for k, n in [
    ("base", "V17 原学生"),
    ("plain", "自然坐标，全维"),
    ("thin", "自然坐标，小维"),
    ("wide", "变换坐标，全维"),
    ("orbit", "变换坐标，小维"),
    ("lift", "全维训练后折叠"),
]:
    r.append(
        [n]
        + [
            num(mm(ph, k)) if k in s[ph]["average"] else "—"
            for ph in ["qmain", "qseen", "qfinal", "uo"]
        ]
    )
table(
    ["方案", "开发四段", "A，探索", "B，四段", "C，九段"],
    r,
    [34, 17, 17, 16, 16],
    hi=(3, 5),
    pad=57,
)
small(
    "前五行用于对照训练目标。最后一行是另一批部署验证。本表为观测窗条件，横线表示该组未另跑此部署形式，不能当成零。"
)
fig(
    "02_observation",
    "图 3　C 组九段按文件名排序。灰色为 V17，绿色为 V20，橙色为直接训练小维历史的对照。仅入场时不能沿用左图结论。",
)
para(
    "C 组中，完整维度训练的自然坐标与变换坐标对照由 1.555 降至 0.519 mm。折叠前后的偏移几乎相同。直接小维训练为 0.492 mm，优于预先选定的 V20。证据支持共同坐标变换与重新标注这一组合，不支持“先全维再折叠在所有数据上最优”。"
)

title("07　行为与边界：毫米差异是否值得关心")
para(
    "只看平均偏移，容易错过少量近距离事件。每帧在该实验组全部方法共同有效、未经补齐的行人中取无序人对，统计距离是否小于阈值。与逐帧模型判定不同才计作一次不一致。这里测的是模型行为保真，不是现实事故风险。"
)
caption("表 8　0.5 m 阈值，不一致的人对帧数")
rr = []
for ph, l, m in [
    ("main", "开发四段", "impulse"),
    ("held", "A 组", "impulse"),
    ("qfinal", "B 组", "orbit"),
    ("uo", "C 组", "lift"),
    ("uo_entry", "C 组仅入场", "lift"),
]:
    rr.append(
        [
            l,
            f"{ev(ph, 'live', 'pairs'):,}",
            f"{ev(ph, 'live', 'reference'):,}",
            str(ev(ph, "features_8")),
            str(ev(ph, "base")),
            str(ev(ph, m)),
        ]
    )
table(
    ["条件", "共同人对帧", "参考近距", "整块缓存", "V17", "本轮候选"],
    rr,
    [24, 21, 16, 14, 10, 15],
    pad=56,
)
small(
    "前两行候选为 V18，第三行为 V19，后两行为 V20。扩展统计见 behavior.csv，包含五个距离阈值、增加/遗漏以及剔除连续超过两秒近距片段的结果。"
)
fig(
    "04_behavior",
    "图 4　左：C 组观测窗，改变阈值。右：仅入场后固定步数的共同点偏移，部分早期点不属于主评分范围，仅作诊断。纵轴均为对数。",
)
para(
    "C 组有观测窗时，V20 的 42 次不一致中只有 3 次离阈值至少 1 mm，没有一次达到 1 cm。仅入场时不一致从 125 增至 303。入场后第七步的偏移从约 0.258 增至 0.447 mm。这提示问题很早就出现，尚不能证明只有一种原因。"
)

title("08　旧风险打分究竟有没有用")
para(
    "上轮比较风险策略和固定时钟，两者输出相同。这次只关掉风险阈值判断，保留缓存年龄、人员事件和检查机会。又把检查加密到原来的四倍，分开比较“多算了几次”和“选的时刻更好”。"
)
caption("表 9　四个开发段的旧控制器重放")
r = []
for k, n in [
    ("old-off", "原检查，关闭分数"),
    ("old", "原检查，启用分数"),
    ("old-dense-off", "加密检查，关闭分数"),
    ("old-dense", "加密检查，启用分数"),
]:
    r.append(
        [n, str(call("risk", k)), num(mm("risk", k)), smallnum(avg("risk", k)["mae"])]
    )
table(
    ["对照", "完整编码次数", "偏移 / mm", "录像误差 / m"],
    r,
    [40, 20, 20, 20],
    hi=(1, 3),
)
para(
    "原配置确实会改变结果，但只改变三个刷新时刻：GC 和 UCY 的第 48 帧、HOTEL 的第 7936 帧，均为零基帧号。ETH 不变。它们分别在起点后 23、23、31 帧，尚未到期。原检查间隔等于最长缓存年龄，其后到期刷新已覆盖大多数判断。"
)
caption("表 10　配平实际调用数后，分数调度与均匀机会调度")


def actrow(d, k):
    return next(i for i in act if i["scene"] == d and i["method"] == k)


r = []
for d in dev:
    x1, x2 = actrow(d, "exact"), actrow(d, "even")
    assert x1["calls"] == x2["calls"]
    r.append(
        [
            d.upper(),
            x1["calls"],
            num(float(x1["mm"])),
            num(float(x2["mm"])),
            "风险" if float(x1["mm"]) < float(x2["mm"]) else "均匀",
        ]
    )
table(
    ["场景", "各自调用", "风险 / mm", "均匀 / mm", "偏移更低"],
    r,
    [21, 18, 21, 21, 19],
    txt=(0, 4),
    pad=55,
)
para(
    "同为 269 次调用，加密风险平均 25.496 mm，均匀安排 24.015 mm。风险只在 ETH 上较好。提高刷新频率能改善保真，但没有证据说明原分数有稳定的额外价值。"
)
small(
    "均匀机会调度使用已记录的活跃时刻，只是离线反事实，不是可以提前知道未来的在线算法。原时钟的目标力记录方式也做了独立修正对照。"
)

title("09　写论文时应主动报告的边界")
caption("表 11　对逐帧仿真的偏移与对真实录像的误差")
r = []
for ph, tag in [("lmain", "开发"), ("uo", "C 观测窗"), ("uo_entry", "C 仅入场")]:
    for k, name in [("live", "逐帧"), ("base", "V17"), ("lift", "V20")]:
        v = avg(ph, k)
        r.append(
            [
                tag,
                name,
                num(v["mm"]),
                num(v["peak"]),
                smallnum(v["mae"]),
                smallnum(v["fde"]),
            ]
        )
table(
    ["条件", "方法", "偏移 mm", "峰值 mm", "MAE / m", "FDE / m"],
    r,
    [21, 13, 16, 16, 17, 17],
    txt=(0, 1),
    hi=(2, 5, 8),
    pad=56,
)
small(
    "峰值取共同存活点的最大位置差；MAE 和 FDE 依据标签范围和目的地补齐口径。不能用“偏移降低七成”替代“录像误差降低七成”。"
)
sub("跨轻量训练种子是否一致")
caption("表 12　同一 ETH 主干在 C 组的窗口评估，单位 mm")
r = []
for i, ph in enumerate(["uo", "uo1902", "uo1903"]):
    r.append(
        [
            str(1901 + i),
            num(mm(ph, "base")),
            num(mm(ph, "lift")),
            num(mm(ph, "orbit")),
            f"{pc(ph, 'lift'):.2f}%",
            comp(ph, "lift")["lower_drift"] + "/9",
        ]
    )
table(
    ["种子", "V17", "V20", "直接小维", "降低", "改善文件"],
    r,
    [15, 16, 16, 18, 16, 19],
    pad=56,
)
para(
    "前三轮外部检验均按原段开头最多 40 秒取样。不跨断点，每 0.08 秒一个位置，至少 32 个连续点。25 Hz 文件隔帧读取，16 Hz 文件按时间插值。双向及 uo 文件由厘米转米。提供片段终点，未输入外部墙体。"
)
para(
    "这些实验检验同一冻结模型换数据后的稳定性，不是把算法无缝移植到新网络。本轮没有重做 SPDiff 或注意力策略，也不应将早期局部迁移结果计为整套 V20 的验证。"
)
title("10　速度比较与瓶颈判断")
para(
    "以下均来自 V20 同批四个开发场景。单张 RTX 3090、FP32、批量 1。每场景五个独立进程，进程内各方法预热并轮换计时，取进程时间中位数，再对四场景等权。时间为一整段仿真的同步墙钟，不含训练、读取、建表、离线折叠和评分。"
)
caption("表 13　相同实现条件下的速度与保真度")
r = []
for k, n in [
    ("live", "强逐帧"),
    ("features_8", "整块缓存 8"),
    ("base", "V17"),
    ("wide", "全维未折叠"),
    ("orbit", "直接小维"),
    ("lift", "V20，8 帧"),
    ("lift-delta-16", "V20，16 帧"),
]:
    a = avg("lmain", k)
    r.append(
        [
            n,
            f"{a['ms']:.2f}",
            f"{rate('lmain', k):.2f}×",
            num(a["mm"]),
            num(a["p99"]),
            str(a["calls"]),
        ]
    )
table(
    ["配置", "时间 ms", "比逐帧", "偏移 mm", "P99 mm", "调用总数"],
    r,
    [26, 16, 13, 15, 15, 15],
    hi=(5,),
    pad=52,
)
fig(
    "05_runtime",
    "图 5　左：同进程相对逐帧模型的时间比，浅点为各进程，实心点为配对比值中位数。右：同四段的偏移。表内速度比由四段等权时间计算。",
)
para(
    "相比 V17，V20 整段多用时约 0.14%，20 个配对中 11 个更快，不能宣称进一步提速。四段等权偏移降低 21.81%，但只有 UCY 改善；剔除 UCY 后反而增加 40.09%。相比同周期整块缓存，四段偏移都降低，平均降幅 95.68%。"
)
small(
    "早期 7–10 倍是相对旧执行路径的历史值。V17 同机复核中，8、8、9 缓存对原始分支为 7.39 倍。这里的 2.64 倍参照已优化逐帧版，两种数字不能相乘或直接比较。"
)

title("11　原创性复审和投稿表述")
para(
    "建议开始写，但收窄主张。主要进展是针对同一份闭环仿真，把必须逐步更新的空间交互、可校正的历史增量和可以严格省掉的输出信息区分开，并在历史不完整的行人上检验如何修正。",
    "判断：",
)
caption("表 14　按已安装 CCF 思路评审量表复核，非官方评分")
table(
    ["概念维度", "权重", "分数", "理由"],
    [
        ["问题重要性", "20%", "4", "闭环误差会影响后续交互。"],
        ["相对原创性", "25%", "3", "残差、差分训练和投影已有先例。"],
        ["概念洞察", "20%", "4", "区分训练空间和动作可见空间。"],
        ["机制与逻辑", "20%", "5", "等价条件和线性接口下界范围明确。"],
        ["简洁与必要性", "10%", "4", "最终推理不叠加额外打分器。"],
        ["受众匹配", "5%", "4", "适合人群仿真和推理系统交叉读者。"],
    ],
    [27, 13, 12, 48],
    txt=(0, 3),
    size=9.5,
    pad=53,
)
para(
    "加权 3.95/5，早期项目记录为 3.80/5。相对原创性仍为 3/5。提升主要体现在机制和可证性，而不是发现了全新的残差算法。该量表来自单人审阅，不是独立专家共识或录用概率。"
)
sub("写作时必须主动比较的研究")
link(
    "STDDN，原论文与评价指标",
    "https://arxiv.org/abs/2604.02756",
    "。原模型提供运动网络、积分和评价任务，不是本工作的新增设计。",
)
link(
    "Delta Distillation，ECCV 2022",
    "https://arxiv.org/abs/2203.09594",
    "。已有轻模型学习特征差分，不能把差分蒸馏本身写成首创。",
)
link(
    "DiTFastAttn，§3.2",
    "https://arxiv.org/abs/2406.08552",
    "。已有“全量减轻量，再把残差加回”的做法，公式有直接重合。",
)
link(
    "RepVGG，CVPR 2021",
    "https://openaccess.thecvf.com/content/CVPR2021/html/Ding_RepVGG_Making_VGG-Style_ConvNets_Great_Again_CVPR_2021_paper.html",
    "。训练结构与部署结构分开、事后合并是已有原则。",
)
link(
    "Beyer 等，CVPR 2022",
    "https://openaccess.thecvf.com/content/CVPR2022/html/Beyer_Knowledge_Distillation_A_Good_Teacher_Is_Patient_and_Consistent_CVPR_2022_paper.html",
    "。师生使用一致变换已有先例。本文还须保证同一历史对共用变换，并对两个时刻重新查询。",
)
small(
    "额外图计算文献、问题编号及改判条件见 repo/docs/REVIEW_V20.md。检索为针对性核查，不能排除未覆盖的同期工作。"
)

title("12　实验复核与文件索引")
para(
    f"V18–V20 保存 {stats['records']} 份基准记录、{stats['traces']} 份首进程轨迹、{stats['formal']} 次正式计时。另有 {stats['schedule_rollouts'] + stats['active_rollouts']} 次调度重放。学生共更新 {stats['updates']:,} 步，保存 {stats['weights']} 份权重文件，含无需训练的代数导出。开发场景每组重复计时不等于增加了场景数。"
)
caption("表 15　建议从以下文件核查数据")
table(
    ["需要查什么", "压缩包内的位置"],
    [
        ["逐场景速度和质量", "tables/metrics.csv，samples.csv，comparisons.csv"],
        ["真实调用和人对事件", "tables/equivalence.csv，behavior.csv，onset.csv"],
        ["轨迹与停用评分对照", "raw/main，raw/lmain，raw/risk，raw/active"],
        ["外部 A、B、C 组", "raw/held，raw/qfinal，raw/uo 及对应入场组"],
        ["历史残差及动作交叉项", "tables/diagnostics.csv，interaction.csv，raw/mix"],
        ["接口维度与输入变换", "tables/rank.csv，counterfactual.csv"],
        ["代理训练与权重", "raw/collect，raw/weights，tables/training.csv"],
        ["独立验证与 GPU 复跑", "repo/scripts/audit_v20.py，run_v20.sh"],
        ["理论和前人差异", "repo/docs/THEORY_V20.md，REVIEW_V20.md"],
    ],
    [36, 64],
    txt=(0, 1),
    pad=68,
    size=9.5,
)
small(
    "第 13、14 节的补充试验请查 raw/late 和 tables/boundary.json。V21 的十段只检验质量，另在 ETH 开发片段单独计时。"
)
sub("复核顺序")
para(
    "先读研究包根目录说明。在 repo 目录运行 python scripts/audit_v20.py ../raw ../recheck --v17 ../previous。该步骤无需 GPU。若要独立复算接口秩和坐标变换诊断，请再运行 python scripts/probe_v20.py ../raw ../assets.tgz ../recheck。"
)
para(
    "对四个开发文件，V17 的逐帧、整块缓存和历史校正原始轨迹与本轮对应轨迹逐元素一致。统计阶段使用原始坐标重新核对平均偏移、掩码、终点和共同点峰值。主要指标对每个文件等权，行为事件按人对帧汇总。"
)
link(
    "外部数据来源：PedPy 固定版本",
    "https://github.com/PedestrianDynamics/PedPy/blob/088318d0eb821d5085b58948819cc8ddea5b6ea3/docs/source/notebooks/fundamental_diagram.ipynb",
    "。清单、单位和时段划分见四轮协议。研究包仅供内部复核，公开再分发前需核对数据和权重许可。",
)

title("13　短历史补充试验：新行人还没有上一段历史")
para(
    "设第 8 帧做过完整校正，一个人到第 11 帧才入场。第 12 帧计算他相对第 8 帧的变化时，网络面对的不是两段连续行走，而是从缺席槽位到两帧运动的变化。只在连续轨迹上学得好，并不保证此时仍然准确。"
)
para(
    "在 ETH 原有三个训练段，按照实际时钟和仅入场条件额外采集 12,387 对，其中 1,265 对当前不足八帧，670 对锚点时人还不在场。将训练对的四分之一换成这批数据。均匀组随机抽取，V21 专抽短历史。两组均从同一代理起步，各训练 6,000 步，部署不加判断器。"
)
boundary = json.loads((args.base / "boundary.json").read_text(encoding="utf8"))[
    "results"
]
bc = get_csv("boundary_compare")
caption("表 16　A、B 组原文件后续时段，十段等权；平均偏移，单位 mm")
r = []
for ph in ["entry1901", "entry1902", "entry1903", "window1901"]:
    group = "仅入场" if ph.startswith("entry") else "观测窗"
    g = next(t for t in bc if t["phase"] == ph and t["reference"] == "pool")
    r.append(
        [group + " " + ph[-4:]]
        + [num(boundary[ph][k]["mm"]) for k in ["base", "lift", "pool", "birth"]]
        + [f"{float(g['gain_pct']):+.2f}%", g["wins"] + "/10"]
    )
table(
    ["条件与种子", "V17", "V20", "均匀", "V21", "比均匀降低", "胜数"],
    r,
    [24, 12, 12, 12, 12, 17, 11],
    pad=53,
    size=9.25,
    hi=(0,),
)
small(
    "取第 40 秒至不足 80 秒，提前结束则截断。与首轮时段不重复，但可能存在相同参与者。观测窗单独核验。主候选和多数门槛见 V21_PROTOCOL.md。"
)
fig(
    "06_boundary",
    "图 6　左：三次仅入场和一次观测窗试验。右：固定逐帧参考状态时，不同历史条件下的动作均方根偏差，纵轴为对数。浅灰蓝表示 V17，绿色表示 V21。",
)
para(
    "主种子仅入场时，V21 相对 V17 降低 50.94%（10/10），相对 V20 降低 44.76%（9/10）。大部分收益来自引入仅入场配对。专抽短历史相对均匀抽取另降 3.30%，三次均只赢六段。有观测窗时反而比均匀组高 6.42%。"
)

title("14　短历史改动的收益、代价与独立计时")
para(
    "同一参考状态下只替换历史增量。所有方法共用当前空间交互和目标力。包含 3,110 个锚点缺席人帧、2,179 个锚点在场但历史不足的人帧，以及 198,820 个完整窗口。前两组不直接进入主评分，却可能改变后续状态。"
)
para(
    "与均匀组相比，V21 在锚点缺席时有样本的七个文件中动作偏差都更低，均方根从 0.00246 降到 0.00204 m/s²。完整窗口上十段都更差，从 0.000291 升到 0.000318 m/s²。短历史和完整历史存在取舍，不推荐一律切到 V21。"
)
para(
    "主种子仅入场时，各快速方案均调用原历史网络 473 次。V20 到 V21 的近距不一致数从 1,098 降至 604，共 8,348,429 人对帧；录像 MAE 仅从 0.74729 变为 0.74726 m。观测窗下峰值反而从 12.80 增至 22.32 mm。"
)
caption("表 17　仅 ETH 开发段，每种观测条件五个进程，预热后计时取中位数")
tm = get_csv("timing_eth")


def trow(mode, k):
    return next(v for v in tm if v["method"] == k and v["protocol"] == mode)


r = []
for k, label in [
    ("live", "逐帧"),
    ("base", "V17"),
    ("lift", "V20"),
    ("pool", "均匀重放"),
    ("birth", "V21"),
]:
    line = [label]
    for mode in ["entry", "window"]:
        v = trow(mode, k)
        line += [
            f"{float(v['ms']):.2f}",
            f"{float(v['speedup']):.2f}×",
            num(float(v["mm"])),
        ]
    r.append(line)
table(
    ["方案", "入场 ms", "倍数", "偏移 mm", "有窗 ms", "倍数", "偏移 mm"],
    r,
    [19, 14, 12, 14, 14, 12, 15],
    size=9.1,
    hi=(4,),
    pad=56,
)
x1, x2 = [trow(m, "birth") for m in ["entry", "window"]]
para(
    f"V21 比 V17 的耗时变化分别为 {float(x1['vs_base_pct']):+.2f}%、{float(x2['vs_base_pct']):+.2f}%，在五对计时中分别快 {x1['wins_base']} 次、{x2['wins_base']} 次。计时只回答这一个场景的开销，不代表外部十段。两者相比，V21 在 ETH 仅入场时偏移下降，有窗时却从 0.344 升至 0.464 mm。"
)
sub("论文可以写到哪一步")
para(
    "可以报告：训练时补入真实的入场过渡，能在不增加完整历史调用的情况下减轻部分闭环偏差。不能报告：所有场景均更快、所有模型都能直接用，或新方案已经消除了原九段的退步。"
)
small(
    "新增 40 份时段评估记录、10 份 ETH 计时记录和 10 份固定状态诊断；另训练六次学生，共 36,000 步。数据见 tables 下的 boundary、strata 和 timing_eth 系列文件。"
)
D.save(args.out)
