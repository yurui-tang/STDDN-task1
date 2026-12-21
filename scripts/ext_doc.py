"""Build an editable Chinese supplement from reviewed plain markdown, one section per page."""
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pathlib import Path
import sys,re


def tint(c):return RGBColor.from_string(c)

def font(r,size,color='1E3243',bold=False):
    r.font.name='Arial';r.font.size=Pt(size);r.font.bold=bold;r.font.color.rgb=tint(color)
    r._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Microsoft YaHei')
    return r


def para(parent,text,size=10.2,ink='1E3243',bold=False,before=0,after=7,line=1.26,style=None):
    p=parent.add_paragraph(style=style)
    fmt=p.paragraph_format;fmt.space_before=Pt(before);fmt.space_after=Pt(after);fmt.line_spacing=line
    for i,chunk in enumerate(text.split('**')):
        if chunk:font(p.add_run(chunk),size,ink,bold or i%2==1)
    return p


def table(rows):
    data=[[c.strip() for c in line.strip('|').split('|')] for line in rows if not line.startswith('|---')]
    n=len(data[0]);t=doc.add_table(rows=0,cols=n);t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
    w=[1.2]+[1.]*(n-1)
    if n==2:w=[1,3.8]
    if n==3:w=[1.5,2,2]
    if n>=4:w[0]=1.28
    for col,v in zip(t.columns,w):col.width=Cm(16.72*v/sum(w))
    for i,row in enumerate(data):
        line=t.add_row();pr=line._tr.get_or_add_trPr();pr.append(OxmlElement('w:cantSplit'))
        if not i: pr.append(OxmlElement('w:tblHeader'))
        assert len(row)==n
        for j,(c,txt) in enumerate(zip(line.cells,row)):
            c.width=Cm(16.72*w[j]/sum(w));c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'183F55' if i==0 else ('E3F3EF' if row[0]=='V22' else ('F0F5F8' if i%2 else 'FAFCFD')));c._tc.get_or_add_tcPr().append(shade)
            p=c.paragraphs[0];p.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 or n==2 else WD_ALIGN_PARAGRAPH.CENTER
            fmt=p.paragraph_format;fmt.space_before=Pt(3.4);fmt.space_after=Pt(3.4);fmt.line_spacing=1.08
            font(p.add_run(txt),8.8 if n<7 else 8.25,'FFFFFF' if i==0 else '1A3545',not i or j==0)
    para(doc,'',3,after=0)


src,fig,dest=map(Path,sys.argv[1:4]);doc=Document();sec=doc.sections[0]
sec.page_width=Cm(21);sec.page_height=Cm(29.7);sec.left_margin=sec.right_margin=Cm(2.1)
sec.top_margin=Cm(2.12);sec.bottom_margin=Cm(1.88);sec.header_distance=Cm(1.03);sec.footer_distance=Cm(.96)
ns=doc.styles['Normal'];ns.font.name='Arial';ns.font.size=Pt(10)
font(sec.header.paragraphs[0].add_run('STDDN    /    V22                                    CLOSED-LOOP SIMULATION      •      EXPERIMENTAL SUPPLEMENT'),8,'3D6778',True)
fp=sec.footer.paragraphs[0];fp.alignment=WD_ALIGN_PARAGRAPH.RIGHT
font(fp.add_run('V22    /    补充实验与论文口径                         '),8,'456776')
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');fp._p.append(field)
lines=src.read_text(encoding='utf-8-sig').splitlines();idx=0;page=0
while idx<len(lines):
    s=lines[idx].strip();idx+=1
    if not s:continue
    if s.startswith('# '):
        page+=1
        top=para(doc,'SUPPLEMENT    /    %02d'%page,8.6,'00796D',True,after=3)
        if page>1: top.paragraph_format.page_break_before=True
        para(doc,s[2:],19,'163F55',True,after=10,style='Heading 1');continue
    if s.startswith('## '):para(doc,s[3:],12,'066D68',True,before=4,after=4,style='Heading 2');continue
    if s.startswith('|'):
        buf=[s]
        while idx<len(lines) and lines[idx].startswith('|'):buf.append(lines[idx]);idx+=1
        table(buf);continue
    if s.startswith('!['):
        cap,name=re.match(r'!\[(.*)\]\((.*)\)',s).groups()
        p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_after=Pt(2);p.paragraph_format.space_before=Pt(3)
        p.add_run().add_picture(str(fig/Path(name).name),width=Cm(15.85))
        para(doc,cap,8.45,'456776',after=6);continue
    if s.startswith('> '):para(doc,s[2:],9,'496477',after=5);continue
    para(doc,s)
doc.core_properties.title='STDDN V22 | 补充实验与投稿证据';doc.core_properties.author='STDDN research project';dest.parent.mkdir(parents=True,exist_ok=True);doc.save(dest)
print(page,'sections',dest)
