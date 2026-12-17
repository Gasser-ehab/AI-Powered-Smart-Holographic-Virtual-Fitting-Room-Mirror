r"""Build the IEEE-style two-column paper (Word, then PDF) from documentation/paper_draft.md.

    pip install python-docx pywin32          (document tools; not needed by the project itself)
    python scripts\make_paper_figures.py     (first, if results changed)
    python scripts\build_paper.py            -> documentation/paper/ICE354_paper.docx and .pdf

The Markdown file is the only place to edit text. The PDF step needs Microsoft Word; without it only .docx is written.
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

DOC = Path(__file__).resolve().parents[1] / "documentation"
SRC, OUT = DOC / "paper_draft.md", DOC / "paper" / "ICE354_paper.docx"
FONT, COL = "Times New Roman", 8.86
ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
UNNUMBERED = {"Acknowledgment", "Author Contributions", "References"}


def style(doc, name, size, bold=False, italic=False, before=0, after=0, align=AL.JUSTIFY, caps=False, keep=False):
    st = doc.styles[name]
    st.font.name, st.font.size, st.font.bold, st.font.italic = FONT, Pt(size), bold, italic
    st.font.color.rgb, st.font.small_caps = RGBColor(0, 0, 0), caps
    fonts = st.element.get_or_add_rPr().get_or_add_rFonts()
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(a), FONT)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        fonts.attrib.pop(qn(a), None)
    f = st.paragraph_format
    f.space_before, f.space_after, f.line_spacing, f.alignment, f.keep_with_next = Pt(before), Pt(after), 1.0, align, keep


def add_text(par, text, **fmt):
    """Inline **run-in heads** become italic, as in IEEE papers."""
    for part in re.split(r"(\*\*.+?\*\*)", text):
        if not part:
            continue
        head = part.startswith("**")
        run = par.add_run(part.strip("*") if head else part)
        run.italic = True if head else None
        for k, v in fmt.items():
            setattr(run.font, k, v)


def columns(section, n):
    cols = section._sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        section._sectPr.append(cols)
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), str(int(0.42 * 567)))


def border(cell, **edges):
    tcb = OxmlElement("w:tcBorders")
    for edge in ("top", "bottom"):
        if edge in edges:
            el = OxmlElement(f"w:{edge}")
            for k, v in (("val", "single"), ("sz", str(edges[edge])), ("space", "0"), ("color", "000000")):
                el.set(qn(f"w:{k}"), v)
            tcb.append(el)
    cell._tc.get_or_add_tcPr().append(tcb)


def add_table(doc, caption, number, lines):
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines if not re.match(r"^\|[-| ]+\|$", ln)]
    cap = doc.add_paragraph(style="Caption")
    cap.paragraph_format.space_before, cap.paragraph_format.space_after = Pt(6), Pt(3)
    cap.paragraph_format.keep_with_next = True
    cap.add_run(f"TABLE {ROMAN[number]}").add_break()
    cap.add_run(caption).font.small_caps = True
    n = len(rows[0])
    first = 2.35 if n < 7 else 2.0
    widths = [3.2, COL - 3.2] if n == 2 else [first] + [(COL - first) / (n - 1)] * (n - 1)
    tbl = doc.add_table(len(rows), n)
    tbl.alignment, tbl.autofit = WD_TABLE_ALIGNMENT.CENTER, False
    margins = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), "30")
        el.set(qn("w:type"), "dxa")
        margins.append(el)
    tbl._tbl.tblPr.append(margins)
    for i, row in enumerate(rows):
        tr = tbl.rows[i]._tr.get_or_add_trPr()
        tr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            tr.append(OxmlElement("w:tblHeader"))
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.width = Cm(widths[j])
            par = cell.paragraphs[0]
            par.style = doc.styles["Table Text"]
            par.alignment = AL.LEFT if j == 0 or n == 2 else AL.CENTER
            par.paragraph_format.keep_with_next = i < len(rows) - 1
            m = re.match(r"^([\d.]+) ± ([\d.]+)$", val)
            if m:
                par.add_run(m[1]).add_break()
                par.add_run("± " + m[2]).font.size = Pt(6.5)
            else:
                par.add_run(val).bold = i == 0
            edges = {"top": 8, "bottom": 4} if i == 0 else ({"bottom": 8} if i == len(rows) - 1 else {})
            if edges:
                border(cell, **edges)
    gap = doc.add_paragraph()
    gap.paragraph_format.space_after, gap.paragraph_format.line_spacing = Pt(0), Pt(6)


def build() -> None:
    text = re.sub(r"<!--.*?-->", "", SRC.read_text(encoding="utf-8"), flags=re.S)
    text = re.sub(r'(^|[\s(\[|—])"', "\\1\u201c", text, flags=re.M).replace('"', "\u201d").replace("'", "\u2019")
    text = re.sub(r"(?<=[A-Z])_(?=[A-Z])", "_\u200b", text)  # long label names may break after an underscore
    title = re.search(r"^# (.+)$", text, re.M)[1]
    authors = re.search(r"^Authors: (.+)$", text, re.M)[1].split("; ")
    affiliation = re.search(r"^Affiliation: (.+)$", text, re.M)[1]
    course = re.search(r"^Course: (.+)$", text, re.M)[1]
    body = text[text.index("## Abstract"):]

    doc = Document()
    doc.core_properties.title, doc.core_properties.author = title, ", ".join(authors)
    hyphen = OxmlElement("w:autoHyphenation")
    doc.settings.element.find(qn("w:defaultTabStop")).addprevious(hyphen)
    hyphen.addnext(OxmlElement("w:doNotHyphenateCaps"))
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin, sec.bottom_margin, sec.left_margin, sec.right_margin = Cm(1.9), Cm(2.5), Cm(1.43), Cm(1.43)
    style(doc, "Normal", 10)
    style(doc, "Title", 22, before=0, after=10, align=AL.CENTER)
    doc.styles["Title"].element.get_or_add_pPr().append(OxmlElement("w:suppressAutoHyphens"))
    border_el = doc.styles["Title"].element.pPr.find(qn("w:pBdr"))
    if border_el is not None:
        doc.styles["Title"].element.pPr.remove(border_el)
    style(doc, "Heading 1", 10, before=9, after=4, align=AL.CENTER, caps=True, keep=True)
    style(doc, "Heading 2", 10, italic=True, before=6, after=3, align=AL.LEFT, keep=True)
    style(doc, "Caption", 8, align=AL.CENTER)
    style(doc, "List Bullet", 10, after=2)
    doc.styles.add_style("Table Text", 1)
    style(doc, "Table Text", 7.5, align=AL.CENTER)
    doc.styles.add_style("Reference", 1)
    style(doc, "Reference", 8, after=2)
    lb = doc.styles["List Bullet"].paragraph_format
    lb.left_indent, lb.first_line_indent = Cm(0.55), Cm(-0.4)

    doc.add_paragraph(title, style="Title")
    for line, size in ((", ".join(authors), 11), (affiliation, 10), (course, 10)):
        par = doc.add_paragraph()
        par.alignment = AL.CENTER
        par.add_run(line).font.size = Pt(size)
    par.paragraph_format.space_after = Pt(14)
    columns(sec, 1)
    two = doc.add_section(WD_SECTION.CONTINUOUS)
    columns(two, 2)

    h1 = h2 = tables = figures = 0
    mode, pending, buffer = "", None, []
    lines = body.splitlines() + [""]
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if ln.startswith("## "):
            mode = ln[3:]
            h2 = 0
            if mode in UNNUMBERED:
                doc.add_paragraph(mode, style="Heading 1")
            elif mode != "Abstract":
                h1 += 1
                doc.add_paragraph(f"{ROMAN[h1]}. {mode}", style="Heading 1")
        elif ln.startswith("### "):
            h2 += 1
            doc.add_paragraph(f"{chr(64 + h2)}. {ln[4:]}", style="Heading 2")
        elif ln.startswith("[TABLE]"):
            pending = ln[7:].strip()
        elif ln.startswith("|"):
            buffer.append(ln)
            if not lines[i + 1].startswith("|"):
                tables += 1
                add_table(doc, pending, tables, buffer)
                buffer = []
        elif ln.startswith("!["):
            figures += 1
            cap, rel = re.match(r"!\[(.+)\]\((.+)\)", ln).groups()
            par = doc.add_paragraph()
            par.alignment = AL.CENTER
            par.paragraph_format.keep_with_next, par.paragraph_format.space_before = True, Pt(6)
            par.add_run().add_picture(str(DOC / rel), width=Cm(8.6))
            par._p.xpath(".//wp:docPr")[0].set("descr", cap)
            par = doc.add_paragraph(f"Fig. {figures}. {cap}", style="Caption")
            par.alignment, par.paragraph_format.space_after = AL.JUSTIFY, Pt(8)
        elif ln.startswith("- "):
            add_text(doc.add_paragraph(style="List Bullet"), ln[2:])
        elif mode == "References" and re.match(r"^\d+\. ", ln):
            num, ref = ln.split(". ", 1)
            par = doc.add_paragraph(f"[{num}]\t{ref}", style="Reference")
            par.paragraph_format.left_indent, par.paragraph_format.first_line_indent = Cm(0.65), Cm(-0.65)
            par.paragraph_format.tab_stops.add_tab_stop(Cm(0.65))
        elif ln:
            par = doc.add_paragraph()
            if mode == "Abstract":
                par.paragraph_format.space_after = Pt(5)
                label, rest = ("Index Terms", ln.split(": ", 1)[1]) if ln.startswith("Keywords: ") else ("Abstract", ln)
                run = par.add_run(f"{label}—")
                run.bold = run.italic = True
                run.font.size = Pt(9)
                add_text(par, rest, size=Pt(9), bold=True)
            else:
                par.paragraph_format.first_line_indent = Cm(0.36)
                add_text(par, ln)
        i += 1
    OUT.parent.mkdir(exist_ok=True)
    doc.save(OUT)
    print("->", OUT)


def to_pdf() -> None:
    try:
        import win32com.client
    except ImportError:
        print("pywin32 is not installed: PDF skipped")
        return
    word = win32com.client.DispatchEx("Word.Application")
    try:
        d = word.Documents.Open(str(OUT), ReadOnly=True)
        d.ExportAsFixedFormat(str(OUT.with_suffix(".pdf")), 17)
        print("->", OUT.with_suffix(".pdf"), d.ComputeStatistics(2), "pages")
        d.Close(False)
    finally:
        word.Quit()


if __name__ == "__main__":
    build()
    to_pdf()
