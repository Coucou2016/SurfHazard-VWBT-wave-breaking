"""Build a V2-format Word manuscript from manuscript_draft.md.

V2 formatting: Times New Roman; headings bold (no indent); body paragraphs
first-line indent, justified, double line spacing; figures centered;
tables without shading.
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
MD = Path(__file__).resolve().parent / "manuscript_draft.md"
OUT = Path(__file__).resolve().parent / "SurfHazard_VWBT_manuscript.docx"
FIG_DIR = ROOT / "outputs" / "figures"

FIG_MAP = {
    1: "fig1_study_framework.png",
    2: "fig_i1_domain_shift.png",
    3: "fig_i2_tidal_modulation.png",
    4: "fig_i4_geometry_audit.png",
    5: "fig_i3_iribarren.png",
    6: "fig_i5_physics_fusion.png",
}

BODY_PT = 12  # 12 pt Times New Roman body
DOUBLE = 2.0


def set_run_font(run, name="Times New Roman", size=BODY_PT, bold=False, italic=False):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def _fmt(p, *, indent=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, spacing=DOUBLE, space_after=0):
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = spacing
    pf.space_after = Pt(space_after)
    pf.first_line_indent = Inches(0.3) if indent else Inches(0)


def add_para(doc, text, *, size=BODY_PT, bold=False, italic=False, indent=True,
             align=WD_ALIGN_PARAGRAPH.JUSTIFY, spacing=DOUBLE, space_after=0):
    p = doc.add_paragraph()
    _fmt(p, indent=indent, align=align, spacing=spacing, space_after=space_after)
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold, italic=italic)
    return p


def add_heading(doc, text, *, size=14, space_before=12):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.line_spacing = DOUBLE
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(0)
    pf.first_line_indent = Inches(0)
    run = p.add_run(text)
    set_run_font(run, size=size, bold=True)
    return p


def strip_md(text: str) -> str:
    text = text.replace("**", "")
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = text.replace("$", "")
    text = re.sub(r"\\mathrm\{([^}]+)\}", r"\1", text)
    text = re.sub(r"\\xi_0", "xi0", text)
    text = re.sub(r"\\tan\\beta", "tan beta", text)
    text = re.sub(r"\\label\{[^}]+\}", "", text)
    text = re.sub(r"\\begin\{equation\}|\\end\{equation\}", "", text)
    text = re.sub(r"Eq\. \(\\ref\{eq:([^}]+)\}\)", r"Eq. (\1)", text)
    text = re.sub(r"Equation \(\\ref\{eq:([^}]+)\}\)", r"Equation (\1)", text)
    text = text.replace(r"\ge", ">=")
    text = text.replace(r"\rho", "rho")
    text = text.replace(r"\times", " x ")
    text = re.sub(r"\{([^}]+)\}", r"\1", text)
    text = re.sub(r"\\+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_table(lines: list[str]) -> list[list[str]]:
    rows = []
    for line in lines:
        if re.match(r"^\|?\s*[-:]+", line):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append([strip_md(c) for c in cells])
    return rows


def add_table(doc, rows: list[list[str]]):
    """Table Grid style with no shading (V2: no background colour)."""
    if not rows:
        return
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            c = table.rows[i].cells[j]
            c.text = cell
            for p in c.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 1 else WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.first_line_indent = Inches(0)
                for run in p.runs:
                    set_run_font(run, size=10, bold=(i == 0))
    # spacer after table
    sp = doc.add_paragraph()
    sp.paragraph_format.line_spacing = 1.0
    sp.paragraph_format.space_after = Pt(6)


def insert_figure(doc, num: int, caption: str):
    name = FIG_MAP.get(num)
    path = FIG_DIR / name if name else None
    if path and path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.first_line_indent = Inches(0)
        run = p.add_run()
        run.add_picture(str(path), width=Inches(6.1))  # ~15.5 cm (A4 width)
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(10)
    cap.paragraph_format.line_spacing = 1.0
    cap.paragraph_format.first_line_indent = Inches(0)
    run = cap.add_run(caption)
    set_run_font(run, size=10)


def main():
    text = MD.read_text(encoding="utf-8")
    lines = text.splitlines()
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

    i = 0
    figure_captions: dict[int, str] = {}
    collecting_caps = False
    body_mode = True
    pending_table: list[str] = []

    # Pre-scan figure captions ("**Fig. N.** ...")
    for line in lines:
        m = re.match(r"\*\*Fig\. (\d+)\.\*\*\s*(.*)", line.strip())
        if m:
            figure_captions[int(m.group(1))] = f"Fig. {m.group(1)}. {strip_md(m.group(2))}"

    inserted_figs: set[int] = set()

    def flush_table():
        nonlocal pending_table
        if pending_table:
            add_table(doc, parse_table(pending_table))
            pending_table = []

    while i < len(lines):
        raw = lines[i].rstrip()
        if raw.startswith("# "):
            flush_table()
            add_para(doc, strip_md(raw[2:]), size=16, bold=True, indent=False,
                     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=12)
        elif raw.startswith("**Authors:**") or raw.startswith("**Target") or raw.startswith("**Manuscript"):
            flush_table()
            add_para(doc, strip_md(raw), indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
        elif raw == "---":
            flush_table()
        elif raw.startswith("## Figure captions"):
            flush_table()
            body_mode = False
            collecting_caps = True
        elif collecting_caps:
            pass
        elif raw.startswith("## "):
            flush_table()
            add_heading(doc, strip_md(raw[3:]), size=14)
        elif raw.startswith("### "):
            flush_table()
            add_heading(doc, strip_md(raw[4:]), size=12, space_before=8)
        elif raw.startswith("|"):
            pending_table.append(raw)
        elif re.match(r"^\\begin\{equation\}", raw):
            flush_table()
            block = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(r"\end{equation}"):
                block.append(lines[i])
                i += 1
            eq = strip_md(" ".join(block))
            # single-line equation: centered expression + right-aligned number on same paragraph
            num = "(1)" if ("BHI" in eq or "CV_y" in eq) else "(2)"
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = DOUBLE
            p.paragraph_format.first_line_indent = Inches(0)
            p.paragraph_format.space_after = Pt(0)
            from docx.enum.text import WD_TAB_ALIGNMENT
            p.paragraph_format.tab_stops.add_tab_stop(Inches(3.25), WD_TAB_ALIGNMENT.CENTER)
            p.paragraph_format.tab_stops.add_tab_stop(Inches(6.5), WD_TAB_ALIGNMENT.RIGHT)
            run = p.add_run("\t" + eq + "\t" + num)
            set_run_font(run, italic=True)
        elif raw.startswith("**Keywords:**"):
            flush_table()
            add_para(doc, strip_md(raw), indent=False, space_after=10)
        elif raw.strip() == "":
            flush_table()
        else:
            flush_table()
            if body_mode:
                para_text = strip_md(raw)
                # Table title lines ("**Table N.** ...") rendered as bold caption above tables
                if re.match(r"^Table \d+\.", para_text):
                    add_para(doc, para_text, bold=True, indent=False, space_after=4)
                else:
                    add_para(doc, para_text)
                    # Insert figure right after the paragraph that first cites it
                    for n in range(1, 7):
                        if n in inserted_figs:
                            continue
                        if re.search(rf"\bFig\. {n}\b", para_text) and n in figure_captions:
                            insert_figure(doc, n, figure_captions[n])
                            inserted_figs.add(n)
        i += 1

    flush_table()
    for n, cap in sorted(figure_captions.items()):
        if n not in inserted_figs:
            insert_figure(doc, n, cap)

    doc.save(OUT)
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

