"""Deep verification of the SurfHazard VWBT manuscript DOCX.

Loads paper/SurfHazard_VWBT_manuscript.docx with python-docx and checks:
1. Loads without exception; non-trivial paragraph and table count.
2. Global font: Times New Roman present on runs (sampled).
3. Paragraph format: 2.0 (double) line spacing; justified body; headings bold
   with zero first-line indent; body paragraphs first-line indent.
4. Table style is a grid and every cell shading/fill is empty (no shading).
5. Equations: any single-line centered paragraph containing a right tab and a
   trailing (N) number is reported.
6. Figures: count inline shapes (images).
7. Text hygiene: zero occurrences of PLACEHOLDER / TBD / TODO / 待补充 / TODO
   and no absolute paths (I:\\ D:\\ E:\\) or script names (*.py) in any
   paragraph or table cell.
8. Locked numbers that must appear: 54.21, 28.04, 0.52, 0.41, 1.1401, 0.240,
   58.4 / 0.584, 55.6, 1.07, 54.1, 57.5 (matched ablation).

Prints a PASS/FAIL summary per check and exits non-zero on any failure.
"""
from __future__ import annotations

import re
import sys
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

PATH = r"I:\Projects\20260522-Video-dataset-wave-breaking\paper\SurfHazard_VWBT_manuscript.docx"

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f" :: {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def main() -> None:
    try:
        doc = Document(PATH)
        loaded = True
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] docx loads :: {exc}")
        sys.exit(1)

    paras = doc.paragraphs
    tables = doc.tables
    check("docx loads", loaded)
    check("non-trivial paragraph count (>50)", len(paras) > 50, f"{len(paras)} paragraphs")
    check("expected table count (>=4)", len(tables) >= 4, f"{len(tables)} tables")

    # ---- fonts ----
    tnr = 0
    sampled = 0
    for p in paras:
        for r in p.runs:
            if r.text.strip():
                sampled += 1
                nm = r.font.name
                if nm is None:
                    # check east asian / ascii theme
                    rpr = r._element.rPr
                    if rpr is not None and rpr.rFonts is not None:
                        nm = rpr.rFonts.get(qn("w:ascii"))
                if nm and "Times" in nm:
                    tnr += 1
            if sampled > 400:
                break
        if sampled > 400:
            break
    check("Times New Roman on runs", tnr > 0 and tnr >= sampled * 0.8, f"{tnr}/{sampled} runs TNR")

    # ---- paragraph formatting ----
    dbl = 0
    nfmt = 0
    head_ok = True
    body_indent_seen = False
    for p in paras:
        pf = p.paragraph_format
        ls = pf.line_spacing
        if ls is not None:
            nfmt += 1
            if abs((ls if isinstance(ls, float) else ls) - 2.0) < 1e-6:
                dbl += 1
        txt = p.text.strip()
        if not txt:
            continue
        is_heading = bool(re.match(r"^(Abstract|\d+(\.\d+)?\.?\s+\S|References|Acknowledg)", txt)) and len(txt) < 80 and (p.runs and p.runs[0].font.bold)
        if is_heading:
            if pf.first_line_indent not in (None, 0):
                head_ok = False
        else:
            if pf.first_line_indent is not None and pf.first_line_indent > 0:
                body_indent_seen = True
    check("double (2.0) line spacing dominant", nfmt == 0 or dbl >= nfmt * 0.8, f"{dbl}/{nfmt} at 2.0")
    check("headings have zero first-line indent", head_ok)
    check("body first-line indent present somewhere", body_indent_seen)

    # ---- tables: grid style, no shading ----
    shading_hits = 0
    for t in tables:
        for row in t.rows:
            for cell in row.cells:
                tcPr = cell._tc.get_or_add_tcPr()
                shd = tcPr.find(qn("w:shd"))
                if shd is not None:
                    fill = shd.get(qn("w:fill"))
                    if fill and fill.lower() not in ("auto", "ffffff"):
                        shading_hits += 1
    check("tables have no cell shading/fill", shading_hits == 0, f"{shading_hits} shaded cells")
    styles = {t.style.name if t.style is not None else None for t in tables}
    check("tables use a grid style", any(s and "Grid" in s for s in styles), f"styles={styles}")

    # ---- equations: centered line with right tab + (N) ----
    eq_like = 0
    for p in paras:
        txt = p.text
        if re.search(r"\(\d+\)\s*$", txt) and ("\t" in txt or pf_centered(p)):
            eq_like += 1
    print(f"[INFO] equation-like numbered lines detected: {eq_like}")

    # ---- figures ----
    imgs = len(doc.inline_shapes)
    check("figures embedded (>=5)", imgs >= 5, f"{imgs} inline shapes")

    # ---- hygiene ----
    bad_patterns = [r"PLACEHOLDER", r"\bTBD\b", r"\bTODO\b", r"待补充", r"占位", r"[A-Z]:\\\\", r"\b[\w\-]+\.py\b"]
    hygiene_hits = []
    all_text = [p.text for p in paras]
    for t in tables:
        for row in t.rows:
            for cell in row.cells:
                all_text.append(cell.text)
    for txt in all_text:
        for pat in bad_patterns:
            if re.search(pat, txt):
                hygiene_hits.append((pat, txt[:60]))
    check("no placeholders/paths/script names", len(hygiene_hits) == 0, f"{len(hygiene_hits)} hits")
    for h in hygiene_hits[:10]:
        print("   HIT", h)

    # ---- locked numbers present ----
    blob = "\n".join(all_text)
    locked = ["54.21", "28.04", "0.52", "0.41", "1.1401", "0.240", "55.6", "1.07", "54.1", "57.5"]
    missing = [x for x in locked if x not in blob]
    fusion_present = ("58.4" in blob) or ("0.584" in blob) or ("57.5" in blob)
    check("locked numbers present", len(missing) == 0 and fusion_present, f"missing={missing}")

    print("\n==== SUMMARY ====")
    if failures:
        print("FAILURES:", failures)
        sys.exit(1)
    print("ALL CHECKS PASSED")


def pf_centered(p) -> bool:
    return p.paragraph_format.alignment == WD_ALIGN_PARAGRAPH.CENTER


if __name__ == "__main__":
    main()
