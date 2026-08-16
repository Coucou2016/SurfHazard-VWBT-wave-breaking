#!/usr/bin/env python3
"""Build self-contained paper/paper.html from manuscript_draft.md + SciencePlots PNGs.

No external CSS/CDN. Figures embedded as Base64 data URIs.
"""
from __future__ import annotations

import base64
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
FIG_DIR = ROOT / "outputs" / "figures"
MD_PATH = PAPER / "manuscript_draft.md"
OUT_PATH = PAPER / "paper.html"

# Paper figure order (Results ladder + methods + supplement)
FIGURES = [
    {
        "id": "fig1",
        "file": "fig1_study_framework.png",
        "label": "Figure 1",
        "caption": (
            "Study framework: three validation mismatches (domain / construct / scale) "
            "and the diagnostic workflow on VWBT, NOAA CO-OPS tides, and independent rip labels."
        ),
    },
    {
        "id": "figM1",
        "file": "fig2_breaking_phase_space.png",
        "label": "Methods Figure M1",
        "caption": "Environmental phase space of VWBT clips (ERA5 Hs and Tp) by camera group.",
    },
    {
        "id": "figM2",
        "file": "fig3_bhi_extraction.png",
        "label": "Methods Figure M2",
        "caption": "BHI extraction schematic: foam mask and alongshore breaking-probability profile.",
    },
    {
        "id": "fig2",
        "file": "fig_i1_domain_shift.png",
        "label": "Figure 2",
        "caption": (
            "I1 domain shift: leave-one-camera-out CRNN accuracy versus majority-class baselines "
            "and view/appearance covariates (SciencePlots regeneration)."
        ),
    },
    {
        "id": "fig3",
        "file": "fig_i2_tidal_modulation.png",
        "label": "Figure 3",
        "caption": (
            "I2 CORE: tide-conditioned BHI on US cameras (n = 5,652) and Currituck same-date "
            "rip prevalence by water-level tercile."
        ),
    },
    {
        "id": "fig4",
        "file": "fig4_bhi_ripvis_spatial.png",
        "label": "Figure 4",
        "caption": (
            "External / spatial audit on RipVIS: foam-gap geometry versus annotated rip masks "
            "(locked video-level BHI AUROC 0.41 unchanged)."
        ),
    },
    {
        "id": "fig5",
        "file": "fig_i3_iribarren.png",
        "label": "Figure 5",
        "caption": (
            "I3 construct audit: ξ₀ versus VWBT visual class under camera-inverted tanβ*; "
            "empty Iribarren Surging column (max ξ₀ = 1.07)."
        ),
    },
    {
        "id": "fig6",
        "file": "fig_i5_physics_fusion.png",
        "label": "Figure 6",
        "caption": (
            "Leak-fixed video / physics / fusion leave-one-camera-out accuracies versus "
            "majority and chance baselines (mean fusion ~58.4%; Horace clean 73.5%; tmmc 17.2%)."
        ),
    },
    {
        "id": "figS1",
        "file": "fig_i4_geometry_audit.png",
        "label": "Supplementary Figure S1",
        "caption": (
            "I4 foam-gap geometry audit: precision–recall / IoU strata "
            "(IoU 0.35, recall 0.74, precision ~0.43)."
        ),
    },
]


def b64_img(path: Path) -> str:
    data = path.read_bytes()
    enc = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{enc}"


def inline_format(text: str) -> str:
    """Escape then apply limited markdown inline spans."""
    # Protect math segments $...$
    maths: list[str] = []

    def _math_keep(m: re.Match) -> str:
        maths.append(m.group(0))
        return f"@@MATH{len(maths) - 1}@@"

    text = re.sub(r"\$\$[^$]+\$\$|\$[^$]+\$", _math_keep, text)
    text = html.escape(text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        r'<a href="\2">\1</a>',
        text,
    )
    for i, m in enumerate(maths):
        text = text.replace(f"@@MATH{i}@@", f"<span class='math'>{html.escape(m)}</span>")
    return text


def md_to_html(md: str) -> str:
    lines = md.splitlines()
    out: list[str] = []
    i = 0
    in_code = False
    code_buf: list[str] = []
    # Skip YAML-like status block before first H1? Keep everything after title H1.

    while i < len(lines):
        line = lines[i]

        if line.startswith("```"):
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                out.append("<pre><code>" + html.escape("\n".join(code_buf)) + "</code></pre>")
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue

        if line.strip() == "---":
            out.append("<hr/>")
            i += 1
            continue

        # Table block
        if "|" in line and i + 1 < len(lines) and re.match(r"^\s*\|?\s*[-:]+", lines[i + 1]):
            rows = []
            while i < len(lines) and "|" in lines[i]:
                rows.append(lines[i])
                i += 1
            # drop separator
            header = [c.strip() for c in rows[0].strip("|").split("|")]
            body_rows = rows[2:] if len(rows) > 2 else []
            out.append("<table>")
            out.append("<thead><tr>" + "".join(f"<th>{inline_format(c)}</th>" for c in header) + "</tr></thead>")
            out.append("<tbody>")
            for r in body_rows:
                if re.match(r"^\s*\|?\s*[-:]+", r):
                    continue
                cols = [c.strip() for c in r.strip("|").split("|")]
                out.append("<tr>" + "".join(f"<td>{inline_format(c)}</td>" for c in cols) + "</tr>")
            out.append("</tbody></table>")
            continue

        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            level = len(m.group(1))
            text = m.group(2).strip()
            # Drop leading numbering duplication handled by text itself
            anchor = re.sub(r"[^a-zA-Z0-9\- ]", "", text).strip().lower().replace(" ", "-")
            out.append(f'<h{level} id="{anchor}">{inline_format(text)}</h{level}>')
            i += 1
            continue

        if not line.strip():
            i += 1
            continue

        # Paragraph: gather until blank
        para = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith("#") and not lines[i].startswith("```") and not ( "|" in lines[i] and i + 1 < len(lines) and re.match(r"^\s*\|?\s*[-:]+", lines[i + 1])):
            if lines[i].strip() == "---":
                break
            para.append(lines[i])
            i += 1
        joined = " ".join(p.strip() for p in para)
        # Equation blocks starting with \[
        if joined.strip().startswith("\\[") or joined.strip().startswith("["):
            out.append(f"<div class='equation'>{inline_format(joined)}</div>")
        else:
            out.append(f"<p>{inline_format(joined)}</p>")

    return "\n".join(out)


def figure_block(meta: dict, uri: str) -> str:
    return (
        f'<figure id="{meta["id"]}">'
        f'<img src="{uri}" alt="{html.escape(meta["label"])}"/>'
        f"<figcaption><strong>{html.escape(meta['label'])}.</strong> "
        f"{html.escape(meta['caption'])}</figcaption>"
        f"</figure>"
    )


def main() -> None:
    md = MD_PATH.read_text(encoding="utf-8")
    body = md_to_html(md)

    fig_html_parts = ['<section id="figures"><h2>Figures</h2>']
    embedded = []
    for meta in FIGURES:
        path = FIG_DIR / meta["file"]
        if not path.exists():
            raise SystemExit(f"Missing figure: {path}")
        uri = b64_img(path)
        fig_html_parts.append(figure_block(meta, uri))
        embedded.append(meta["file"])
    fig_html_parts.append("</section>")
    figures_html = "\n".join(fig_html_parts)

    # Insert figures section before References if present, else append
    if '<h2 id="references">References</h2>' in body:
        body = body.replace(
            '<h2 id="references">References</h2>',
            figures_html + '\n<h2 id="references">References</h2>',
        )
    else:
        body = body + "\n" + figures_html

    css = """
:root { --fg:#1a1a1a; --muted:#444; --border:#ccc; --bg:#fff; --accent:#0b3d5c; }
* { box-sizing: border-box; }
html { font-size: 17px; }
body {
  margin: 0 auto; max-width: 820px; padding: 2.2rem 1.4rem 4rem;
  font-family: "Times New Roman", Times, serif;
  color: var(--fg); background: var(--bg); line-height: 1.55;
}
h1 { font-size: 1.65rem; line-height: 1.25; margin: 0 0 1rem; color: var(--accent); }
h2 { font-size: 1.25rem; margin-top: 2.2rem; border-bottom: 1px solid var(--border); padding-bottom: .25rem; }
h3 { font-size: 1.05rem; margin-top: 1.4rem; }
p { margin: .75rem 0; text-align: justify; hyphens: auto; }
a { color: var(--accent); }
code, .math { font-family: Consolas, "Courier New", monospace; font-size: .92em; }
pre { background: #f6f6f6; padding: .8rem; overflow: auto; border: 1px solid var(--border); }
table { width: 100%; border-collapse: collapse; margin: 1rem 0; font-size: .92rem; }
th, td { border: 1px solid var(--border); padding: .35rem .45rem; vertical-align: top; }
th { background: #f0f4f7; text-align: left; }
figure { margin: 1.6rem 0; }
figure img { width: 100%; height: auto; border: 1px solid var(--border); }
figcaption { font-size: .9rem; color: var(--muted); margin-top: .45rem; }
.meta { color: var(--muted); font-size: .95rem; margin-bottom: 1.5rem; }
.equation { margin: 1rem 0; text-align: center; }
hr { border: none; border-top: 1px solid var(--border); margin: 1.5rem 0; }
#figures h2 { margin-top: 2.5rem; }
@media print {
  body { max-width: none; }
  figure img { max-height: 240mm; object-fit: contain; }
}
"""

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>When wave-breaking classifiers leave the camera</title>
<style>{css}</style>
</head>
<body>
<header class="meta">
<p><strong>SurfHazard / VWBT Paper 1</strong> — self-contained HTML companion.
Figures: SciencePlots PNGs from <code>outputs/figures/</code> embedded as Base64.
No external CSS/CDN. Numbers: locked + innovation only. Generated 2026-08-16. No git commit.</p>
</header>
<article>
{body}
</article>
</body>
</html>
"""
    OUT_PATH.write_text(doc, encoding="utf-8")
    size_mb = OUT_PATH.stat().st_size / (1024 * 1024)
    print(f"Wrote {OUT_PATH} ({size_mb:.2f} MiB)")
    print("Embedded figures:")
    for f in embedded:
        print(f"  - {f}")


if __name__ == "__main__":
    main()
