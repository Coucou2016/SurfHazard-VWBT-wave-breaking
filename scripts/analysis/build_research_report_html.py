#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build self-contained Chinese research report HTML (+ optional PDF).

Reads research_report.md at project root, Base64-embeds SciencePlots PNGs
(resized), emits report.html. Optionally prints PDF via Chrome/Edge headless.

Does not touch locked_results_v1 or paper/manuscript_draft.md.
"""
from __future__ import annotations

import base64
import html as html_lib
import io
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MD_PATH = ROOT / "research_report.md"
HTML_PATH = ROOT / "report.html"
PDF_PATH = ROOT / "report.pdf"
NOTES_PATH = ROOT / "outputs" / "innovation" / "research_report_build_notes.md"
FIG_DIR = ROOT / "outputs" / "figures"

# Minimum required figures for acceptance
REQUIRED_FIGS = [
    "fig1_study_framework",
    "fig2_breaking_phase_space",
    "fig3_bhi_extraction",
    "fig4_bhi_ripvis_spatial",
    "fig5_xbeach_real_data",
    "fig6_risk_screening",
    "fig_i1_domain_shift",
    "fig_i2_tidal_modulation",
    "fig_i3_iribarren",
    "fig_i4_geometry_audit",
    "fig_i5_physics_fusion",
]

MAX_WIDTH = 1600
JPEG_QUALITY = 85  # used when PNG stays large after resize


def find_project_root() -> Path:
    return ROOT


def encode_figure(stem: str) -> tuple[str, dict]:
    """Return (data_uri, meta). Prefer JPEG after resize for HTML size."""
    path = FIG_DIR / f"{stem}.png"
    if not path.exists():
        raise FileNotFoundError(path)
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if w > MAX_WIDTH:
        nh = int(round(h * (MAX_WIDTH / w)))
        im = im.resize((MAX_WIDTH, nh), Image.Resampling.LANCZOS)
        w, h = im.size
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    meta = {
        "stem": stem,
        "src_png": str(path.relative_to(ROOT)).replace("\\", "/"),
        "orig_bytes": path.stat().st_size,
        "embedded_bytes": len(raw),
        "embedded_w": w,
        "embedded_h": h,
        "mime": "image/jpeg",
    }
    return f"data:image/jpeg;base64,{b64}", meta


def md_inline(text: str) -> str:
    """Minimal inline markdown: **bold**, `code`, [text](url)."""
    text = html_lib.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(
        r"\[([^\]]+)\]\((https?://[^)]+)\)",
        r'<a href="\2" target="_blank" rel="noopener">\1</a>',
        text,
    )
    return text


def convert_markdown(md: str, fig_uris: dict[str, str]) -> tuple[str, list[dict]]:
    """Convert a restricted markdown dialect to HTML body fragments."""
    toc: list[dict] = []
    lines = md.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    i = 0
    in_table = False
    table_rows: list[str] = []
    in_code = False
    code_buf: list[str] = []
    skip_title = True  # first H1 used as cover title only

    def flush_table() -> None:
        nonlocal table_rows, in_table
        if not table_rows:
            in_table = False
            return
        html_rows = []
        for ri, row in enumerate(table_rows):
            cells = [c.strip() for c in row.strip().strip("|").split("|")]
            if ri == 1 and all(re.match(r"^:?-+:?$", c or "") for c in cells):
                continue  # alignment row
            tag = "th" if ri == 0 else "td"
            tds = "".join(f"<{tag}>{md_inline(c)}</{tag}>" for c in cells)
            html_rows.append(f"<tr>{tds}</tr>")
        out.append("<table>\n" + "\n".join(html_rows) + "\n</table>")
        table_rows = []
        in_table = False

    img_pat = re.compile(
        r"!\[([^\]]*)\]\((outputs/figures/([A-Za-z0-9_\-]+)\.(?:png|jpg|jpeg))\)",
        re.I,
    )

    while i < len(lines):
        line = lines[i]

        if line.startswith("```"):
            if in_code:
                out.append(
                    "<pre><code>"
                    + html_lib.escape("\n".join(code_buf))
                    + "</code></pre>"
                )
                code_buf = []
                in_code = False
            else:
                if in_table:
                    flush_table()
                in_code = True
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue

        if line.strip().startswith("|"):
            if not in_table:
                in_table = True
                table_rows = []
            table_rows.append(line)
            i += 1
            continue
        elif in_table:
            flush_table()

        m_img = img_pat.search(line.strip())
        if m_img and line.strip().startswith("!"):
            alt, _rel, stem = m_img.group(1), m_img.group(2), m_img.group(3)
            uri = fig_uris.get(stem)
            if uri is None:
                out.append(
                    f'<p class="missing-fig">【缺图】{html_lib.escape(stem)} — 待补充</p>'
                )
            else:
                out.append(
                    '<figure class="figure">'
                    f'<img src="{uri}" alt="{html_lib.escape(alt)}" loading="lazy"/>'
                    f"<figcaption>{md_inline(alt)}</figcaption>"
                    "</figure>"
                )
            i += 1
            continue

        if line.startswith("# "):
            title = line[2:].strip()
            if skip_title:
                skip_title = False
                # cover uses this separately
                out.append(f'<!-- COVER_TITLE:{html_lib.escape(title)} -->')
            else:
                sid = f"sec-{len(toc)+1}"
                toc.append({"level": 1, "id": sid, "title": title})
                out.append(f'<h1 id="{sid}">{md_inline(title)}</h1>')
            i += 1
            continue
        if line.startswith("## "):
            title = line[3:].strip()
            sid = f"sec-{len(toc)+1}"
            toc.append({"level": 2, "id": sid, "title": title})
            out.append(f'<h2 id="{sid}">{md_inline(title)}</h2>')
            i += 1
            continue
        if line.startswith("### "):
            title = line[4:].strip()
            sid = f"sec-{len(toc)+1}"
            toc.append({"level": 3, "id": sid, "title": title})
            out.append(f'<h3 id="{sid}">{md_inline(title)}</h3>')
            i += 1
            continue
        if line.startswith("#### "):
            title = line[5:].strip()
            out.append(f"<h4>{md_inline(title)}</h4>")
            i += 1
            continue

        if line.strip() == "---":
            out.append("<hr/>")
            i += 1
            continue

        if line.startswith("> "):
            quote_lines = []
            while i < len(lines) and lines[i].startswith("> "):
                quote_lines.append(lines[i][2:])
                i += 1
            out.append(
                '<blockquote class="callout">'
                + "<br/>".join(md_inline(q) for q in quote_lines)
                + "</blockquote>"
            )
            continue

        if re.match(r"^[-*] ", line):
            items = []
            while i < len(lines) and re.match(r"^[-*] ", lines[i]):
                items.append("<li>" + md_inline(lines[i][2:].strip()) + "</li>")
                i += 1
            out.append("<ul>\n" + "\n".join(items) + "\n</ul>")
            continue

        if re.match(r"^\d+\. ", line):
            items = []
            while i < len(lines) and re.match(r"^\d+\. ", lines[i]):
                items.append(
                    "<li>" + md_inline(re.sub(r"^\d+\. ", "", lines[i]).strip()) + "</li>"
                )
                i += 1
            out.append("<ol>\n" + "\n".join(items) + "\n</ol>")
            continue

        if not line.strip():
            i += 1
            continue

        # paragraph (merge consecutive non-empty non-special lines)
        paras = [line]
        i += 1
        while i < len(lines):
            nxt = lines[i]
            if (
                not nxt.strip()
                or nxt.startswith("#")
                or nxt.startswith("|")
                or nxt.startswith(">")
                or nxt.startswith("```")
                or nxt.startswith("---")
                or nxt.strip().startswith("![")
                or re.match(r"^[-*] ", nxt)
                or re.match(r"^\d+\. ", nxt)
            ):
                break
            paras.append(nxt)
            i += 1
        text = " ".join(p.strip() for p in paras)
        out.append(f"<p>{md_inline(text)}</p>")

    if in_table:
        flush_table()
    if in_code:
        out.append(
            "<pre><code>" + html_lib.escape("\n".join(code_buf)) + "</code></pre>"
        )

    return "\n".join(out), toc


CSS = r"""
:root {
  --fg: #1a1a1a;
  --muted: #555;
  --acc: #1a5276;
  --bg: #faf9f7;
  --card: #ffffff;
  --bd: #d8dde3;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  font-family: "Times New Roman", "Microsoft YaHei", "SimSun", serif;
  color: var(--fg);
  background: var(--bg);
  line-height: 1.85;
  font-size: 16px;
}
.cover {
  min-height: 100vh;
  display: flex;
  flex-direction: column;
  justify-content: center;
  align-items: center;
  text-align: center;
  padding: 3rem 2rem;
  background: linear-gradient(165deg, #0b2b44 0%, #154360 55%, #1a5276 100%);
  color: #fff;
}
.cover h1 {
  font-size: 1.85rem;
  max-width: 920px;
  line-height: 1.45;
  font-weight: 700;
  margin: 0 0 1rem;
}
.cover .en {
  font-size: 1.05rem;
  opacity: 0.88;
  max-width: 860px;
  margin-bottom: 1.5rem;
  line-height: 1.5;
}
.cover .meta { font-size: 0.95rem; opacity: 0.78; line-height: 1.7; }
.cover .badge {
  margin-top: 1.6rem;
  padding: 0.35rem 1.1rem;
  border: 1px solid rgba(255,255,255,0.35);
  border-radius: 999px;
  font-size: 0.8rem;
}
.toc {
  max-width: 880px;
  margin: 2.5rem auto;
  padding: 1.6rem 2rem;
  background: var(--card);
  border: 1px solid var(--bd);
}
.toc h2 {
  margin: 0 0 0.8rem;
  color: var(--acc);
  border-bottom: 2px solid var(--acc);
  padding-bottom: 0.35rem;
  font-size: 1.35rem;
}
.toc ol { margin: 0; padding-left: 1.4rem; }
.toc li { margin: 0.25rem 0; }
.toc a { color: var(--acc); text-decoration: none; }
.toc a:hover { text-decoration: underline; }
.container {
  max-width: 980px;
  margin: 0 auto;
  padding: 1.5rem 1.6rem 4rem;
  background: var(--card);
  border-left: 1px solid var(--bd);
  border-right: 1px solid var(--bd);
}
h1, h2, h3, h4 { color: var(--acc); line-height: 1.4; }
h1 { font-size: 1.65rem; border-bottom: 2px solid var(--acc); padding-bottom: 0.35rem; margin: 2.4rem 0 1rem; }
h2 { font-size: 1.35rem; border-bottom: 1px solid var(--bd); padding-bottom: 0.25rem; margin: 2rem 0 0.85rem; }
h3 { font-size: 1.15rem; margin: 1.5rem 0 0.65rem; color: #243447; }
h4 { font-size: 1.05rem; margin: 1.2rem 0 0.5rem; color: #2c3e50; }
p { margin: 0.75rem 0; text-align: justify; }
ul, ol { margin: 0.6rem 0 0.9rem; padding-left: 1.5rem; }
li { margin: 0.25rem 0; }
table {
  width: 100%;
  border-collapse: collapse;
  margin: 1rem 0 1.4rem;
  font-size: 0.88rem;
  background: #fff;
}
th {
  background: var(--acc);
  color: #fff;
  padding: 0.45rem 0.6rem;
  text-align: left;
  font-weight: 600;
}
td {
  padding: 0.4rem 0.6rem;
  border-bottom: 1px solid var(--bd);
  vertical-align: top;
}
tr:nth-child(even) td { background: #f3f7fa; }
figure.figure {
  margin: 1.4rem 0 0.4rem;
  text-align: center;
  page-break-inside: avoid;
}
figure.figure img {
  max-width: 100%;
  height: auto;
  display: block;
  margin: 0 auto;
  border: 1px solid var(--bd);
  background: #fff;
}
figcaption {
  margin-top: 0.45rem;
  font-size: 0.9rem;
  color: var(--muted);
  text-align: left;
  line-height: 1.55;
}
.fig-explain {
  background: #f7fafc;
  border-left: 4px solid var(--acc);
  padding: 0.9rem 1.1rem;
  margin: 0.3rem 0 1.5rem;
  font-size: 0.95rem;
}
blockquote.callout {
  margin: 1rem 0;
  padding: 0.85rem 1.1rem;
  background: #fef9e7;
  border-left: 4px solid #d4a017;
  color: #333;
}
pre {
  background: #f4f6f6;
  border: 1px solid var(--bd);
  padding: 0.8rem 1rem;
  overflow-x: auto;
  font-size: 0.85rem;
  line-height: 1.5;
}
code {
  font-family: Consolas, "Courier New", monospace;
  font-size: 0.9em;
  background: #f0f3f5;
  padding: 0.05em 0.25em;
}
pre code { background: transparent; padding: 0; }
hr { border: none; border-top: 1px solid var(--bd); margin: 1.8rem 0; }
.pending {
  background: #fdecea;
  border-left: 4px solid #c0392b;
  padding: 0.7rem 1rem;
  margin: 0.8rem 0;
}
.footer {
  max-width: 980px;
  margin: 0 auto 2rem;
  padding: 1rem 1.6rem;
  font-size: 0.85rem;
  color: var(--muted);
  text-align: center;
}
@media print {
  body { background: #fff; font-size: 11.5pt; }
  .cover { min-height: auto; padding: 2.5cm 1.5cm; page-break-after: always; }
  .toc { page-break-after: always; }
  .container { border: none; max-width: 100%; }
  a { color: inherit; text-decoration: none; }
}
"""


def build_toc_html(toc: list[dict]) -> str:
    items = []
    for t in toc:
        if t["level"] > 2:
            continue
        pad = " style='margin-left:1rem'" if t["level"] == 2 else ""
        items.append(
            f"<li{pad}><a href=\"#{t['id']}\">{html_lib.escape(t['title'])}</a></li>"
        )
    return "<ol>\n" + "\n".join(items) + "\n</ol>"


def extract_cover_title(body_html: str) -> tuple[str, str]:
    m = re.search(r"<!-- COVER_TITLE:(.*?) -->", body_html)
    if not m:
        return "综合研究报告", body_html
    title = html_lib.unescape(m.group(1))
    body_html = body_html.replace(m.group(0), "", 1)
    return title, body_html


def wrap_fig_explanations(body_html: str) -> str:
    """Group teaching paragraphs that follow each <figure> into .fig-explain blocks."""
    parts = re.split(r"(<figure class=\"figure\">.*?</figure>)", body_html, flags=re.S)
    explain_start = re.compile(
        r"^<p>(?:<strong>)?(?:本图在报告中的作用|如何读图|子图|可得出的结论|结论|关键数字|解读|术语)"
    )
    out: list[str] = []
    i = 0
    while i < len(parts):
        part = parts[i]
        out.append(part)
        if part.startswith('<figure class="figure">') and i + 1 < len(parts):
            nxt = parts[i + 1]
            chunks = re.split(r"(?=(?:<h[1-4]\b|<figure\b|<table\b|<hr\b))", nxt, maxsplit=1)
            head = chunks[0]
            rest = chunks[1] if len(chunks) > 1 else ""
            blocks = re.findall(
                r"<p>.*?</p>|<ul>.*?</ul>|<ol>.*?</ol>|<blockquote[\s\S]*?</blockquote>",
                head,
                flags=re.S,
            )
            if blocks and (
                explain_start.search(blocks[0])
                or any("子图" in b for b in blocks[:3])
            ):
                out.append(
                    '<div class="fig-explain">\n' + "\n".join(blocks) + "\n</div>\n" + rest
                )
            else:
                out.append(nxt)
            i += 2
            continue
        i += 1
    return "".join(out)


def try_pdf(html_path: Path, pdf_path: Path) -> tuple[bool, str]:
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    browser = chrome if chrome.exists() else edge
    if not browser.exists():
        return False, "Chrome/Edge not found for headless print-to-PDF"
    # file:/// URL
    uri = html_path.resolve().as_uri()
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        uri,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if pdf_path.exists() and pdf_path.stat().st_size > 1000:
            return True, f"PASS via {browser.name} (exit={proc.returncode})"
        return False, f"PDF missing or tiny after {browser.name}: stderr={proc.stderr[:400]}"
    except Exception as exc:  # noqa: BLE001
        return False, f"PDF exception: {exc}"


def write_notes(meta_figs: list[dict], html_size: int, pdf_status: str, pending: list[str]) -> None:
    NOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Research report build notes",
        "",
        f"- Built: {datetime.now().isoformat(timespec='seconds')}",
        f"- Builder: `scripts/analysis/build_research_report_html.py`",
        f"- Sources: `research_report.md` + SciencePlots PNGs under `outputs/figures/`",
        f"- Outputs: `report.html`, `research_report.md`, `report.pdf` (see PDF status)",
        f"- HTML size: **{html_size:,} bytes** (~{html_size/1024/1024:.2f} MB)",
        f"- PDF status: **{pdf_status}**",
        "",
        "## Figures embedded (JPEG, max width 1600)",
        "",
        "| stem | orig PNG bytes | embedded bytes | WxH |",
        "|---|---:|---:|---|",
    ]
    for m in meta_figs:
        lines.append(
            f"| `{m['stem']}` | {m['orig_bytes']:,} | {m['embedded_bytes']:,} | {m['embedded_w']}×{m['embedded_h']} |"
        )
    lines += [
        "",
        "## Locked / innovation numbers used (not invented)",
        "",
        "- CRNN LOCO mean **54.21%**; Horace **28.04%**",
        "- WebCOOS AUROC **~0.52**; RipVIS **~0.41**",
        "- BHI mean **1.1401**",
        "- I2 CORE tidal (US BHI low/high 1.180/0.940; Currituck P(rip) 0.270/0.231/0.186; clip AUROC 0.471)",
        "- Fusion 7-cam mean **~58.4%**; Horace clean **~73.5%**; tmmc **~17.2%**",
        "",
        "## 待补充",
        "",
    ]
    for p in pending:
        lines.append(f"- {p}")
    if not pending:
        lines.append("- （无）")
    lines += [
        "",
        "## Non-actions",
        "",
        "- No git commit / push / PR",
        "- Did not rewrite `paper/manuscript_draft.md`",
        "- Did not restore figure backups",
        "- No WebCOOS tokens / `.env` content embedded",
        "",
    ]
    NOTES_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    if not MD_PATH.exists():
        print(f"Missing {MD_PATH}", file=sys.stderr)
        return 1

    missing = [s for s in REQUIRED_FIGS if not (FIG_DIR / f"{s}.png").exists()]
    if missing:
        print("Missing required figures:", missing, file=sys.stderr)
        return 2

    fig_uris: dict[str, str] = {}
    meta_figs: list[dict] = []
    # Also encode any other figures referenced in MD
    md_text = MD_PATH.read_text(encoding="utf-8")
    stems = set(REQUIRED_FIGS)
    stems.update(re.findall(r"outputs/figures/([A-Za-z0-9_\-]+)\.(?:png|jpg|jpeg)", md_text))
    for stem in sorted(stems):
        if not (FIG_DIR / f"{stem}.png").exists():
            print(f"WARN skip missing fig {stem}")
            continue
        uri, meta = encode_figure(stem)
        fig_uris[stem] = uri
        meta_figs.append(meta)

    body, toc = convert_markdown(md_text, fig_uris)
    cover_title, body = extract_cover_title(body)
    body = wrap_fig_explanations(body)

    cover_en = (
        "Passive Shore-Based Video for Wave-Breaking Heterogeneity "
        "and Rip-Current Potential Screening — Comprehensive Research Report (Chinese)"
    )
    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<meta name="generator" content="build_research_report_html.py"/>
<title>{html_lib.escape(cover_title)}</title>
<style>
{CSS}
</style>
</head>
<body>
<section class="cover">
  <h1>{html_lib.escape(cover_title)}</h1>
  <div class="en">{html_lib.escape(cover_en)}</div>
  <div class="meta">
    项目：SurfHazard / VWBT-9000 岸基视频破波与离岸流潜势诊断研究<br/>
    工作流：综合阶段 · 研究报告工作流 B（中文详尽版）<br/>
    生成日期：{datetime.now().strftime("%Y-%m-%d")}<br/>
    锁定数字来源：outputs/locked_results_v1/ + outputs/innovation/
  </div>
  <div class="badge">自包含 HTML · Base64 插图 · 无外部 CDN</div>
</section>

<nav class="toc">
  <h2>目录</h2>
  {build_toc_html(toc)}
</nav>

<main class="container">
{body}
</main>

<footer class="footer">
  本文件由 <code>scripts/analysis/build_research_report_html.py</code> 从
  <code>research_report.md</code> 生成；插图为 SciencePlots PNG 压缩后 Base64 内嵌。
  禁止提交密钥；禁止覆盖锁定结果表。
</footer>
</body>
</html>
"""
    HTML_PATH.write_text(html_doc, encoding="utf-8")
    html_size = HTML_PATH.stat().st_size

    pdf_ok, pdf_msg = try_pdf(HTML_PATH, PDF_PATH)
    pdf_status = pdf_msg if pdf_ok else ("FAIL — " + pdf_msg)

    pending = [
        "中国站点潮位（huangcuo / xishawan）无 NOAA CO-OPS，I2 仅覆盖美国相机子集",
        "WebCOOS video-archive 未下载",
        "9000 clip 新 D_type 全量重算未完成（锁定均值 1.1401 暂不替换）",
        "220 张人工泡沫验证仍待",
        "CDS ERA5 网格 / Copernicus Marine 凭证配置仍开",
        "RipVIS sampled_images.zip（约 6.7 GB）未解压",
        "fusion 多 seed / 20-epoch 与 physics shuffle control 为可选项，未作为主结果",
    ]
    if not pdf_ok:
        pending.insert(0, f"PDF 生成失败：{pdf_msg}（HTML+MD 已完整交付）")

    write_notes(meta_figs, html_size, pdf_status, pending)

    summary = {
        "html": str(HTML_PATH),
        "html_bytes": html_size,
        "figures_embedded": [m["stem"] for m in meta_figs],
        "pdf": str(PDF_PATH) if pdf_ok else None,
        "pdf_status": pdf_status,
        "notes": str(NOTES_PATH),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if pdf_ok else 0  # HTML success is acceptance; PDF soft-fail


if __name__ == "__main__":
    raise SystemExit(main())
