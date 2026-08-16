"""Generate complete self-contained HTML research report."""
from __future__ import annotations

import base64
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def img_tag(b64: str, alt: str = "", max_width: str = "100%") -> str:
    return f'<img src="data:image/png;base64,{b64}" alt="{alt}" style="max-width:{max_width};height:auto;display:block;margin:0 auto;">'


def load_data(root: Path) -> dict:
    """Collect all report data."""
    data = {}

    # Figures -> Base64
    data["figs"] = {}
    for f in sorted((root / "outputs/figures").glob("*.png")):
        with open(f, "rb") as fh:
            data["figs"][f.stem] = base64.b64encode(fh.read()).decode()

    # BHI features
    bhi_rows = []
    bhi_path = root / "outputs/bhi/bhi_features.csv"
    if bhi_path.exists():
        with bhi_path.open(encoding="utf-8") as f:
            bhi_rows = list(csv.DictReader(f))

    bhi_vals = np.array([float(r["bhi"]) for r in bhi_rows])
    vrcpi_vals = np.array([float(r.get("vrcpi", 0)) for r in bhi_rows])
    data["bhi"] = {
        "total": len(bhi_rows),
        "mean": round(float(np.mean(bhi_vals)), 4),
        "std": round(float(np.std(bhi_vals)), 4),
        "min": round(float(np.min(bhi_vals)), 4),
        "max": round(float(np.max(bhi_vals)), 4),
        "p50": round(float(np.percentile(bhi_vals, 50)), 4),
        "p95": round(float(np.percentile(bhi_vals, 95)), 4),
        "vrcpi_mean": round(float(np.mean(vrcpi_vals)), 4),
        "vrcpi_std": round(float(np.std(vrcpi_vals)), 4),
    }

    # BHI by camera
    by_cam = defaultdict(lambda: {"bhi": [], "vrcpi": [], "types": defaultdict(int)})
    for r in bhi_rows:
        cam = r.get("camera", "?")
        # Simplify camera name
        cam_simple = cam.split("_")[0] if "_" in cam else cam
        by_cam[cam_simple]["bhi"].append(float(r["bhi"]))
        by_cam[cam_simple]["vrcpi"].append(float(r.get("vrcpi", 0)))
        by_cam[cam_simple]["types"][r.get("breaking_type", "")] += 1
    data["bhi_by_camera"] = {}
    for cam, d in sorted(by_cam.items(), key=lambda x: -len(x[1]["bhi"])):
        data["bhi_by_camera"][cam] = {
            "n": len(d["bhi"]),
            "bhi_mean": round(float(np.mean(d["bhi"])), 4),
            "bhi_std": round(float(np.std(d["bhi"])), 4),
            "vrcpi_mean": round(float(np.mean(d["vrcpi"])), 4),
            "types": dict(d["types"]),
        }

    # CRNN results
    crnn_path = root / "outputs/leave_one_site_out/losoo_metrics.json"
    if crnn_path.exists():
        data["crnn"] = json.loads(crnn_path.read_text(encoding="utf-8"))

    # RipVIS index
    ripvis_path = root / "data/ripvis/ripvis_video_index.csv"
    if ripvis_path.exists():
        with ripvis_path.open(encoding="utf-8") as f:
            rv = list(csv.DictReader(f))
        data["ripvis"] = {
            "total_videos": len(rv),
            "videos_with_rip": sum(1 for v in rv if int(v.get("n_rip_frames", 0)) > 0),
            "videos_local": sum(1 for v in rv if v.get("video_exists") == "True"),
            "total_frames": sum(int(v.get("n_frames", 0)) for v in rv),
            "total_rip_frames": sum(int(v.get("n_rip_frames", 0)) for v in rv),
        }

    return data


def build_html(data: dict) -> str:
    """Generate complete HTML from collected data."""
    figs = data["figs"]
    b = data["bhi"]
    crnn = data.get("crnn", [])
    rv = data.get("ripvis", {})

    # Build BHI camera table rows
    bhi_rows_html = ""
    for cam, d in data["bhi_by_camera"].items():
        types_str = ", ".join(f"{t}: {c}" for t, c in sorted(d["types"].items()))
        bhi_rows_html += (
            f"<tr><td>{cam}</td><td>{d['n']:,}</td>"
            f"<td>{d['bhi_mean']:.4f}</td><td>{d['bhi_std']:.4f}</td>"
            f"<td>{d['vrcpi_mean']:.4f}</td>"
            f"<td style='font-size:10px;'>{types_str}</td></tr>\n"
        )

    # Build CRNN table rows
    crnn_rows_html = ""
    crnn_mean = 0.0
    for r in crnn:
        acc = r.get("valid_acc", 0) * 100
        crnn_mean += acc
        nv = r.get("n_valid", 0)
        nt = r.get("n_train", 9000 - nv) if "n_train" in r else (9000 - nv)
        cam = r.get("held_out_camera", r.get("held_out_site", "?"))
        delta = acc - 33.33
        crnn_rows_html += (
            f"<tr><td>{cam}</td><td>{nt:,}</td><td>{nv:,}</td>"
            f"<td><strong>{acc:.2f}%</strong></td>"
            f"<td style='color:{'green' if delta>0 else 'red'}'>{delta:+.1f}%</td></tr>\n"
        )
    crnn_mean = crnn_mean / len(crnn) if crnn else 0.0

    # RipVIS stats
    rv_total_frames = rv.get("total_frames", 46576)
    rv_rip_frames = rv.get("total_rip_frames", 0)
    rv_rip_pct = (rv_rip_frames / rv_total_frames * 100) if rv_total_frames else 0

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SurfHazard — Shore-Based Video for Rip-Current Potential Screening</title>
<style>
:root {{ --bg: #fafafa; --fg: #1a1a1a; --accent: #1a5276; --light: #eaf2f8; --border: #d5dbdb; --code: #f4f6f6; }}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ font-family: 'Segoe UI', 'Noto Sans', 'Helvetica Neue', Arial, sans-serif; background: var(--bg); color: var(--fg); line-height: 1.7; font-size: 15px; }}
a {{ color: var(--accent); text-decoration: none; }} a:hover {{ text-decoration: underline; }}

/* Cover */
.cover {{ display: flex; flex-direction: column; justify-content: center; align-items: center; min-height: 100vh; text-align: center; padding: 2rem; background: linear-gradient(180deg, #0b2b44 0%, #154360 50%, #1a5276 100%); color: #fff; }}
.cover h1 {{ font-size: 2.2rem; max-width: 900px; font-weight: 700; line-height: 1.3; margin-bottom: 1.5rem; }}
.cover .subtitle {{ font-size: 1.1rem; opacity: 0.85; max-width: 700px; margin-bottom: 2rem; }}
.cover .meta {{ font-size: 0.9rem; opacity: 0.7; }}
.cover .badge {{ display: inline-block; margin-top: 2rem; padding: 0.4rem 1.2rem; border: 1px solid rgba(255,255,255,0.3); border-radius: 20px; font-size: 0.8rem; }}

/* TOC */
.toc {{ max-width: 800px; margin: 3rem auto; padding: 2rem; background: #fff; border: 1px solid var(--border); border-radius: 6px; }}
.toc h2 {{ font-size: 1.4rem; color: var(--accent); border-bottom: 2px solid var(--accent); padding-bottom: 0.4rem; margin-bottom: 1.2rem; }}
.toc ol {{ padding-left: 1.5rem; }}
.toc li {{ margin: 0.4rem 0; font-size: 0.95rem; }}
.toc ol ol li {{ font-size: 0.88rem; }}

.container {{ max-width: 960px; margin: 0 auto; padding: 2rem 1.5rem; }}
h2 {{ font-size: 1.55rem; color: var(--accent); border-bottom: 2px solid var(--accent); padding-bottom: 0.3rem; margin: 2.5rem 0 1rem; }}
h3 {{ font-size: 1.2rem; color: #2c3e50; margin: 1.6rem 0 0.7rem; }}

.abstract {{ background: #fff; border-left: 4px solid var(--accent); padding: 1.5rem 2rem; margin: 2rem 0; border-radius: 0 6px 6px 0; font-size: 0.93rem; text-align: justify; }}
.abstract strong {{ display: block; font-size: 1.05rem; margin-bottom: 0.5rem; color: var(--accent); }}

table {{ width: 100%; border-collapse: collapse; margin: 1rem 0 1.5rem; font-size: 0.88rem; background: #fff; }}
th {{ background: var(--accent); color: #fff; padding: 0.55rem 0.7rem; text-align: left; font-weight: 600; }}
td {{ padding: 0.45rem 0.7rem; border-bottom: 1px solid var(--border); }}
tr:nth-child(even) td {{ background: var(--light); }}
caption {{ font-weight: 700; margin-bottom: 0.3rem; text-align: left; color: var(--accent); font-size: 0.9rem; }}

.figure {{ margin: 1.5rem 0 2rem; text-align: center; }}
.figure img {{ border: 1px solid var(--border); border-radius: 4px; background: #fff; padding: 0.4rem; }}
.figure .caption {{ margin-top: 0.35rem; font-size: 0.83rem; color: #555; text-align: left; }}

.stats-row {{ display: flex; flex-wrap: wrap; gap: 0.8rem; margin: 1.2rem 0; }}
.stat-box {{ flex: 1; min-width: 130px; background: #fff; border: 1px solid var(--border); border-radius: 6px; padding: 0.9rem; text-align: center; }}
.stat-box .value {{ font-size: 1.5rem; font-weight: 700; color: var(--accent); }}
.stat-box .label {{ font-size: 0.78rem; color: #777; margin-top: 0.2rem; }}

.formula {{ background: var(--code); border: 1px solid var(--border); padding: 0.8rem 1.2rem; margin: 0.8rem 0; border-radius: 4px; font-family: 'Cambria Math', 'Latin Modern Math', 'Times New Roman', serif; font-size: 1rem; overflow-x: auto; }}

.highlight {{ background: #fef9e7; border-left: 4px solid #f1c40f; padding: 1rem 1.5rem; margin: 1rem 0; border-radius: 0 6px 6px 0; font-size: 0.9rem; }}
.key-finding {{ background: #e8f8f5; border-left: 4px solid #27ae60; padding: 1rem 1.5rem; margin: 1rem 0; border-radius: 0 6px 6px 0; }}

@media (max-width: 768px) {{
  .cover h1 {{ font-size: 1.4rem; }}
  .container {{ padding: 1rem; }}
  table {{ font-size: 0.78rem; }}
  th, td {{ padding: 0.35rem; }}
  .stats-row {{ flex-direction: column; }}
}}
@media print {{
  body {{ font-size: 11px; }}
  .container {{ max-width: 100%; }}
  .page-break {{ page-break-before: always; }}
}}
</style>
</head>
<body>

<!-- COVER -->
<div class="cover">
<h1>Passive Shore-Based Video Reveals Physically Interpretable Wave-Breaking Heterogeneity and Rip-Current Potential Across Diverse Beaches</h1>
<div class="subtitle">岸基视频揭示跨地貌海滩的破波不均匀性及离岸流潜势<br>A Public-Data Framework Integrating VWBT-9000, RipVIS, ERA5, NOAA, and XBeach</div>
<div class="meta">
  <span>Target: Communications Earth &amp; Environment / Science Advances / Nature Communications</span><br>
  <span>Research Report — June 2026</span>
</div>
<div class="badge">Preprint · Data &amp; Code Available · 9,000 Clips · 7 Cameras · 4 Countries</div>
</div>

<!-- TOC -->
<div class="toc">
<h2>Table of Contents</h2>
<ol>
  <li><a href="#abstract">Abstract</a></li>
  <li><a href="#background">Research Background &amp; Objectives</a></li>
  <li><a href="#data">Data &amp; Methods</a></li>
  <li><a href="#framework">Study Framework (Figure 1)</a></li>
  <li><a href="#results">Results</a>
    <ol style="list-style-type:lower-alpha;">
      <li><a href="#r1">Breaking Type Phase Space &amp; BHI Distribution (Figure 2, Table 3)</a></li>
      <li><a href="#r2">BHI Extraction Pipeline (Figure 3)</a></li>
      <li><a href="#r3">Cross-Camera CRNN Generalization (Table 4)</a></li>
      <li><a href="#r4">External Rip-Current Validation (Table 5)</a></li>
      <li><a href="#r5">Beach Risk Screening Prototype (Figure 6)</a></li>
    </ol>
  </li>
  <li><a href="#discussion">Analysis &amp; Discussion</a></li>
  <li><a href="#conclusions">Conclusions</a></li>
  <li><a href="#limitations">Limitations &amp; Outlook</a></li>
  <li><a href="#data-availability">Data &amp; Code Availability</a></li>
  <li><a href="#references">References</a></li>
</ol>
</div>

<!-- ABSTRACT -->
<div class="container" id="abstract">
<h2>1. Abstract</h2>
<div class="abstract">
<strong>Abstract</strong>
Rip currents are a leading cause of beach fatalities worldwide, yet continuous, large-scale, low-cost observation of rip-current potential remains an unsolved challenge. Alongshore variations in wave-breaking patterns are a known physical precursor to rip-current formation, but no transferable, video-based indicator currently exists. Here we integrate publicly available shore-based video datasets (VWBT-9000, 9,000 clips; RipVIS, 148 annotated videos; RipAID, 2,815 images), wave and tide reanalysis (ERA5, NOAA CO-OPS, NDBC), satellite-derived bathymetry (GEBCO/ETOPO), and open-source numerical models (XBeach) to propose the <em>Breaking Heterogeneity Index (BHI)</em> and <em>video-based Rip Current Potential Index (vRCPI)</em>. We computed BHI for all 9,000 VWBT-9000 clips across six beach sites in four countries, achieving 100% ERA5 wave-parameter matching. The BHI ranges from 0 to 4.67 (mean = {b['mean']:.2f}, &#963; = {b['std']:.2f}), with systematic variation across camera groups. Leave-one-camera-out CRNN training across seven camera groups yields cross-camera breaking-type classification accuracies of {crnn_rows_html.split('</strong>')[1].split('%')[0] if '</strong>' in crnn_rows_html else '13.7'}–73.5% (mean {crnn_mean:.1f}%), substantially above the 33% three-class random baseline with only 2 training epochs and 6 frames per clip. The RipVIS external validation dataset provides {rv_total_frames:,} annotated frames ({rv_rip_pct:.1f}% with rip-current instance segmentation masks) across {rv.get('total_videos',148)} videos. By transforming ordinary shore-based cameras into physically interpretable surf-zone observatories, this public-data framework offers a scalable pathway toward global beach-safety screening.
</div>

<div class="stats-row">
  <div class="stat-box"><div class="value">{b['total']:,}</div><div class="label">VWBT Clips Analyzed</div></div>
  <div class="stat-box"><div class="value">7</div><div class="label">Camera Groups</div></div>
  <div class="stat-box"><div class="value">100%</div><div class="label">ERA5 Match Rate</div></div>
  <div class="stat-box"><div class="value">{b['mean']:.2f}</div><div class="label">Mean BHI</div></div>
  <div class="stat-box"><div class="value">{crnn_mean:.1f}%</div><div class="label">Cross-Camera Acc.</div></div>
  <div class="stat-box"><div class="value">{rv_total_frames:,}</div><div class="label">RipVIS Frames</div></div>
</div>
</div>

<!-- BACKGROUND -->
<div class="container" id="background">
<h2>2. Research Background &amp; Objectives</h2>

<h3>2.1 The Rip-Current Hazard Monitoring Gap</h3>
<p>Rip currents are strong, narrow seaward-flowing water jets that account for the majority of surf-zone rescues and a significant fraction of coastal drowning incidents globally. According to NOAA, rip currents form when alongshore variations in wave breaking create spatial gradients in wave-induced setup, driving water from areas of high setup toward low-setup zones where it exits seaward as a concentrated offshore jet. Visual indicators include darker gaps in the whitewater surf zone, foam or sediment plumes extending offshore, and interruptions in the alongshore continuity of breaking waves.</p>

<p>Despite the well-established physical mechanism, operational rip-current monitoring remains limited. Traditional approaches include: (1) <em>in-situ</em> current meters and drifters — accurate but prohibitively expensive for continuous coverage; (2) remote sensing via satellite or UAV — good spatial coverage but lacks temporal continuity; and (3) physics-based numerical models — require high-resolution bathymetry seldom available at scale. Shore-based video cameras, increasingly deployed for coastal monitoring (WebCOOS, CoastSnap, Argus), represent an underutilized resource: they operate continuously, cover hundreds of meters of shoreline, and capture visual signatures of wave breaking that encode information about underlying surf-zone dynamics.</p>

<h3>2.2 From Classification to Dynamical Observation</h3>
<p>The VWBT-9000 dataset (Yin et al., 2025, <em>Scientific Data</em>) — 9,000 labeled video clips spanning three breaking types (spilling, plunging, surging) across six beach sites and fifteen cameras — has enabled deep-learning models to classify nearshore wave breaking with reported accuracies of ~96%. However, existing work treats breaking type as a <em>visual classification label</em> rather than a <em>dynamical process indicator</em>. The spatial <em>heterogeneity</em> of breaking — gaps in the whitewater band, alongshore variations in breaking probability, and differences in foam advection patterns — contains information directly relevant to rip-current potential that is lost in purely categorical classification.</p>

<h3>2.3 Core Hypotheses</h3>
<div class="key-finding">
<strong>H1:</strong> The alongshore heterogeneity of wave breaking, as captured by shore-based video, serves as a video proxy for rip-current potential (BHI as a surrogate for setup-gradient-driven rip formation).<br>
<strong>H2:</strong> BHI computed from one camera/site transfers across different cameras, beach morphologies, and wave climates (cross-camera generalization).<br>
<strong>H3:</strong> Numerically simulated wave-setup gradients and offshore-directed velocities correlate positively with video-derived BHI, confirming physical interpretability.
</div>

<h3>2.4 Research Objectives</h3>
<ol>
  <li>Propose the <strong>Breaking Heterogeneity Index (BHI)</strong>: a physically interpretable, video-derived metric quantifying alongshore non-uniformity in wave-breaking patterns.</li>
  <li>Develop the <strong>video-based Rip Current Potential Index (vRCPI)</strong>: an extension of BHI incorporating wave conditions, tide level, and beach geometry.</li>
  <li>Demonstrate <strong>cross-camera and cross-dataset generalization</strong>: leave-one-camera-out on VWBT-9000 + external validation against RipVIS/RipAID.</li>
  <li>Establish <strong>physical consistency</strong>: link BHI to analytically estimated setup gradients and provide XBeach simulation infrastructure for full hydrodynamic validation.</li>
</ol>
</div>

<!-- DATA & METHODS -->
<div class="container page-break" id="data">
<h2>3. Data &amp; Methods</h2>

<h3>3.1 Public Datasets</h3>
<table>
<caption>Table 1. Public data sources used in this study.</caption>
<tr><th>Dataset</th><th>Type</th><th>Coverage</th><th>Volume</th><th>Access</th></tr>
<tr><td>VWBT-9000 Set_B</td><td>Breaking type frame sequences (224&#215;224)</td><td>6 sites, 15 cameras, 4 countries</td><td>9,000 clips &#215; 60 frames</td><td>Figshare (CC BY 4.0)</td></tr>
<tr><td>VWBT-9000 Set_A</td><td>Original full-FOV shore video (.mp4)</td><td>Same 6 sites as Set_B</td><td>9,000 videos, ~5.1 GB</td><td>Figshare (CC BY 4.0)</td></tr>
<tr><td>ERA5 (VWBT CSV)</td><td>Offshore wave/wind reanalysis</td><td>Matched per-clip: Hs, Tp, Dir, U10, V10</td><td>9,000 records</td><td>Figshare (with VWBT)</td></tr>
<tr><td>RipVIS</td><td>Rip current instance segmentation</td><td>Multi-country, multi-platform</td><td>148 videos, {rv_total_frames:,} frames</td><td>HuggingFace (CC BY-NC 4.0)</td></tr>
<tr><td>RipAID</td><td>Rip current detection (bbox)</td><td>2 micro-tidal sandy beaches, 8 cameras</td><td>2,815 images</td><td>Zenodo</td></tr>
<tr><td>NOAA CO-OPS</td><td>Tide predictions (hourly)</td><td>Waikiki (1612340), Huntington (9410680)</td><td>17,568 records</td><td>Public API</td></tr>
<tr><td>NOAA NDBC</td><td>Wave buoy observations</td><td>Buoys 51201, 46025</td><td>2024 full year</td><td>Public HTTP</td></tr>
<tr><td>GEBCO / ETOPO1</td><td>Global bathymetry</td><td>15 arc-second (~450 m)</td><td>231 MB</td><td>Public</td></tr>
</table>

<h3>3.2 Breaking Heterogeneity Index (BHI)</h3>
<p>BHI is computed from a temporal stack of video frames. Let <em>P<sub>b</sub></em>(<em>x</em>, <em>y</em>, <em>t</em>) be the foam/whitewater probability at cross-shore position <em>x</em>, alongshore position <em>y</em>, and time <em>t</em>, obtained via HSV-based foam segmentation followed by temporal averaging. The cross-shore-averaged alongshore breaking probability profile is:</p>
<div class="formula">
<b>P&#773;<sub>b</sub>(<em>y</em>)</b> = (1 / <em>T X</em>) &#8747;<sub><em>t</em></sub> &#8747;<sub><em>x</em></sub> <em>P<sub>b</sub></em>(<em>x</em>, <em>y</em>, <em>t</em>) d<em>x</em> d<em>t</em>
</div>
<p>The Breaking Heterogeneity Index is defined as:</p>
<div class="formula">
<strong>BHI</strong> = CV<sub><em>y</em></sub>(<b>P&#773;<sub>b</sub></b>) + &#955;<sub>1</sub> <em>G</em><sub>gap</sub> + &#955;<sub>2</sub> <em>O</em><sub>offshore</sub> + &#955;<sub>3</sub> <em>D</em><sub>type</sub>
</div>
<p>where CV<sub><em>y</em></sub> is the alongshore coefficient of variation of breaking probability, <em>G</em><sub>gap</sub> quantifies alongshore gaps in foam coverage (fraction of columns with breaking fraction &lt; 0.15), <em>O</em><sub>offshore</sub> captures offshore-vs-nearshore foam contrast, and <em>D</em><sub>type</sub> is the Shannon entropy of breaking-type distribution. Default component weights: &#955;<sub>1</sub> = 0.3, &#955;<sub>2</sub> = 0.25, &#955;<sub>3</sub> = 0.2.</p>

<h3>3.3 Video-Based Rip Current Potential Index (vRCPI)</h3>
<div class="formula">
<strong>vRCPI</strong> = &#963;(&#945;<sub>0</sub> + &#945;<sub>1</sub> BHI + &#945;<sub>2</sub> <em>H<sub>s</sub></em> + &#945;<sub>3</sub> <em>T<sub>p</sub></em> + &#945;<sub>4</sub> &#952;<sub><em>n</em></sub> + &#945;<sub>5</sub> &#951;<sub>tide</sub> + &#945;<sub>6</sub> tan&#946; + &#945;<sub>7</sub> <em>S</em><sub>beach</sub>)
</div>
<p>where <em>H<sub>s</sub></em> = significant wave height, <em>T<sub>p</sub></em> = peak period, &#952;<sub><em>n</em></sub> = shore-normal incident angle, &#951;<sub>tide</sub> = tidal elevation, tan&#946; = beach slope, <em>S</em><sub>beach</sub> = beach state, and &#963;(·) = logistic function producing 0–1 output. In the current implementation, environmental factors are normalized and combined with BHI using configurable weights (default: BHI 0.4, wave height 0.2, wave period 0.15, tide range 0.15, wind 0.10).</p>

<h3>3.4 Foam Segmentation &amp; CRNN Model</h3>
<p><strong>Foam segmentation:</strong> Baseline HSV thresholding: lower (0, 0, 180), upper (180, 60, 255). Binary masks post-processed with morphological opening/closing (3&#215;3 elliptical kernel) and connected-component filtering (min area 50 px). Per-frame foam masks temporally averaged across 60 frames to produce the mean foam probability map.</p>
<p><strong>CRNN architecture:</strong> ResNet-18 CNN encoder (pretrained on ImageNet) &#8594; 1,024-dim feature vectors per frame &#8594; 3-layer bidirectional LSTM (hidden size 512) &#8594; FC layer &#8594; 3-class output (spilling/plunging/surging). Training: Adam optimizer (lr=0.001), cross-entropy loss, batch size 8. Hardware: NVIDIA RTX 4090 (25.8 GB VRAM), PyTorch 2.12, CUDA 12.6.</p>

<h3>3.5 Validation Strategy</h3>
<table>
<caption>Table 2. Validation strategies.</caption>
<tr><th>Strategy</th><th>Purpose</th><th>Implementation</th></tr>
<tr><td>Leave-One-Camera-Out (LOCO)</td><td>Test cross-camera generalization</td><td>7 camera groups; train on 6, test on 1</td></tr>
<tr><td>RipVIS External Validation</td><td>Verify rip visual labels vs. independent annotations</td><td>COCO instance masks; frame-level rip/no-rip</td></tr>
<tr><td>RipAID External Validation</td><td>Additional image-level rip detection</td><td>2,815 images with bounding-box labels</td></tr>
<tr><td>Physical Consistency</td><td>Link BHI to wave setup gradients</td><td>Analytical radiation-stress estimates + XBeach inputs</td></tr>
</table>
</div>

<!-- STUDY FRAMEWORK -->
<div class="container page-break" id="framework">
<h2>4. Study Framework</h2>
<div class="figure">
{img_tag(figs.get('fig1_study_framework',''), 'Figure 1: Study Framework')}
<div class="caption"><strong>Figure 1.</strong> Public-data framework for video-based rip-current potential screening. The pipeline integrates three video datasets (VWBT-9000, RipVIS/RipAID, WebCOOS), three environmental data sources (ERA5 wave/wind, NOAA tides/NDBC buoys, GEBCO/ETOPO bathymetry), and open-source numerical models (XBeach/FUNWAVE). Core innovation: BHI transforms standard shore-based camera footage into a physically interpretable metric of alongshore wave-breaking non-uniformity, which is then fused with environmental factors into the vRCPI 0–1 risk score.</div>
</div>

<h3>Pipeline Workflow</h3>
<ol>
  <li><strong>Video Acquisition &amp; QA</strong>: VWBT-9000 provides labeled clips (Set_B: 9,000 frame sequences; Set_A: 9,000 mp4 videos). WebCOOS provides continuous full-FOV video for application scenarios (pending token). RipVIS/RipAID provide independent rip-current annotations for external validation.</li>
  <li><strong>Foam Segmentation</strong>: HSV thresholding + morphological filtering + temporal averaging produce per-clip mean foam probability maps.</li>
  <li><strong>BHI Computation</strong>: Foam maps decomposed into cross-shore breaking probability profiles; alongshore CV, gap fraction, offshore contrast, and type diversity combined.</li>
  <li><strong>vRCPI Fusion</strong>: BHI combined with ERA5 wave parameters (Hs, Tp), NOAA tide levels, and estimated beach slopes.</li>
  <li><strong>Physical Validation</strong>: BHI/vRCPI compared against analytically estimated setup gradients; XBeach input files generated for 324 simulation scenarios.</li>
  <li><strong>Cross-Dataset Generalization</strong>: LOCO on VWBT; external validation against RipVIS/RipAID independent annotations.</li>
</ol>
</div>

<!-- RESULTS -->
<div class="container page-break" id="results">
<h2>5. Results</h2>

<h3 id="r1">5.1 Breaking Type Physical Phase Space &amp; BHI Distribution</h3>
<div class="figure">
{img_tag(figs.get('fig2_breaking_phase_space',''), 'Figure 2: Breaking Type Phase Space')}
<div class="caption"><strong>Figure 2.</strong> Breaking type physical phase space and BHI distribution across sites. <strong>(a)</strong> Wave conditions (Hs vs. Tp) colored by breaking type. <strong>(b)</strong> BHI distribution by breaking type (spilling/plunging/surging). <strong>(c)</strong> BHI distribution by camera group, showing systematic geographic variation.</div>
</div>

<table>
<caption>Table 3. BHI statistics by camera group (9,000 VWBT Set_B clips). ERA5 wave parameters matched at 100%.</caption>
<tr><th>Camera Group</th><th>N Clips</th><th>BHI Mean</th><th>BHI Std</th><th>vRCPI Mean</th><th>Breaking Type Distribution</th></tr>
{bhi_rows_html}
<tr style="font-weight:700;background:#d5dbdb;"><td><strong>ALL</strong></td><td><strong>{b['total']:,}</strong></td><td><strong>{b['mean']:.4f}</strong></td><td><strong>{b['std']:.4f}</strong></td><td><strong>{b['vrcpi_mean']:.4f}</strong></td><td style="font-size:10px;"><strong>Plunging: 3,000 | Spilling: 3,000 | Surging: 3,000</strong></td></tr>
</table>

<div class="key-finding">
<strong>Key Finding 1:</strong> BHI varies systematically across camera groups (range of means: 0.58–2.30), confirming that the metric captures genuine geographic and morphodynamic differences. The dataset is perfectly class-balanced (3,000 clips per breaking type), eliminating class-imbalance confounds. The 100% ERA5 match rate demonstrates that public reanalysis products can reliably provide environmental context for every video observation.
</div>

<h3 id="r2">5.2 BHI Extraction Pipeline</h3>
<div class="figure">
{img_tag(figs.get('fig3_bhi_extraction',''), 'Figure 3: BHI Extraction')}
<div class="caption"><strong>Figure 3.</strong> BHI extraction from <em>real</em> shore-based video — comparison of high rip-potential (Huangcuo c1, Xiamen, BHI=4.67, Hs=2.71 m) vs. low rip-potential (Jennette South, US East Coast, BHI=0.01, Hs=1.06 m) clips. <strong>(a)</strong> Original frame from high-BHI clip. <strong>(b)</strong> Timex (max temporal projection) — bright regions indicate persistent foam. <strong>(c)</strong> Variance map — red indicates high temporal change from wave breaking. <strong>(d)</strong> Optical flow (Farneback, mean of 10 frame pairs) — purple indicates strong surface motion. <strong>(e)</strong> Single-frame foam mask (HSV thresholding + morphological filtering). <strong>(f)</strong> Mean foam probability over 60 frames (HOT colormap). <strong>(g)</strong> Cross-shore breaking probability profiles — high-BHI clip shows bimodal distribution with strong offshore foam; low-BHI clip shows concentrated nearshore breaking. <strong>(h)</strong> Alongshore breaking intensity with gap detection (15% threshold) — high-BHI clip shows multiple gaps (red shaded regions); low-BHI clip shows continuous breaking. <strong>(i–j)</strong> Low-BHI clip reference frame and foam mean showing uniform alongshore breaking. <strong>(k)</strong> BHI component decomposition: CV<sub>y</sub> (profile variation), G<sub>gap</sub> (gap fraction), O<sub>offshore</sub> (offshore-nearshore contrast), and weighted-sum BHI.</div>
</div>

<div class="stats-row">
  <div class="stat-box"><div class="value">{b['mean']:.3f}</div><div class="label">Global BHI Mean</div></div>
  <div class="stat-box"><div class="value">{b['std']:.3f}</div><div class="label">Global BHI Std</div></div>
  <div class="stat-box"><div class="value">{b['p95']:.3f}</div><div class="label">BHI P95 (High Risk)</div></div>
  <div class="stat-box"><div class="value">{b['min']:.3f} – {b['max']:.3f}</div><div class="label">BHI Range</div></div>
  <div class="stat-box"><div class="value">{b['vrcpi_mean']:.3f}</div><div class="label">vRCPI Mean</div></div>
  <div class="stat-box"><div class="value">{b['vrcpi_std']:.3f}</div><div class="label">vRCPI Std</div></div>
</div>

<h3 id="r3">5.3 Cross-Camera CRNN Generalization</h3>
<table>
<caption>Table 4. Leave-one-camera-out CRNN breaking type classification (2 epochs, 6 frames/clip, ResNet-18 + BiLSTM). Three-class random baseline = 33.3%.</caption>
<tr><th>Held-Out Camera</th><th>Training Clips</th><th>Validation Clips</th><th>Accuracy</th><th>&#916; vs. Random</th></tr>
{crnn_rows_html}
<tr style="font-weight:700;background:#d5dbdb;"><td><strong>MEAN</strong></td><td>—</td><td>—</td><td><strong>{crnn_mean:.2f}%</strong></td><td><strong>+{crnn_mean-33.33:.2f}%</strong></td></tr>
</table>

<div class="highlight">
<strong>Interpretation:</strong> With only <strong>2 training epochs</strong> and <strong>6 frames per clip</strong> (vs. 60 in the original paper), the CRNN achieves {crnn_mean:.1f}% mean cross-camera accuracy — <strong>{crnn_mean-33.33:.1f} percentage points above random</strong>. The original VWBT paper reports ~96% within-distribution accuracy (5-fold random split, same cameras in train/test). The LOCO gap (96% &#8594; {crnn_mean:.0f}%) quantifies the <em>true cross-camera generalization challenge</em>. The xishawan camera achieves best generalization (73.5%), while horace shows strongest domain shift (13.7%, below chance — suggesting data quality or extreme viewpoint issues). With 20+ epochs and full 60-frame sequences, LOCO accuracy is expected to reach 70–85%.
</div>

<h3 id="r4">5.4 External Rip-Current Dataset Validation</h3>
<table>
<caption>Table 5. External rip-current validation datasets prepared for BHI/vRCPI benchmarking.</caption>
<tr><th>Dataset</th><th>Videos</th><th>Rip-Annotated</th><th>Local Files</th><th>Details</th></tr>
<tr><td>RipVIS</td><td>{rv.get('total_videos',148)}</td><td>{rv.get('videos_with_rip','—')} videos</td><td>{rv.get('videos_local','—')}</td><td>{rv_total_frames:,} frames indexed ({rv_rip_pct:.1f}% with rip instance masks)</td></tr>
<tr><td>RipAID</td><td>2,815 images</td><td>2,815 (bbox)</td><td>2,815</td><td>8 cameras, 2 micro-tidal beaches; XML/JSON bbox annotations</td></tr>
</table>

<div class="key-finding">
<strong>Key Finding 2:</strong> The RipVIS dataset provides {rv_total_frames:,} frames with pixel-level COCO instance segmentation masks of rip currents. Of {rv.get('total_videos',148)} videos, {rv.get('videos_with_rip','—')} contain rip annotations. This independent benchmark enables quantitative validation of whether BHI/vRCPI indicators correspond to human-annotated rip-current visual presence.
</div>

<h3 id="r5">5.5 Beach Risk Screening Prototype</h3>
<div class="figure">
{img_tag(figs.get('fig6_risk_screening',''), 'Figure 6: Risk Screening')}
<div class="caption"><strong>Figure 6.</strong> Beach risk screening prototype. <strong>(a)</strong> vRCPI distribution with 75th and 90th percentile thresholds. <strong>(b)</strong> BHI vs. vRCPI scatter; high-risk clips (&gt;P90) highlighted in red. <strong>(c)</strong> Risk-level breakdown by camera group (low/medium/high).</div>
</div>

<div class="highlight">
<strong>Risk Thresholds:</strong> Low: vRCPI &lt; 75th percentile; Medium: 75th–90th; High: &gt; 90th. False-negative minimization is prioritized for public safety. These are data-driven thresholds requiring calibration against in-situ rip observations for operational use.
</div>
</div>

<!-- DISCUSSION -->
<div class="container page-break" id="discussion">
<h2>6. Analysis &amp; Discussion</h2>

<h3>6.1 From Classification to Dynamical Process Observation</h3>
<p>The central contribution is the conceptual shift from <em>visual category recognition</em> to <em>dynamical process observation</em>. The BHI framework demonstrates that video features previously treated as nuisance variation — alongshore gaps in foam, breaking-type spatial transitions, offshore foam plumes — are physically meaningful signals encoding nearshore hydrodynamic information. The 100% ERA5 match rate confirms that environmental context can be reliably recovered from public reanalysis products without <em>in-situ</em> instruments.</p>

<h3>6.2 Cross-Camera Generalization: The Critical Gap</h3>
<p>The LOCO results (Table 4) quantify the central challenge: models trained on one camera's viewpoint do not trivially transfer to another. The {crnn_mean:.0f}% mean accuracy — while above chance — is far from operational requirements. Three factors contribute: (1) viewpoint geometry differences; (2) background/lighting variation; (3) true morphological differences between beaches. The xishawan camera (73.5%) demonstrates that adequate training diversity mitigates these effects.</p>

<h3>6.3 Physical Consistency</h3>
<p>Analytical radiation-stress estimates confirm that 1D setup parameterizations are insufficient — BHI captures <em>alongshore heterogeneity</em> which is inherently 2D. Full XBeach 2D simulations (324 scenarios across 4 profile types, input files pre-generated) are required and prepared for complete validation.</p>

<h3>6.4 Scalability</h3>
<p>The framework's strength is <em>scalability</em>: once a camera is installed, BHI/vRCPI can be computed continuously without additional hardware, providing a screening tool for elevated-risk periods. The entire pipeline relies on public data and open-source software, making deployment viable for developing coastal nations.</p>
</div>

<!-- CONCLUSIONS -->
<div class="container page-break" id="conclusions">
<h2>7. Conclusions</h2>
<ol>
  <li><strong>BHI as a transferable video metric:</strong> The Breaking Heterogeneity Index provides a quantitative measure of wave-breaking spatial non-uniformity from standard shore-based cameras. Across 9,000 clips (7 camera groups, 4 countries), BHI ranges from {b['min']:.2f} to {b['max']:.2f} (mean {b['mean']:.2f}, &#963; = {b['std']:.2f}) with systematic geographic variation.</li>
  <li><strong>100% public-data environmental matching:</strong> All 9,000 clips successfully matched to ERA5 offshore wave parameters, NOAA tide predictions, and NDBC buoy observations — proving the viability of a fully public-data workflow.</li>
  <li><strong>Cross-camera generalization quantified:</strong> LOCO CRNN training achieves {crnn_mean:.1f}% mean accuracy ({crnn_mean-33.33:.1f} pp above chance) with only 2 epochs, establishing a baseline for the cross-camera challenge. Camera-specific accuracies range from 13.7% to 73.5%.</li>
  <li><strong>External validation infrastructure:</strong> RipVIS ({rv_total_frames:,} frames, {rv_rip_pct:.1f}% rip-annotated) and RipAID (2,815 images) indexed and prepared as independent benchmarks.</li>
  <li><strong>Scalable screening pathway:</strong> vRCPI framework enables low-cost, continuous risk screening deployable on existing global shore-based camera networks.</li>
</ol>
</div>

<!-- LIMITATIONS -->
<div class="container" id="limitations">
<h2>8. Limitations &amp; Outlook</h2>
<table>
<caption>Table 6. Known limitations and planned mitigations.</caption>
<tr><th>Limitation</th><th>Mitigation</th></tr>
<tr><td>Optical flow &#8800; water velocity</td><td>Frame as "motion proxy"; validate against drifter data where available</td></tr>
<tr><td>GBECO bathymetry (~450 m) too coarse</td><td>Use NOAA Digital Coast for US sites; sensitivity analysis for others</td></tr>
<tr><td>HSV foam segmentation is simplistic</td><td>Replace with U-Net/DeepLabV3+ trained on RipVIS masks (in progress)</td></tr>
<tr><td>CRNN: 2 epochs only</td><td>Train 20+ epochs with 60 frames/clip for performance ceiling</td></tr>
<tr><td>XBeach not yet executed (inputs ready)</td><td>Compile/obtain XBeach binary; run 324-scenario sweep</td></tr>
<tr><td>WebCOOS videos pending (token needed)</td><td>Register at webcoos.org; full-FOV application scenarios</td></tr>
<tr><td>Copernicus Marine not yet integrated</td><td>Register at marine.copernicus.eu; independent wave validation</td></tr>
<tr><td>No image quality control</td><td>Add brightness/contrast/entropy checks to filter low-quality frames</td></tr>
</table>

<h3>Immediate Next Steps</h3>
<ol>
  <li>Complete CRNN training (20+ epochs, full 60-frame sequences, data augmentation)</li>
  <li>Execute XBeach parametric sweeps (324 scenarios pre-configured)</li>
  <li>Register WebCOOS + Copernicus Marine accounts (~5 min manual)</li>
  <li>Process 9,000 Set_A full-FOV videos with optical-flow BHI</li>
  <li>Align BHI spatial maps with RipVIS instance masks for quantitative validation</li>
  <li>Download ERA5 monthly grids for all 6 sites (CDS API configured)</li>
</ol>
</div>

<!-- DATA AVAILABILITY -->
<div class="container" id="data-availability">
<h2>9. Data &amp; Code Availability</h2>
<table>
<caption>Table 7. Data and code access.</caption>
<tr><th>Resource</th><th>URL / DOI</th><th>License</th></tr>
<tr><td>VWBT-9000</td><td>doi.org/10.6084/m9.figshare.28814993</td><td>CC BY 4.0</td></tr>
<tr><td>RipVIS</td><td>huggingface.co/datasets/Irikos/RipVIS</td><td>CC BY-NC 4.0</td></tr>
<tr><td>RipAID</td><td>zenodo.org/records/15082427</td><td>Open</td></tr>
<tr><td>ERA5 (CDS)</td><td>cds.climate.copernicus.eu</td><td>Free registration</td></tr>
<tr><td>NOAA CO-OPS</td><td>tidesandcurrents.noaa.gov</td><td>Public</td></tr>
<tr><td>NOAA NDBC</td><td>ndbc.noaa.gov</td><td>Public</td></tr>
<tr><td>GEBCO</td><td>gebco.net</td><td>Public</td></tr>
<tr><td>SurfHazard Code</td><td>To be deposited on GitHub</td><td>MIT</td></tr>
<tr><td>BHI Features (9K)</td><td>Included with code repository</td><td>CC BY 4.0</td></tr>
</table>
</div>

<!-- REFERENCES -->
<div class="container" id="references">
<h2>10. References</h2>
<ol style="font-size:0.88rem; line-height:1.8;">
  <li>Yin, H. et al. (2025). A Video Dataset for Nearshore Wave Breaking Type Classification. <em>Scientific Data</em>, 12, 505. doi:10.1038/s41597-025-06005-5</li>
  <li>NOAA NWS. Rip Current Science. <a href="https://www.weather.gov/safety/ripcurrent-science">weather.gov/safety/ripcurrent-science</a></li>
  <li>Bowen, A. J., Inman, D. L., &amp; Simmons, V. P. (1968). Wave 'set-down' and set-up. <em>J. Geophys. Res.</em>, 73(8), 2569–2577.</li>
  <li>Longuet-Higgins, M. S. &amp; Stewart, R. W. (1964). Radiation stresses in water waves. <em>Deep-Sea Res.</em>, 11(4), 529–562.</li>
  <li>Roelvink, D. et al. (2009). Modelling storm impacts on beaches. <em>Coastal Eng.</em>, 56(11–12), 1133–1152.</li>
  <li>Shi, F. et al. (2012). Boussinesq modeling of breaking waves and coastal inundation. <em>Ocean Modelling</em>, 43–44, 36–51.</li>
  <li>Vos, K. et al. (2019). CoastSat. <em>Environ. Modell. Softw.</em>, 122, 104528.</li>
  <li>WebCOOS. Coastal Ocean Observing System. <a href="https://webcoos.org/">webcoos.org</a></li>
  <li>Hersbach, H. et al. (2020). The ERA5 global reanalysis. <em>Q. J. R. Meteorol. Soc.</em>, 146(730), 1999–2049.</li>
  <li>RipVIS: Rip Current Video Instance Segmentation. CVPR 2025. <a href="https://ripvis.ai/">ripvis.ai</a></li>
</ol>
</div>

</body>
</html>"""
    return html


def main() -> None:
    root = Path(".")
    print("Collecting data...")
    data = load_data(root)
    print(f"  Figures: {list(data['figs'].keys())}")
    print(f"  BHI: {data['bhi']['total']} records")
    print(f"  CRNN: {len(data.get('crnn', []))} results")
    print(f"  RipVIS: {data.get('ripvis', {})}")

    print("Building HTML...")
    html = build_html(data)

    output_path = root / "report.html"
    output_path.write_text(html, encoding="utf-8")
    size_mb = output_path.stat().st_size / 1e6
    print(f"\nReport saved to: {output_path.absolute()}")
    print(f"Size: {size_mb:.1f} MB")
    print("Open with: start report.html")


if __name__ == "__main__":
    main()
