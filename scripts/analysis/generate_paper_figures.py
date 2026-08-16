"""Generate all paper figures for the SurfHazard manuscript.

Figures:
  1: Study framework — data sources, sites, methodology flow
  2: Breaking type physical phase space (Iribarren number, Hs, Tp, beta)
  3: BHI extraction process — timex, foam mask, alongshore profile, BHI time series
  4: Cross-dataset validation — AUROC, calibration, confusion matrices
  5: Numerical simulation physical validation — BHI vs setup gradient, vRCPI vs U_offshore
  6: Beach risk screening prototype — vRCPI risk maps, uncertainty, failure cases

Usage:
  python scripts/analysis/generate_paper_figures.py --bhi-csv outputs/bhi/bhi_features.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


# Try importing plotting libraries
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.patches import FancyBboxPatch
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

try:
    import seaborn as sns
    HAS_SNS = True
except ImportError:
    HAS_SNS = False


# Site metadata
SITE_INFO = {
    "A": {"name": "Outer Banks, NC (Currituck + Jennette)", "country": "USA", "color": "#1f77b4"},
    "B": {"name": "Oak Island, NC", "country": "USA", "color": "#ff7f0e"},
    "C": {"name": "Horace Caldwell Pier, TX", "country": "USA", "color": "#2ca02c"},
    "D": {"name": "Point Reyes, CA", "country": "USA", "color": "#d62728"},
    "E": {"name": "Huangcuo, Xiamen", "country": "China", "color": "#9467bd"},
    "F": {"name": "Xisha Bay, Quanzhou", "country": "China", "color": "#8c564b"},
}

# Figure config
FIGSIZE_SINGLE = (6, 4)
FIGSIZE_DOUBLE = (10, 4)
FIGSIZE_FULL = (12, 8)
DPI = 300

try:
    from plot_style import FIG_DPI, use_science_style
    DPI = FIG_DPI
except ImportError:
    def use_science_style():  # type: ignore
        return {}


def load_bhi(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def infer_site(camera: str) -> str:
    cmap = {
        "currituck": "A", "jennette": "A",
        "oakisland": "B",
        "horace": "C",
        "tmmc": "D",
        "huangcuo": "E",
        "xishawan": "F",
    }
    for k, v in cmap.items():
        if k in camera.lower():
            return v
    return "?"


def fig1_study_framework(output_dir: Path) -> None:
    """Figure 1: Study framework overview diagram."""
    if not HAS_MPL:
        print("matplotlib not available, skipping Figure 1")
        return

    use_science_style()
    fig, ax = plt.subplots(figsize=FIGSIZE_FULL)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("Figure 1 | Public-data framework for video-based rip-current\n"
                 "potential screening across diverse beaches",
                 fontsize=14, fontweight="bold", pad=20)

    # Data boxes
    boxes = [
        (1, 8, 3, 1.5, "VWBT-9000\n6 sites, 9000 clips\nBreaking type labels", "#e8f5e9"),
        (5, 8, 3, 1.5, "RipVIS + RipAID\nRip current masks\n& bounding boxes", "#e3f2fd"),
        (9, 8, 2.5, 1.5, "WebCOOS\nFull-FOV video\nMulti-camera", "#fff3e0"),
        (1, 5.5, 3, 1.5, "ERA5 / Copernicus\nWave, wind reanalysis\nOffshore boundary", "#fce4ec"),
        (5, 5.5, 3, 1.5, "NOAA CO-OPS / NDBC\nTide, buoy validation\nWater level", "#f3e5f5"),
        (9, 5.5, 2.5, 1.5, "GEBCO / CoastSat\nBathymetry, shoreline\nBeach geometry", "#e0f2f1"),
    ]

    for x, y, w, h, text, color in boxes:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                              facecolor=color, edgecolor="gray", linewidth=1,
                              mutation_scale=10)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=9)

    # Processing arrow
    ax.annotate("", xy=(6, 4.5), xytext=(6, 7),
                arrowprops=dict(arrowstyle="->", lw=2, color="black"))
    ax.text(6.5, 5.8, "Video\nProcessing", ha="center", fontsize=10, fontweight="bold")

    # BHI box
    rect = FancyBboxPatch((3, 2.5), 6, 1.5, boxstyle="round,pad=0.1",
                          facecolor="#ffeb3b", edgecolor="black", linewidth=2,
                          mutation_scale=10)
    ax.add_patch(rect)
    ax.text(6, 3.25, "Breaking Heterogeneity Index (BHI) + vRCPI\n"
             "BHI = CV(P̄_b) + λ₁G_gap + λ₂O_offshore + λ₃D_type",
            ha="center", va="center", fontsize=11, fontweight="bold")

    # Output boxes
    ax.annotate("", xy=(2, 1), xytext=(6, 2.5),
                arrowprops=dict(arrowstyle="->", lw=2, color="black"))
    ax.annotate("", xy=(10, 1), xytext=(6, 2.5),
                arrowprops=dict(arrowstyle="->", lw=2, color="black"))

    ax.text(2, 0.5, "Physical Validation\nXBeach / FUNWAVE\nSetup gradient ↔ BHI",
            ha="center", fontsize=9, style="italic")
    ax.text(10, 0.5, "Cross-Dataset\nGeneralization\nLeave-one-site-out",
            ha="center", fontsize=9, style="italic")

    fig.tight_layout()
    fig.savefig(output_dir / "fig1_study_framework.png", dpi=DPI, bbox_inches="tight")
    fig.savefig(output_dir / "fig1_study_framework.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Figure 1 saved")


def fig2_breaking_phase_space(bhi_data: list[dict], output_dir: Path) -> None:
    """Figure 2: Breaking type physical phase space."""
    if not HAS_MPL or not bhi_data:
        print("  Figure 2 skipped (no data or no matplotlib)")
        return

    use_science_style()
    # Parse data by type and site
    by_type: dict[str, dict] = {t: {"wh": [], "tp": [], "site": []}
                                  for t in ["Plunging", "Spilling", "Surging"]}
    for row in bhi_data:
        btype = row.get("breaking_type", "")
        if btype not in by_type:
            continue
        wh = float(row.get("wave_height", 0))
        tp = float(row.get("wave_period", 0))
        if wh > 0 and tp > 0:
            by_type[btype]["wh"].append(wh)
            by_type[btype]["tp"].append(tp)
            by_type[btype]["site"].append(row.get("camera", "?")[0])

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    # Panel a: Hs vs Tp scatter by type
    ax = axes[0]
    colors = {"Plunging": "#2196F3", "Spilling": "#4CAF50", "Surging": "#FF5722"}
    for btype, data in by_type.items():
        if data["wh"]:
            ax.scatter(data["tp"], data["wh"], c=colors[btype], label=btype,
                      alpha=0.5, s=20, edgecolors="none")
    ax.set_xlabel("Peak Period Tp (s)")
    ax.set_ylabel("Significant Wave Height Hs (m)")
    ax.set_title("(a) Wave Conditions by Breaking Type")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel b: BHI distribution by type
    ax = axes[1]
    bhi_by_type: dict[str, list] = {}
    for row in bhi_data:
        btype = row.get("breaking_type", "")
        bhi = float(row.get("bhi", 0))
        bhi_by_type.setdefault(btype, []).append(bhi)

    positions = list(range(len(bhi_by_type)))
    bp_data = [bhi_by_type[t] for t in sorted(bhi_by_type.keys())]
    bp = ax.boxplot(bp_data, positions=positions, patch_artist=True, widths=0.5)
    for patch, t in zip(bp["boxes"], sorted(bhi_by_type.keys())):
        patch.set_facecolor(colors.get(t, "gray"))
    ax.set_xticklabels(sorted(bhi_by_type.keys()))
    ax.set_ylabel("BHI")
    ax.set_title("(b) BHI by Breaking Type")
    ax.grid(alpha=0.3, axis="y")

    # Panel c: BHI by site
    ax = axes[2]
    bhi_by_site: dict[str, list] = {}
    for row in bhi_data:
        site = row.get("site", "") or infer_site(row.get("camera", ""))
        bhi = float(row.get("bhi", 0))
        bhi_by_site.setdefault(site, []).append(bhi)

    site_order = sorted(bhi_by_site.keys())
    bp_data_site = [bhi_by_site[s] for s in site_order]
    bp2 = ax.boxplot(bp_data_site, positions=list(range(len(site_order))),
                     patch_artist=True, widths=0.5)
    for patch, s in zip(bp2["boxes"], site_order):
        patch.set_facecolor(SITE_INFO.get(s, {}).get("color", "gray"))
    ax.set_xticklabels([f"Site {s}\n{SITE_INFO.get(s,{}).get('name','')}" for s in site_order],
                       fontsize=7)
    ax.set_ylabel("BHI")
    ax.set_title("(c) BHI by Site")
    ax.grid(alpha=0.3, axis="y")

    fig.suptitle("Figure 2 | Breaking type physical phase space and BHI distribution",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "fig2_breaking_phase_space.png", dpi=DPI, bbox_inches="tight")
    fig.savefig(output_dir / "fig2_breaking_phase_space.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Figure 2 saved")


def fig3_bhi_extraction(output_dir: Path) -> None:
    """Figure 3: BHI extraction process schematic."""
    if not HAS_MPL:
        print("  Figure 3 skipped (no matplotlib)")
        return

    use_science_style()
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))

    # Panel descriptions (placeholder boxes for actual video frames)
    panels = [
        ("(a) Original video frame\n(full FOV)", "#e8eaf6"),
        ("(b) Timex image\n(max projection)", "#e8eaf6"),
        ("(c) Foam/whitewater mask\n(HSV threshold + morph.)", "#e8eaf6"),
        ("(d) Cross-shore breaking\nprobability P̄_b(y)", "#c8e6c9"),
        ("(e) Alongshore breaking\nintensity + gap detection", "#fff9c4"),
        ("(f) BHI time series\nwith rip/no-rip labels", "#ffccbc"),
    ]

    for ax, (title, color) in zip(axes.flat, panels):
        ax.set_facecolor(color)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        # Add placeholder text
        ax.text(0.5, 0.5, "[Video/Data]", ha="center", va="center",
                transform=ax.transAxes, fontsize=12, color="gray", style="italic")

    fig.suptitle("Figure 3 | BHI extraction from shore-based video",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "fig3_bhi_extraction.png", dpi=DPI, bbox_inches="tight")
    fig.savefig(output_dir / "fig3_bhi_extraction.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Figure 3 saved")


def fig4_ripvis_spatial(output_dir: Path) -> None:
    """Figure 4: BHI / foam-gap vs RipVIS masks (supplementary spatial experiment).

    Not a Bondi/Manly site map. SITE_INFO A–F is unused here. Reads
    outputs/validation/ripvis/ripvis_spatial_metrics.json produced by
    scripts/analysis/ripvis_spatial_consistency.py. Does not overwrite
    locked mixed-platform AUROC 0.41.
    """
    if not HAS_MPL:
        print("  Figure 4 skipped (no matplotlib)")
        return
    use_science_style()
    root = Path(__file__).resolve().parents[2]
    metrics_path = root / "outputs" / "validation" / "ripvis" / "ripvis_spatial_metrics.json"
    csv_path = root / "outputs" / "validation" / "ripvis" / "ripvis_spatial_video.csv"
    if not metrics_path.exists():
        print("  Figure 4 skipped (run scripts/analysis/ripvis_spatial_consistency.py first)")
        return
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    rows = []
    if csv_path.exists():
        with csv_path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    src = metrics.get("source_counts") or {}
    keys = list(src.keys())
    axes[0].bar(range(len(keys)), [src[k] for k in keys], color="#546e7a")
    axes[0].set_xticks(range(len(keys)))
    axes[0].set_xticklabels(keys, rotation=20, fontsize=8)
    axes[0].set_title("(a) Official PDF Source counts")
    axes[0].set_ylabel("n videos")

    auroc = metrics.get("auroc") or {}
    names, vals = [], []
    for k, block in auroc.items():
        if isinstance(block, dict) and block.get("auroc") is not None:
            names.append(k.replace("_", "\n"))
            vals.append(float(block["auroc"]))
    if names:
        axes[1].bar(range(len(names)), vals, color="#1565c0")
        axes[1].axhline(0.5, color="gray", ls="--", lw=1)
        axes[1].axhline(0.41, color="crimson", ls=":", lw=1, label="locked 0.41")
        axes[1].set_xticks(range(len(names)))
        axes[1].set_xticklabels(names, fontsize=6)
        axes[1].set_ylim(0, 1)
        axes[1].legend(fontsize=7)
    axes[1].set_title("(b) Video-level AUROC (train/val)")
    axes[1].set_ylabel("AUROC")

    ious = [float(r["iou_cols_mean"]) for r in rows
            if r.get("has_rip") in ("1", "True", True, 1)
            and r.get("iou_cols_mean") not in ("", "nan", None)]
    ious = [v for v in ious if np.isfinite(v)]
    if ious:
        axes[2].hist(ious, bins=12, color="#7e57c2", edgecolor="white")
        axes[2].axvline(np.median(ious), color="black", ls="--",
                        label=f"median {np.median(ious):.3f}")
        axes[2].legend(fontsize=7)
    axes[2].set_title("(c) Column IoU (has_rip videos)")
    axes[2].set_xlabel("IoU")

    fig.suptitle(
        "Figure 4 | Foam-gap vs RipVIS rip masks (supplementary; not Bondi geography)",
        fontweight="bold", fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "fig4_bhi_ripvis_spatial.png", dpi=DPI, bbox_inches="tight")
    fig.savefig(output_dir / "fig4_bhi_ripvis_spatial.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Figure 4 saved (RipVIS spatial; locked AUROC 0.41 not overwritten)")


def fig6_risk_screening(bhi_data: list[dict], output_dir: Path) -> None:
    """Figure 6: Beach risk screening prototype."""
    if not HAS_MPL or not bhi_data:
        print("  Figure 6 skipped (no data or no matplotlib)")
        return

    use_science_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    # Panel a: vRCPI histogram
    ax = axes[0]
    vrcpi_vals = [float(r.get("vrcpi", 0)) for r in bhi_data]
    ax.hist(vrcpi_vals, bins=30, color="#42a5f5", edgecolor="white", alpha=0.8)
    ax.axvline(x=np.percentile(vrcpi_vals, 75), color="orange", linestyle="--",
               label=f'75th pctl: {np.percentile(vrcpi_vals, 75):.3f}')
    ax.axvline(x=np.percentile(vrcpi_vals, 90), color="red", linestyle="--",
               label=f'90th pctl: {np.percentile(vrcpi_vals, 90):.3f}')
    ax.set_xlabel("vRCPI")
    ax.set_ylabel("Count")
    ax.set_title("(a) vRCPI Distribution")
    ax.legend(fontsize=8)

    # Panel b: BHI vs vRCPI scatter
    ax = axes[1]
    bhi_vals = [float(r.get("bhi", 0)) for r in bhi_data]
    colors = ["red" if v > np.percentile(vrcpi_vals, 90) else "gray"
              for v in vrcpi_vals]
    ax.scatter(bhi_vals, vrcpi_vals, c=colors, alpha=0.5, s=15, edgecolors="none")
    ax.set_xlabel("BHI")
    ax.set_ylabel("vRCPI")
    ax.set_title("(b) BHI vs vRCPI")
    ax.grid(alpha=0.3)

    # Panel c: Risk level breakdown by site
    ax = axes[2]
    high_thresh = np.percentile(vrcpi_vals, 90)
    med_thresh = np.percentile(vrcpi_vals, 75)

    site_risk: dict[str, dict] = {}
    for row in bhi_data:
        site = row.get("site", "") or infer_site(row.get("camera", ""))
        v = float(row.get("vrcpi", 0))
        site_risk.setdefault(site, {"low": 0, "medium": 0, "high": 0})
        if v >= high_thresh:
            site_risk[site]["high"] += 1
        elif v >= med_thresh:
            site_risk[site]["medium"] += 1
        else:
            site_risk[site]["low"] += 1

    site_order = sorted(site_risk.keys())
    x = np.arange(len(site_order))
    width = 0.25

    low_vals = [site_risk[s]["low"] for s in site_order]
    med_vals = [site_risk[s]["medium"] for s in site_order]
    high_vals = [site_risk[s]["high"] for s in site_order]

    ax.bar(x - width, low_vals, width, label="Low Risk", color="#4CAF50", alpha=0.8)
    ax.bar(x, med_vals, width, label="Medium Risk", color="#FFC107", alpha=0.8)
    ax.bar(x + width, high_vals, width, label="High Risk", color="#F44336", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Site {s}" for s in site_order], fontsize=8)
    ax.set_ylabel("Number of Clips")
    ax.set_title("(c) Risk Level by Site")
    ax.legend(fontsize=8)

    fig.suptitle("Figure 6 | Beach risk screening prototype with vRCPI",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "fig6_risk_screening.png", dpi=DPI, bbox_inches="tight")
    fig.savefig(output_dir / "fig6_risk_screening.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Figure 6 saved")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bhi-csv", type=Path, default=Path("outputs/bhi/bhi_features.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures"))
    parser.add_argument("--figures", nargs="*", default=None,
                        help="Specific figures to generate (1-6)")
    args = parser.parse_args()

    if not HAS_MPL:
        print("ERROR: matplotlib not available. Install: pip install matplotlib seaborn")
        sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    bhi_data = load_bhi(args.bhi_csv)
    print(f"Loaded {len(bhi_data)} BHI records")

    # Add site info
    for row in bhi_data:
        if not row.get("site"):
            row["site"] = infer_site(row.get("camera", ""))

    figures = args.figures or ["1", "2", "3", "4", "5", "6"]

    for fig_num in figures:
        print(f"\nGenerating Figure {fig_num}...")
        if fig_num == "1":
            fig1_study_framework(args.output_dir)
        elif fig_num == "2":
            fig2_breaking_phase_space(bhi_data, args.output_dir)
        elif fig_num == "3":
            fig3_bhi_extraction(args.output_dir)
        elif fig_num == "4":
            fig4_ripvis_spatial(args.output_dir)
        elif fig_num == "5":
            print("  Figure 5 requires XBeach simulation data (run sweeps first)")
        elif fig_num == "6":
            fig6_risk_screening(bhi_data, args.output_dir)

    print(f"\nFigures saved to {args.output_dir}")


if __name__ == "__main__":
    main()
