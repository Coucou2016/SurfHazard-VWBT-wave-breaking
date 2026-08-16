"""Comprehensive multi-site BHI analysis with cross-site statistics.

Analyzes BHI across all VWBT sites, breaking types, and environmental conditions.
Generates statistical summaries for paper figures.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_bhi_features(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def infer_site_from_camera(camera: str) -> str:
    """Map camera name to VWBT site A-F."""
    cmap = {
        "currituck": "A", "jennette": "A",
        "oakisland": "B",
        "horace": "C",
        "tmmc": "D",
        "huangcuo": "E",
        "xishawan": "F",
    }
    cl = camera.lower()
    for key, site in cmap.items():
        if key in cl:
            return site
    return "?"


# Site metadata from VWBT paper
SITE_META = {
    "A": {"name": "Outer Banks, NC (Currituck + Jennette)", "country": "US", "type": "Barred sandy"},
    "B": {"name": "Oak Island, NC", "country": "US", "type": "Barred sandy"},
    "C": {"name": "Horace Caldwell Pier, Port Aransas, TX", "country": "US", "type": "Barred sandy"},
    "D": {"name": "Point Reyes National Seashore, CA", "country": "US", "type": "Headland / pocket"},
    "E": {"name": "Huangcuo, Xiamen", "country": "CN", "type": "Low-tide terrace"},
    "F": {"name": "Xisha Bay, Quanzhou", "country": "CN", "type": "Headland-bay sandy"},
}


def compute_site_stats(bhi_data: list[dict]) -> dict:
    """Compute per-site BHI statistics."""
    by_site: dict[str, list[float]] = defaultdict(list)
    by_type: dict[str, list[float]] = defaultdict(list)
    by_site_type: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for row in bhi_data:
        site = row.get("site", "")
        if not site or site == "?":
            site = infer_site_from_camera(row.get("camera", ""))
        btype = row.get("breaking_type", "unknown")
        bhi = float(row.get("bhi", 0))

        by_site[site].append(bhi)
        by_type[btype].append(bhi)
        by_site_type[site][btype].append(bhi)

    stats = {"by_site": {}, "by_type": {}, "by_site_type": {}}

    for site, vals in sorted(by_site.items()):
        stats["by_site"][site] = {
            "n": len(vals), "mean": round(np.mean(vals), 4),
            "std": round(np.std(vals), 4), "median": round(np.median(vals), 4),
            "min": round(np.min(vals), 4), "max": round(np.max(vals), 4),
            "name": SITE_META.get(site, {}).get("name", ""),
            "country": SITE_META.get(site, {}).get("country", ""),
        }

    for btype, vals in sorted(by_type.items()):
        stats["by_type"][btype] = {
            "n": len(vals), "mean": round(np.mean(vals), 4),
            "std": round(np.std(vals), 4),
        }

    for site, types in sorted(by_site_type.items()):
        stats["by_site_type"][site] = {}
        for btype, vals in sorted(types.items()):
            stats["by_site_type"][site][btype] = {
                "n": len(vals), "mean": round(np.mean(vals), 4),
                "std": round(np.std(vals), 4),
            }

    return stats


def compute_environment_correlations(bhi_data: list[dict]) -> dict:
    """Compute BHI vs environmental factor correlations."""
    bhi_vals = []
    wh_vals, tp_vals = [], []
    vrcpi_vals = []

    for row in bhi_data:
        try:
            bhi_vals.append(float(row.get("bhi", 0)))
        except (ValueError, TypeError):
            bhi_vals.append(float("nan"))
        try:
            wh_vals.append(float(row.get("wave_height", 0)))
        except (ValueError, TypeError):
            wh_vals.append(float("nan"))
        try:
            tp_vals.append(float(row.get("wave_period", 0)))
        except (ValueError, TypeError):
            tp_vals.append(float("nan"))
        try:
            vrcpi_vals.append(float(row.get("vrcpi", 0)))
        except (ValueError, TypeError):
            vrcpi_vals.append(float("nan"))

    corr = {}
    try:
        from scipy.stats import spearmanr, pearsonr

        for name, y in [("wave_height", wh_vals), ("wave_period", tp_vals), ("vrcpi", vrcpi_vals)]:
            y = np.array(y)
            x = np.array(bhi_vals)
            mask = ~(np.isnan(x) | np.isnan(y))
            if mask.sum() > 5 and np.std(y[mask]) > 1e-8 and np.std(x[mask]) > 1e-8:
                sr, sp = spearmanr(x[mask], y[mask])
                pr, pp = pearsonr(x[mask], y[mask])
                corr[f"bhi_vs_{name}"] = {
                    "spearman_r": round(float(sr), 4), "spearman_p": round(float(sp), 4),
                    "pearson_r": round(float(pr), 4), "pearson_p": round(float(pp), 4),
                }
    except ImportError:
        corr["error"] = "scipy not available"

    return corr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bhi-csv", type=Path, default=Path("outputs/bhi/bhi_features.csv"))
    parser.add_argument("--set-a-csv", type=Path, default=Path("outputs/set_a_bhi/set_a_bhi_features.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/analysis"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    bhi_data = load_bhi_features(args.bhi_csv)
    set_a_data = load_bhi_features(args.set_a_csv)

    print(f"Set_B clips: {len(bhi_data)}")
    print(f"Set_A videos: {len(set_a_data)}")

    # Add site info to bhi_data
    for row in bhi_data:
        row["site"] = row.get("site", "") or infer_site_from_camera(row.get("camera", ""))

    # Compute statistics
    stats = compute_site_stats(bhi_data)
    correlations = compute_environment_correlations(bhi_data)

    # BHI threshold analysis for rip potential
    bhi_all = [float(r["bhi"]) for r in bhi_data if r.get("bhi")]
    if bhi_all:
        thresholds = {
            "p25": round(np.percentile(bhi_all, 25), 4),
            "p50": round(np.percentile(bhi_all, 50), 4),
            "p75": round(np.percentile(bhi_all, 75), 4),
            "p90": round(np.percentile(bhi_all, 90), 4),
            "p95": round(np.percentile(bhi_all, 95), 4),
        }
    else:
        thresholds = {}

    # Generate report
    report = [
        "# Multi-Site BHI Analysis",
        f"Generated: {__import__('datetime').datetime.now().isoformat()}",
        "",
        "## 1. Data Summary",
        f"- Set_B clips: {len(bhi_data)}",
        f"- Set_A videos: {len(set_a_data)}",
        f"- Total unique sites: {len(stats['by_site'])}",
        "",
        "## 2. BHI by Site",
        "",
        "| Site | Name | Country | N | Mean | Std | Median | Min | Max |",
        "|------|------|---------|---|------|-----|--------|-----|-----|",
    ]

    for site, s in sorted(stats["by_site"].items()):
        report.append(
            f"| {site} | {s['name']} | {s['country']} | {s['n']} | "
            f"{s['mean']} | {s['std']} | {s['median']} | {s['min']} | {s['max']} |"
        )
    report.append("")

    report.append("## 3. BHI by Breaking Type")
    report.append("| Type | N | Mean | Std |")
    report.append("|------|---|------|-----|")
    for btype, s in sorted(stats["by_type"].items()):
        report.append(f"| {btype} | {s['n']} | {s['mean']} | {s['std']} |")
    report.append("")

    report.append("## 4. BHI Thresholds for Rip Potential")
    for k, v in thresholds.items():
        report.append(f"- {k}: {v}")
    report.append("")

    report.append("## 5. Environmental Correlations")
    for name, c in correlations.items():
        if isinstance(c, dict):
            report.append(f"- {name}: Spearman r={c.get('spearman_r','N/A')}, Pearson r={c.get('pearson_r','N/A')}")
    report.append("")

    report.append("## 6. Cross-Site ANOVA Summary")
    site_means = {s: stats["by_site"][s]["mean"] for s in stats["by_site"]}
    site_stds = {s: stats["by_site"][s]["std"] for s in stats["by_site"]}
    report.append(f"- Max mean difference: {max(site_means.values()) - min(site_means.values()):.4f}")
    report.append(f"- Site with highest BHI: {max(site_means, key=site_means.get)} ({max(site_means.values()):.4f})")
    report.append(f"- Site with lowest BHI: {min(site_means, key=site_means.get)} ({min(site_means.values()):.4f})")
    report.append("")

    report_path = args.output_dir / "multi_site_bhi_analysis.md"
    report_path.write_text("\n".join(report), encoding="utf-8")

    # Save JSON data for plotting
    analysis_json = args.output_dir / "multi_site_bhi_data.json"
    analysis_json.write_text(json.dumps({
        "stats": stats,
        "correlations": correlations,
        "thresholds": thresholds,
        "n_total": len(bhi_data),
    }, indent=2), encoding="utf-8")

    print(f"Report: {report_path}")
    print(f"Data: {analysis_json}")


if __name__ == "__main__":
    main()
