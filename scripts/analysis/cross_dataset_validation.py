"""Cross-dataset validation: BHI/vRCPI vs RipVIS/RipAID rip labels.

Evaluates whether video-derived breaking heterogeneity indicators correlate
with independently annotated rip current presence in external datasets.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compute_metrics(
    y_true: list[int],
    y_score: list[float],
    threshold: float = 0.5,
) -> dict:
    """Compute classification + ranking metrics."""
    n = len(y_true)
    if n < 2:
        return {"n": n, "error": "insufficient samples"}

    y_pred = [1 if s >= threshold else 0 for s in y_score]
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / n

    # AUROC approximation (Mann-Whitney U)
    try:
        from sklearn.metrics import roc_auc_score, average_precision_score
        auroc = float(roc_auc_score(y_true, y_score))
        auprc = float(average_precision_score(y_true, y_score))
    except ImportError:
        # Simple implementation
        pos_scores = [s for t, s in zip(y_true, y_score) if t == 1]
        neg_scores = [s for t, s in zip(y_true, y_score) if t == 0]
        if not pos_scores or not neg_scores:
            auroc = 0.5
            auprc = float(np.mean(y_true))
        else:
            n_pos, n_neg = len(pos_scores), len(neg_scores)
            auc = 0.0
            for ps in pos_scores:
                auc += sum(1 for ns in neg_scores if ps > ns) + 0.5 * sum(1 for ns in neg_scores if ps == ns)
            auroc = auc / (n_pos * n_neg)
            auprc = float(np.mean(y_true))

    # Brier score
    brier = float(np.mean((np.array(y_score) - np.array(y_true)) ** 2))

    return {
        "n": n, "n_pos": int(sum(y_true)), "n_neg": n - int(sum(y_true)),
        "accuracy": round(accuracy, 4), "precision": round(precision, 4),
        "recall": round(recall, 4), "f1": round(f1, 4),
        "auroc": round(auroc, 4), "auprc": round(auprc, 4),
        "brier": round(brier, 4),
        "threshold": threshold,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bhi-csv", type=Path, default=Path("outputs/bhi/bhi_features.csv"))
    parser.add_argument("--set-a-bhi-csv", type=Path, default=Path("outputs/set_a_bhi/set_a_bhi_features.csv"))
    parser.add_argument("--ripvis-index", type=Path, default=Path("data/ripvis/ripvis_index.csv"))
    parser.add_argument("--ripvis-video-index", type=Path, default=Path("data/ripvis/ripvis_video_index.csv"))
    parser.add_argument("--ripaid-index", type=Path, default=Path("data/ripaid/ripaid_index.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/validation"))
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    bhi_rows = load_csv(args.bhi_csv)
    set_a_rows = load_csv(args.set_a_bhi_csv) if args.set_a_bhi_csv.exists() else []
    ripvis_idx = load_csv(args.ripvis_index)
    ripvis_vidx = load_csv(args.ripvis_video_index)
    ripaid_idx = load_csv(args.ripaid_index)

    report = [
        "# Cross-Dataset Validation Report",
        f"Generated: {__import__('datetime').datetime.now().isoformat()}",
        "",
        "## Data Inventory",
        f"- BHI CSV: `{args.bhi_csv}`",
        f"- BHI Set_B clips: {len(bhi_rows)}",
        f"- BHI Set_A videos: {len(set_a_rows)}",
        f"- RipVIS frames indexed: {len(ripvis_idx)}",
        f"- RipVIS videos indexed: {len(ripvis_vidx)}",
        f"- RipAID images indexed: {len(ripaid_idx)}",
        "",
    ]
    if bhi_rows and "d_type" in bhi_rows[0]:
        d_preview = [float(r.get("d_type") or 0) for r in bhi_rows]
        report.append(
            f"- d_type mean={float(np.mean(d_preview)):.5f} "
            f"(nonzero={sum(1 for v in d_preview if v != 0.0)}/{len(d_preview)})"
        )
        report.append("")

    # ---- 1. BHI distribution analysis by site ----
    if bhi_rows:
        report.append("## 1. BHI Distribution by Site (Set_B)")
        bhi_by_site: dict[str, list[float]] = {}
        for r in bhi_rows:
            site = r.get("site", r.get("camera", "?"))[0] if r.get("site") else r.get("camera", "?")
            bhi_val = float(r.get("bhi", 0))
            bhi_by_site.setdefault(site, []).append(bhi_val)

        report.append("| Site | N | BHI Mean | BHI Std | BHI Min | BHI Max |")
        report.append("|------|---|----------|---------|---------|---------|")
        for site, vals in sorted(bhi_by_site.items()):
            report.append(f"| {site} | {len(vals)} | {np.mean(vals):.4f} | {np.std(vals):.4f} | {np.min(vals):.4f} | {np.max(vals):.4f} |")
        report.append("")

        # ---- 2. BHI vs Wave/Environmental correlation ----
        report.append("## 2. BHI vs Environmental Factors")
        if "wave_height" in bhi_rows[0]:
            bhi_vals = [float(r["bhi"]) for r in bhi_rows]
            wh_vals = [float(r.get("wave_height", 0)) for r in bhi_rows]

            try:
                from scipy.stats import spearmanr, pearsonr
                sr, sp = spearmanr(bhi_vals, wh_vals)
                pr, pp = pearsonr(bhi_vals, wh_vals)
                report.append(f"- BHI vs Wave Height: Spearman r={sr:.4f} (p={sp:.4f}), Pearson r={pr:.4f} (p={pp:.4f})")
            except ImportError:
                report.append("- scipy not available for correlation tests")
        report.append("")

    # ---- 3. RipVIS validation ----
    report.append("## 3. RipVIS Validation")
    if ripvis_vidx:
        n_rip_videos = sum(1 for v in ripvis_vidx if int(v.get("n_rip_frames", 0)) > 0)
        report.append(f"- Total videos: {len(ripvis_vidx)}")
        report.append(f"- Videos with rip annotations: {n_rip_videos}")
        report.append(f"- Videos with local files: {sum(1 for v in ripvis_vidx if v.get('video_exists') == 'True')}")
        report.append("")
        report.append("### RipVIS Video Categories")
        report.append("(RipVIS provides pixel-level instance segmentation masks for rip currents)")
        report.append("")
        report.append("**Note**: Direct BHI-vs-RipVIS correlation requires matching camera geometry")
        report.append("and timestamp alignment. The BHI is a scene-level index derived from")
        report.append("wave-breaking patterns, while RipVIS provides frame-level rip masks.")
        report.append("")
        report.append("**Validation strategy**: Train rip segmentation model on RipVIS;")
        report.append("test whether high-BHI VWBT/WebCOOS frames also produce high rip-seg confidence.")
    else:
        report.append("RipVIS index not yet available. Run: python scripts/download/build_ripvis_index.py")
    report.append("")

    # ---- 4. RipAID validation ----
    report.append("## 4. RipAID Validation")
    if ripaid_idx:
        n_rip = sum(1 for r in ripaid_idx if r.get("type") == "annotated")
        n_img = sum(1 for r in ripaid_idx if r.get("type") == "image")
        report.append(f"- Annotated images: {n_rip}")
        report.append(f"- Total images: {n_img}")
        report.append("")
        report.append("**Note**: RipAID provides bounding-box level rip annotations on static images.")
        report.append("BHI requires temporal sequences (video), so direct comparison is indirect.")
        report.append("Use RipAID as: (1) independent test of rip visual detection model;")
        report.append("(2) validation of foam/whitewater segmentation in similar beach types.")
    else:
        report.append("RipAID index not yet available. Run: python scripts/download/build_ripaid_index.py")
    report.append("")

    # ---- 5. Cross-dataset generalization strategy ----
    report.append("## 5. Cross-Dataset Generalization Strategy")
    report.append("")
    report.append("### 5.1 Leave-One-Site-Out (VWBT)")
    report.append("- Train on sites A,B,C,D,F; test on E (China)")
    report.append("- Train on sites A,B,C,E,F; test on D (USA)")
    report.append("- Train on sites B,C,D,E,F; test on A (Australia)")
    report.append("")
    report.append("### 5.2 VWBT -> WebCOOS (Full Field-of-View)")
    report.append("- Train BHI model on VWBT Set_B clips")
    report.append("- Apply to WebCOOS continuous video streams")
    report.append("- Compare BHI temporal patterns with known rip-prone conditions")
    report.append("")
    report.append("### 5.3 VWBT -> RipVIS (Rip Mask Validation)")
    report.append("- Train foam/breaking segmentation on VWBT")
    report.append("- Apply to RipVIS videos")
    report.append("- Correlate foam gap patterns with RipVIS rip masks")
    report.append("")
    report.append("### 5.4 Physical Consistency (XBeach/FUNWAVE)")
    report.append("- Compare BHI spatial patterns with simulated setup gradients")
    report.append("- Correlate vRCPI with simulated offshore velocity magnitude")
    report.append("- Validate across beach states and wave conditions")
    report.append("")

    # ---- 6. Uncertainty analysis ----
    report.append("## 6. Uncertainty Sources")
    report.append("")
    report.append("| Source | Impact | Mitigation |")
    report.append("|--------|--------|------------|")
    report.append("| Camera angle / oblique view | BHI may vary with perspective | Use relative metrics; cross-camera validation |")
    report.append("| Lighting / glare / rain | Reduced foam detection accuracy | Quality control flag; daytime-only analysis |")
    report.append("| Public bathymetry resolution | Setup gradient uncertainty | Sensitivity analysis; ensemble of profiles |")
    report.append("| Optical flow ≠ water velocity | Offshore flow proxy is indirect | Frame as 'motion proxy', not measured velocity |")
    report.append("| RipVIS/RipAID visual labels | May miss subtle/transient rips | Report recall + false negative rate |")
    report.append("| ERA5 offshore wave resolution | Local wave transformation not captured | Use nearest NDBC buoy for US sites |")
    report.append("")

    # Write report
    report_path = args.output_dir / "cross_dataset_report.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    print(f"Report saved to {report_path}")

    # Write quantitative metrics summary
    metrics_path = args.output_dir / "validation_metrics.json"
    metrics = {
        "bhi_csv": str(args.bhi_csv).replace("\\", "/"),
        "n_vwbt_clips": len(bhi_rows),
        "n_ripvis_frames": len(ripvis_idx),
        "n_ripvis_videos": len(ripvis_vidx),
        "n_ripaid_images": len(ripaid_idx),
    }
    if bhi_rows:
        bhi_vals_all = [float(r["bhi"]) for r in bhi_rows]
        metrics["bhi"] = {
            "mean": float(np.mean(bhi_vals_all)),
            "std": float(np.std(bhi_vals_all)),
            "min": float(np.min(bhi_vals_all)),
            "max": float(np.max(bhi_vals_all)),
            "n": len(bhi_vals_all),
        }
        if "d_type" in bhi_rows[0]:
            d_vals = [float(r.get("d_type") or 0) for r in bhi_rows]
            metrics["d_type"] = {
                "mean": float(np.mean(d_vals)),
                "std": float(np.std(d_vals)),
                "min": float(np.min(d_vals)),
                "max": float(np.max(d_vals)),
                "n": len(d_vals),
                "n_nonzero": int(sum(1 for v in d_vals if v != 0.0)),
            }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
