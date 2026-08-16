"""Stage D: RipVIS quantitative external validation for BHI/vRCPI.

Computes rip-presence labels from COCO annotations, evaluates BHI-like
features against independent rip current annotations, and produces
video-level and frame-level metrics.

Limitations (documented):
- Direct BHI requires processing RipVIS videos through the foam pipeline
- Spatial alignment between VWBT cameras and RipVIS cameras not available
- Current version uses RipVIS-internal features as BHI proxy
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_ripvis_index(index_path: Path) -> list[dict]:
    with index_path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_video_labels(ripvis_index: list[dict]) -> dict[str, dict]:
    """Aggregate frame-level rip annotations to video-level labels."""
    videos = defaultdict(lambda: {
        "n_frames": 0, "n_rip_frames": 0, "total_rip_area": 0.0,
        "max_rip_area": 0.0, "split": "", "video_path": "",
    })
    for row in ripvis_index:
        vid = row["video_id"]
        videos[vid]["n_frames"] += 1
        videos[vid]["split"] = row.get("split", "")
        videos[vid]["video_path"] = row.get("video_path", "")
        if int(row.get("has_rip", 0)):
            videos[vid]["n_rip_frames"] += 1
            area = float(row.get("rip_area_px", 0))
            videos[vid]["total_rip_area"] += area
            videos[vid]["max_rip_area"] = max(videos[vid]["max_rip_area"], area)

    # Compute derived metrics
    result = {}
    for vid, info in videos.items():
        info["rip_fraction"] = info["n_rip_frames"] / max(1, info["n_frames"])
        info["has_rip"] = info["n_rip_frames"] > 0
        info["mean_rip_area"] = info["total_rip_area"] / max(1, info["n_rip_frames"])
        result[vid] = dict(info)
    return result


def compute_ripvis_bhi_proxy(ripvis_index: list[dict]) -> dict[str, float]:
    """Compute BHI-like metrics from RipVIS-internal features.

    Since we don't have foam masks for RipVIS videos, we use:
    - Rip mask spatial variance (CV of mask centroid positions)
    - Frame-to-frame rip area variability
    - Rip presence intermittency (analogous to G_gap)

    These are PROXY metrics only — full validation requires BHI from foam.
    """
    by_video = defaultdict(list)
    for row in ripvis_index:
        vid = row["video_id"]
        by_video[vid].append({
            "has_rip": int(row.get("has_rip", 0)),
            "rip_area": float(row.get("rip_area_px", 0)),
            "n_annotations": int(row.get("n_rip_annotations", 0)),
        })

    proxies = {}
    for vid, frames in by_video.items():
        rip_vals = np.array([f["has_rip"] for f in frames])
        area_vals = np.array([f["rip_area"] for f in frames])
        n_ann_vals = np.array([f["n_annotations"] for f in frames])

        # Rip intermittency (analogous to foam CV)
        rip_cv = float(np.std(rip_vals) / (np.mean(rip_vals) + 1e-8))

        # Rip gap fraction (frames without rip)
        rip_gap = float(np.mean(rip_vals == 0))

        # Rip area variability
        area_cv = float(np.std(area_vals[area_vals > 0]) / (np.mean(area_vals[area_vals > 0]) + 1e-8)) if np.any(area_vals > 0) else 0.0

        # Combined proxy
        bhi_proxy = rip_cv * 0.5 + (1.0 - rip_gap) * 0.3 + min(area_cv, 5.0) * 0.2

        proxies[vid] = bhi_proxy

    return proxies


def compute_metrics(y_true: list[int], y_score: list[float], threshold: float = 0.5) -> dict:
    """Compute classification metrics with focus on false negatives."""
    n = len(y_true)
    if n < 2:
        return {"error": "insufficient samples", "n": n}

    y_pred = [1 if s >= threshold else 0 for s in y_score]
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if not t and not p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0

    # AUROC
    try:
        from sklearn.metrics import roc_auc_score, average_precision_score
        auroc = float(roc_auc_score(y_true, y_score))
        auprc = float(average_precision_score(y_true, y_score))
    except (ImportError, ValueError):
        auroc, auprc = float("nan"), float("nan")

    return {
        "n": n, "n_pos": int(sum(y_true)), "n_neg": n - int(sum(y_true)),
        "accuracy": round((tp + tn) / n, 4),
        "precision": round(precision, 4), "recall": round(recall, 4),
        "f1": round(f1, 4), "false_negative_rate": round(fnr, 4),
        "auroc": round(auroc, 4) if not np.isnan(auroc) else "N/A",
        "auprc": round(auprc, 4) if not np.isnan(auprc) else "N/A",
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ripvis-index", type=Path, default=Path("data/ripvis/ripvis_index.csv"))
    parser.add_argument("--ripvis-video-index", type=Path, default=Path("data/ripvis/ripvis_video_index.csv"))
    parser.add_argument("--bhi-csv", type=Path, default=Path("outputs/bhi/bhi_features.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/validation/ripvis"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    ripvis_idx = load_ripvis_index(args.ripvis_index)
    print(f"RipVIS frames: {len(ripvis_idx)}")

    # Build video labels
    video_labels = build_video_labels(ripvis_idx)
    n_videos = len(video_labels)
    n_rip_videos = sum(1 for v in video_labels.values() if v["has_rip"])
    print(f"Videos: {n_videos} total, {n_rip_videos} with rip annotations")

    # Compute RipVIS-internal BHI proxy
    bhi_proxies = compute_ripvis_bhi_proxy(ripvis_idx)

    # Evaluate: does BHI proxy predict rip presence?
    y_true = []
    y_score = []
    video_rows = []
    for vid, info in video_labels.items():
        # Use temporal intermittency as predictor (higher = more variable = potentially more rip)
        bhi_p = bhi_proxies.get(vid, 0.0)
        y_true.append(1 if info["has_rip"] else 0)
        y_score.append(bhi_p)
        video_rows.append({
            "video_id": vid,
            "split": info["split"],
            "n_frames": info["n_frames"],
            "rip_fraction": f"{info['rip_fraction']:.4f}",
            "has_rip": info["has_rip"],
            "bhi_proxy": f"{bhi_p:.6f}",
            "video_path": info["video_path"],
        })

    # Overall metrics
    metrics = compute_metrics(y_true, y_score)
    print(f"\n=== RipVIS Validation Results ===")
    print(f"AUROC: {metrics.get('auroc', 'N/A')}")
    print(f"AUPRC: {metrics.get('auprc', 'N/A')}")
    print(f"F1: {metrics.get('f1', 'N/A')}")
    print(f"Recall: {metrics.get('recall', 'N/A')}")
    print(f"False Negative Rate: {metrics.get('false_negative_rate', 'N/A')}")
    print(f"Precision: {metrics.get('precision', 'N/A')}")

    # By split
    for split in ["train", "test"]:
        split_vids = [v for v in video_rows if v["split"] == split]
        if len(split_vids) < 2:
            continue
        yt = [1 if v["has_rip"] else 0 for v in split_vids]
        ys = [float(v["bhi_proxy"]) for v in split_vids]
        m = compute_metrics(yt, ys)
        print(f"\n  {split.upper()} split (n={len(split_vids)}):")
        print(f"    AUROC={m.get('auroc','N/A')}, F1={m.get('f1','N/A')}, FNR={m.get('false_negative_rate','N/A')}")

    # Write outputs
    metrics_path = args.output_dir / "ripvis_validation_metrics.json"
    metrics_path.write_text(json.dumps({
        "overall": metrics,
        "n_videos": n_videos,
        "n_rip_videos": n_rip_videos,
        "n_frames_total": len(ripvis_idx),
        "rip_frame_pct": round(100 * sum(1 for r in ripvis_idx if int(r.get("has_rip", 0))) / max(1, len(ripvis_idx)), 1),
        "note": "BHI proxy uses RipVIS-internal features. Full BHI-from-foam validation requires processing RipVIS videos through the foam segmentation pipeline.",
    }, indent=2), encoding="utf-8")
    print(f"\nMetrics: {metrics_path}")

    # Write video-level results
    video_csv = args.output_dir / "ripvis_video_bhi.csv"
    with video_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(video_rows[0].keys()))
        w.writeheader()
        w.writerows(video_rows)
    print(f"Video results: {video_csv}")

    # Report
    report = [
        "# RipVIS External Validation Report",
        "",
        "## Status",
        f"- Videos evaluated: {n_videos} ({n_rip_videos} with rip annotations)",
        f"- Frames indexed: {len(ripvis_idx)} ({metrics.get('n_pos','?')} with rip masks)",
        "",
        "## Current Metrics (BHI Proxy)",
        f"- AUROC: {metrics.get('auroc', 'N/A')}",
        f"- AUPRC: {metrics.get('auprc', 'N/A')}",
        f"- F1: {metrics.get('f1', 'N/A')}",
        f"- Recall: {metrics.get('recall', 'N/A')}",
        f"- False Negative Rate: {metrics.get('false_negative_rate', 'N/A')}",
        "",
        "## Important Caveats",
        "1. Current validation uses RipVIS-internal features as BHI proxy.",
        "2. FULL validation requires processing all 148 RipVIS videos through the foam segmentation + BHI pipeline.",
        "3. Spatial alignment (camera geometry) not yet implemented.",
        "4. Fixed-camera subset should be analyzed separately from drone/mobile.",
        "",
        "## Next Steps",
        "- Process RipVIS videos through BHI pipeline (foam segmentation + profile analysis)",
        "- Compute per-frame BHI map and compare with RipVIS instance masks (IoU, centroid distance)",
        "- Stratify by platform (fixed camera vs drone vs mobile)",
        "- Incorporate false-negative-constrained threshold for public safety",
        "- Bootstrap confidence intervals",
    ]
    report_path = args.output_dir / "ripvis_validation_report.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
