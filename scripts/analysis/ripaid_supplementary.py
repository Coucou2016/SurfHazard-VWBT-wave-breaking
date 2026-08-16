"""RipAID supplementary: image-level foam-gap / BHI-like score vs bbox presence.

Not a main result. Does not overwrite locked_results_v1.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "features"))
from project_paths import repo_root  # noqa: E402
from bhi import (  # noqa: E402
    alongshore_foam_entropy,
    cv_along_profile,
    gap_metric,
    offshore_contrast,
)
from foam_segmentation import breaking_probability_map, segment_foam_bgr  # noqa: E402

LAMBDA_GAP = 0.3
LAMBDA_OFFSHORE = 0.25
LAMBDA_DTYPE = 0.2
MAX_WIDTH = 640
RNG = np.random.default_rng(7)


def spatial_score(img_bgr: np.ndarray) -> dict:
    mask = segment_foam_bgr(img_bgr)
    p_bar, _ = breaking_probability_map(mask, n_bins=20)
    cv_y = cv_along_profile(p_bar)
    g_gap = gap_metric(mask)
    o_off = offshore_contrast(p_bar)
    d_type = alongshore_foam_entropy(mask)
    bhi = cv_y + LAMBDA_GAP * g_gap + LAMBDA_OFFSHORE * o_off + LAMBDA_DTYPE * d_type
    return {
        "cv_y": round(float(cv_y), 6),
        "g_gap": round(float(g_gap), 6),
        "o_offshore": round(float(o_off), 6),
        "d_type": round(float(d_type), 6),
        "bhi": round(float(bhi), 6),
        "foam_frac": round(float(np.mean(mask > 0)), 6),
    }


def auroc_safe(y, s):
    yt = np.asarray(y, dtype=int)
    ys = np.asarray(s, dtype=float)
    m = np.isfinite(ys)
    yt, ys = yt[m], ys[m]
    if yt.size < 4 or len(set(yt.tolist())) < 2:
        return None
    try:
        from sklearn.metrics import roc_auc_score, average_precision_score
        return float(roc_auc_score(yt, ys)), float(average_precision_score(yt, ys))
    except Exception:
        return None, None


def resize_max_w(img: np.ndarray, max_w: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= max_w:
        return img
    nh = max(1, int(round(h * max_w / w)))
    return cv2.resize(img, (max_w, nh), interpolation=cv2.INTER_AREA)


def load_coco_labels(coco_path: Path) -> dict[str, dict]:
    """Map file_name -> {has_rip, n_rip, n_doubt, w, h}."""
    data = json.loads(coco_path.read_text(encoding="utf-8"))
    cats = {c["id"]: c.get("name", "") for c in data.get("categories") or []}
    by_id = {im["id"]: im for im in data.get("images") or []}
    counts = defaultdict(lambda: {"rip": 0, "doubt": 0})
    for ann in data.get("annotations") or []:
        name = cats.get(ann.get("category_id"), "")
        iid = ann.get("image_id")
        if name == "rip_current":
            counts[iid]["rip"] += 1
        elif name == "doubt":
            counts[iid]["doubt"] += 1
    out = {}
    for iid, im in by_id.items():
        fn = im["file_name"]
        c = counts.get(iid, {"rip": 0, "doubt": 0})
        out[fn] = {
            "has_rip": int(c["rip"] > 0),
            "n_rip": int(c["rip"]),
            "n_doubt": int(c["doubt"]),
            "width": int(im.get("width") or 0),
            "height": int(im.get("height") or 0),
            "label_source": "coco",
        }
    return out


def yolo_has_box(label_path: Path) -> bool:
    if not label_path.exists():
        return False
    txt = label_path.read_text(encoding="utf-8", errors="replace").strip()
    return bool(txt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-images", type=int, default=400)
    parser.add_argument("--max-images", type=int, default=800, help="0 = all")
    parser.add_argument("--max-width", type=int, default=MAX_WIDTH)
    args = parser.parse_args()

    root = repo_root()
    base = root / "data" / "ripaid" / "extracted" / "RipAID_v1.0.0"
    img_dir = base / "images" / "default"
    coco_path = base / "RipAID_v1.0.0_coco" / "annotations" / "instances_default.json"
    yolo_dir = base / "RipAID_v1.0.0_yolo-obb" / "labels" / "train"
    out_dir = root / "outputs" / "validation" / "ripaid"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not img_dir.exists():
        (out_dir / "ripaid_supplementary.md").write_text(
            "# RipAID supplementary\n\nSkipped: images directory missing.\n", encoding="utf-8"
        )
        print("images missing")
        return

    coco = load_coco_labels(coco_path) if coco_path.exists() else {}
    files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    print(f"RipAID images: {len(files)}; coco labeled: {len(coco)}")

    catalog = []
    for p in files:
        rec = coco.get(p.name, None)
        if rec is None:
            # fall back to YOLO-OBB train labels if present
            yp = yolo_dir / (p.stem + ".txt")
            has = yolo_has_box(yp) if yp.exists() else None
            rec = {
                "has_rip": int(has) if has is not None else None,
                "n_rip": int(has) if has else 0,
                "n_doubt": 0,
                "width": 0,
                "height": 0,
                "label_source": "yolo" if has is not None else "unlabeled",
            }
        catalog.append((p, rec))

    labeled = [(p, r) for p, r in catalog if r.get("has_rip") is not None]
    pos = [(p, r) for p, r in labeled if r["has_rip"] == 1]
    neg = [(p, r) for p, r in labeled if r["has_rip"] == 0]
    print(f"labeled pos={len(pos)} neg={len(neg)}")

    # stratified sample
    n_target = len(labeled) if not args.max_images else min(args.max_images, len(labeled))
    n_target = max(min(args.min_images, len(labeled)), n_target)
    half = n_target // 2
    n_pos = min(len(pos), half)
    n_neg = min(len(neg), n_target - n_pos)
    if n_pos + n_neg < min(args.min_images, len(labeled)):
        n_pos = min(len(pos), max(n_pos, min(args.min_images, len(labeled)) - n_neg))
    sel_pos = [pos[i] for i in RNG.choice(len(pos), size=n_pos, replace=False)] if n_pos else []
    sel_neg = [neg[i] for i in RNG.choice(len(neg), size=n_neg, replace=False)] if n_neg else []
    selected = sel_pos + sel_neg
    RNG.shuffle(selected)
    print(f"sampled {len(selected)} (pos={n_pos}, neg={n_neg})")

    rows = []
    for i, (p, rec) in enumerate(selected, 1):
        img = cv2.imread(str(p))
        if img is None:
            continue
        img = resize_max_w(img, args.max_width)
        feat = spatial_score(img)
        rows.append({
            "file_name": p.name,
            "has_rip": rec["has_rip"],
            "n_rip": rec["n_rip"],
            "n_doubt": rec["n_doubt"],
            "label_source": rec["label_source"],
            **feat,
        })
        if i % 100 == 0 or i == len(selected):
            print(f"  {i}/{len(selected)}")

    csv_path = out_dir / "ripaid_supplementary.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    y = [int(r["has_rip"]) for r in rows]
    metrics = {}
    for key in ("bhi", "g_gap", "cv_y", "d_type", "foam_frac"):
        pair = auroc_safe(y, [float(r[key]) for r in rows])
        auroc, auprc = pair if pair[0] is not None else (None, None)
        metrics[key] = {"auroc": auroc, "auprc": auprc}

    summary = {
        "n_images_on_disk": len(files),
        "n_coco": len(coco),
        "n_labeled_pos": len(pos),
        "n_labeled_neg": len(neg),
        "n_sampled": len(rows),
        "n_sampled_pos": int(sum(y)),
        "n_sampled_neg": int(len(y) - sum(y)),
        "metrics": metrics,
        "note": "Supplementary only. Image-level foam/BHI vs COCO rip_current bbox presence.",
    }
    (out_dir / "ripaid_supplementary_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    bhi_auc = metrics["bhi"]["auroc"]
    gap_auc = metrics["g_gap"]["auroc"]
    lines = [
        "# RipAID supplementary (not a main result)",
        "",
        f"- Images on disk: **{len(files)}** (`images/default`)",
        f"- COCO `instances_default.json` images: {len(coco)} "
        f"(categories: rip_current, doubt)",
        f"- Labeled with rip_current bbox: pos={len(pos)}, neg={len(neg)}",
        f"- Sampled (stratified, seed=7): **n={len(rows)}** "
        f"(pos={int(sum(y))}, neg={int(len(y)-sum(y))})",
        "- Score: single-image spatial BHI (`D_type` = alongshore foam entropy).",
        "",
        "## AUROC vs bbox presence",
        "",
        f"- BHI: **{bhi_auc if bhi_auc is not None else 'N/A'}** "
        f"(AUPRC {metrics['bhi']['auprc']})",
        f"- G_gap: {gap_auc if gap_auc is not None else 'N/A'}",
        f"- CV_y: {metrics['cv_y']['auroc']}",
        f"- D_type: {metrics['d_type']['auroc']}",
        f"- foam_frac: {metrics['foam_frac']['auroc']}",
        "",
        "If AUROC is near 0.5, foam-gap on these stills does not rank rip bbox presence. "
        "RipAID remains supplementary; do not promote to a main paper number.",
        "",
        f"CSV: `{csv_path.relative_to(root).as_posix()}`",
        "",
    ]
    md = out_dir / "ripaid_supplementary.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {md}")
    print(json.dumps(summary, indent=2)[:1500])


if __name__ == "__main__":
    main()
