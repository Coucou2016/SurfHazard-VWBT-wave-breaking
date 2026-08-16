"""Fig 4: RipVIS spatial consistency of foam-gap maps vs instance masks.

Platform / source labels come only from RipVISv1.8.4_dataset_info.pdf
(Source column) plus the paper's documented mapping:
  Unibuc = author drone/phone recordings (Dumitriu et al., CVPR 2025 §3.2).
Internet and de Silva et al. videos are marked unknown (no per-video
fixed-camera flag exists in public metadata). NR videos are not in the
PDF table and are unknown.

Does not overwrite outputs/locked_results_v1/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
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
GAP_COL_THRESH = 0.15
RIP_COL_THRESH = 0.02
MAX_WIDTH = 640
N_FRAMES = 6
MOTION_PROXY_PCTL = 33.0  # bottom tertile of mean absdiff = low-motion proxy
RNG = np.random.default_rng(42)


def parse_res_token(s: str) -> int | None:
    s = s.strip().replace(" ", "")
    if not s:
        return None
    if "." in s:
        a, b = s.split(".", 1)
        if a.isdigit() and b.isdigit() and len(b) == 3:
            return int(a) * 1000 + int(b)
        try:
            return int(float(s))
        except ValueError:
            return None
    if s.isdigit():
        return int(s)
    return None


def parse_dataset_info_pdf(pdf_path: Path) -> dict[str, dict]:
    """Parse Source + resolution from the official RipVIS dataset_info PDF."""
    out: dict[str, dict] = {}
    if not pdf_path.exists():
        return out
    try:
        from pypdf import PdfReader
    except ImportError:
        print("pypdf missing; cannot parse dataset_info.pdf")
        return out
    text = "\n".join((p.extract_text() or "") for p in PdfReader(str(pdf_path)).pages)
    parts = re.split(r"(RipVIS-(?:NR-)?\d{3})", text)
    i = 1
    while i < len(parts) - 1:
        vid = parts[i]
        body = parts[i + 1]
        src = "unknown"
        if re.search(r"de Silva", body):
            src = "de_silva"
        elif re.search(r"Unibuc", body):
            src = "unibuc"
        elif re.search(r"Internet", body) or re.search(r"\bIn\s*$", body.strip()):
            src = "internet"
        width = height = None
        m = re.search(r"(\d[\d.]*)\s*[xX]\s*(\d[\d.]*)", body)
        if m:
            width = parse_res_token(m.group(1))
            height = parse_res_token(m.group(2))
        orientation = "unknown"
        if width and height:
            orientation = "portrait" if height > width else "landscape"
        out[vid] = {
            "source": src,
            "width_pdf": width,
            "height_pdf": height,
            "orientation": orientation,
        }
        i += 2
    return out


def platform_from_source(source: str) -> str:
    """Do not invent fixed-camera. Paper: Unibuc = drones and phones."""
    if source == "unibuc":
        return "drone_or_phone"
    return "unknown"


def parse_frame_name(file_name: str) -> tuple[str, int] | None:
    stem = Path(file_name).stem
    if "_" not in stem:
        return None
    vid, idx = stem.rsplit("_", 1)
    if not idx.isdigit():
        return None
    return vid, int(idx)


def load_coco(path: Path) -> dict[str, list[dict]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    by_image: dict[int, list] = defaultdict(list)
    for ann in data.get("annotations") or []:
        by_image[int(ann["image_id"])].append(ann)
    by_video: dict[str, list[dict]] = defaultdict(list)
    for im in data.get("images") or []:
        parsed = parse_frame_name(im["file_name"])
        if not parsed:
            continue
        vid, fidx = parsed
        by_video[vid].append({
            "image_id": im["id"],
            "file_name": im["file_name"],
            "width": int(im["width"]),
            "height": int(im["height"]),
            "frame_idx": fidx,
            "anns": by_image.get(int(im["id"]), []),
        })
    for vid in by_video:
        by_video[vid].sort(key=lambda r: r["frame_idx"])
    return dict(by_video)


def rasterize_rips(h: int, w: int, anns: list[dict]) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    for ann in anns:
        segs = ann.get("segmentation") or []
        drawn = False
        if isinstance(segs, list):
            for poly in segs:
                if not isinstance(poly, list) or len(poly) < 6:
                    continue
                pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
                cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
                drawn = True
        if not drawn:
            bbox = ann.get("bbox") or []
            if len(bbox) == 4:
                x, y, bw, bh = [float(v) for v in bbox]
                cv2.rectangle(
                    mask,
                    (int(round(x)), int(round(y))),
                    (int(round(x + bw)), int(round(y + bh))),
                    255,
                    -1,
                )
    return mask


def resize_pair(frame: np.ndarray, rip: np.ndarray | None, max_w: int) -> tuple[np.ndarray, np.ndarray | None]:
    h, w = frame.shape[:2]
    if w <= max_w:
        return frame, rip
    scale = max_w / float(w)
    nw, nh = max_w, max(1, int(round(h * scale)))
    frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    if rip is not None:
        rip = cv2.resize(rip, (nw, nh), interpolation=cv2.INTER_NEAREST)
    return frame, rip


def spatial_bhi(frame_bgr: np.ndarray) -> dict:
    mask = segment_foam_bgr(frame_bgr)
    p_bar, _ = breaking_probability_map(mask, n_bins=20)
    cv_y = cv_along_profile(p_bar)
    g_gap = gap_metric(mask, threshold=GAP_COL_THRESH)
    o_off = offshore_contrast(p_bar)
    d_type = alongshore_foam_entropy(mask)  # single-frame: spatial entropy only
    bhi = cv_y + LAMBDA_GAP * g_gap + LAMBDA_OFFSHORE * o_off + LAMBDA_DTYPE * d_type
    col_foam = np.mean(mask > 0, axis=0)
    return {
        "cv_y": float(cv_y),
        "g_gap": float(g_gap),
        "o_offshore": float(o_off),
        "d_type": float(d_type),
        "bhi": float(bhi),
        "foam_frac": float(np.mean(mask > 0)),
        "foam_mask": mask,
        "col_foam": col_foam,
    }


def column_overlap(col_foam: np.ndarray, col_rip: np.ndarray) -> dict:
    gap = col_foam < GAP_COL_THRESH
    ripc = col_rip > RIP_COL_THRESH
    n_gap = int(gap.sum())
    n_rip = int(ripc.sum())
    inter = int(np.logical_and(gap, ripc).sum())
    union = int(np.logical_or(gap, ripc).sum())
    prec = inter / n_gap if n_gap else float("nan")
    rec = inter / n_rip if n_rip else float("nan")
    iou = inter / union if union else float("nan")
    # higher (1-foam) should coincide with rip occupancy
    if col_foam.size > 4 and float(np.std(col_foam)) > 1e-8 and float(np.std(col_rip)) > 1e-8:
        corr = float(np.corrcoef(1.0 - col_foam, col_rip)[0, 1])
    else:
        corr = float("nan")
    return {
        "n_gap_cols": n_gap,
        "n_rip_cols": n_rip,
        "precision_at_gap": prec,
        "recall_at_gap": rec,
        "iou_cols": iou,
        "corr_gap_rip": corr,
        "n_cols": int(col_foam.size),
    }


def auroc_safe(y: list[int], s: list[float]) -> float | None:
    yt = np.asarray(y, dtype=int)
    ys = np.asarray(s, dtype=float)
    m = np.isfinite(ys)
    yt, ys = yt[m], ys[m]
    if yt.size < 4 or len(set(yt.tolist())) < 2:
        return None
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(yt, ys))
    except Exception:
        return None


def auprc_safe(y: list[int], s: list[float]) -> float | None:
    yt = np.asarray(y, dtype=int)
    ys = np.asarray(s, dtype=float)
    m = np.isfinite(ys)
    yt, ys = yt[m], ys[m]
    if yt.size < 4 or len(set(yt.tolist())) < 2:
        return None
    try:
        from sklearn.metrics import average_precision_score
        return float(average_precision_score(yt, ys))
    except Exception:
        return None


def read_frame(cap: cv2.VideoCapture, idx: int) -> np.ndarray | None:
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n <= 0:
        return None
    idx = max(0, min(idx, n - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if ok and frame is not None:
        return frame
    return None


def subsample(items: list, k: int) -> list:
    if len(items) <= k:
        return list(items)
    idxs = np.linspace(0, len(items) - 1, k, dtype=int)
    return [items[i] for i in idxs]


def nanmean(vals: list[float]) -> float:
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if a.size else float("nan")


def metrics_block(rows: list[dict], score_key: str) -> dict:
    y = [int(r["has_rip"]) for r in rows]
    s = [float(r[score_key]) for r in rows]
    return {
        "n": len(rows),
        "n_pos": int(sum(y)),
        "n_neg": int(len(y) - sum(y)),
        "auroc": auroc_safe(y, s),
        "auprc": auprc_safe(y, s),
        "score": score_key,
    }


def plot_fig4(
    fig_path: Path,
    example: dict | None,
    video_rows: list[dict],
    summary: dict,
    source_counts: dict,
    platform_counts: dict,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig = plt.figure(figsize=(13.5, 10.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.32, wspace=0.32)

    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    ax5 = fig.add_subplot(gs[1, 2])

    if example and example.get("frame") is not None:
        vis = example["frame"].copy()
        if vis.ndim == 3:
            vis = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        ax0.imshow(vis)
        foam = example.get("foam_mask")
        rip = example.get("rip_mask")
        if foam is not None:
            overlay = np.zeros((*foam.shape, 4), dtype=float)
            overlay[foam > 0] = (0.2, 0.6, 1.0, 0.35)
            ax0.imshow(overlay)
        if rip is not None and np.any(rip > 0):
            cnts, _ = cv2.findContours(rip, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                c = c.reshape(-1, 2)
                if len(c) >= 3:
                    ax0.plot(c[:, 0], c[:, 1], color="crimson", lw=1.2)
        ax0.set_title(f"(a) {example.get('video_id','')}\nfoam (blue) + rip contour", fontsize=9)
    else:
        ax0.text(0.5, 0.5, "No example frame", ha="center", va="center")
        ax0.set_title("(a) Example overlay", fontsize=9)
    ax0.set_xticks([])
    ax0.set_yticks([])

    if example and example.get("col_foam") is not None:
        cf = example["col_foam"]
        cr = example.get("col_rip")
        x = np.linspace(0, 1, len(cf))
        ax1.fill_between(x, 0, cf, color="#42a5f5", alpha=0.45, label="foam col-frac")
        ax1.axhline(GAP_COL_THRESH, color="gray", ls="--", lw=0.8, label="gap thresh")
        if cr is not None:
            ax1.plot(x, cr, color="crimson", lw=1.4, label="rip col-frac")
        ax1.set_xlabel("Alongshore (normalized)")
        ax1.set_ylabel("Column fraction")
        ax1.set_title("(b) Alongshore foam vs rip", fontsize=9)
        ax1.legend(fontsize=7)
        ax1.set_ylim(0, 1)
    else:
        ax1.set_title("(b) Alongshore profiles", fontsize=9)

    labeled = [r for r in video_rows if r.get("labeled")]
    if labeled:
        from sklearn.metrics import roc_curve
        for key, label, color in [
            ("bhi", "BHI (all labeled)", "#1565c0"),
            ("g_gap", "G_gap (all labeled)", "#ef6c00"),
        ]:
            y = [int(r["has_rip"]) for r in labeled]
            s = [float(r[key]) for r in labeled]
            if len(set(y)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y, s)
            auc = auroc_safe(y, s)
            ax2.plot(fpr, tpr, color=color, lw=2, label=f"{label} {auc:.2f}" if auc is not None else label)
        lowm = [r for r in labeled if r.get("low_motion_proxy")]
        if len(lowm) >= 8 and len(set(int(r["has_rip"]) for r in lowm)) == 2:
            y = [int(r["has_rip"]) for r in lowm]
            s = [float(r["bhi"]) for r in lowm]
            fpr, tpr, _ = roc_curve(y, s)
            auc = auroc_safe(y, s)
            ax2.plot(fpr, tpr, color="#2e7d32", lw=2, ls="--",
                     label=f"BHI low-motion proxy {auc:.2f}" if auc is not None else "low-motion")
        ax2.plot([0, 1], [0, 1], "k--", alpha=0.3, lw=1)
        ax2.set_xlabel("FPR")
        ax2.set_ylabel("TPR")
        ax2.set_title("(c) Video-level AUROC (train/val only)", fontsize=9)
        ax2.legend(fontsize=6.5, loc="lower right")
    else:
        ax2.set_title("(c) ROC", fontsize=9)

    ious = [float(r["iou_cols_mean"]) for r in labeled if r.get("has_rip") and np.isfinite(r.get("iou_cols_mean", math.nan))]
    precs = [float(r["precision_at_gap_mean"]) for r in labeled if r.get("has_rip") and np.isfinite(r.get("precision_at_gap_mean", math.nan))]
    if ious:
        ax3.hist(ious, bins=12, color="#7e57c2", alpha=0.85, edgecolor="white")
        ax3.axvline(np.median(ious), color="black", ls="--",
                    label=f"median IoU={np.median(ious):.3f}")
        ax3.set_xlabel("Column IoU (gap ∩ rip)")
        ax3.set_ylabel("Videos (has_rip)")
        ax3.set_title("(d) Spatial overlap, rip videos", fontsize=9)
        ax3.legend(fontsize=7)
    else:
        ax3.set_title("(d) Spatial overlap", fontsize=9)

    # source counts
    keys = list(source_counts.keys())
    vals = [source_counts[k] for k in keys]
    colors = {"unibuc": "#6a1b9a", "internet": "#0277bd", "de_silva": "#2e7d32", "unknown": "#9e9e9e"}
    ax4.bar(range(len(keys)), vals, color=[colors.get(k, "gray") for k in keys])
    ax4.set_xticks(range(len(keys)))
    ax4.set_xticklabels(keys, fontsize=8, rotation=20)
    ax4.set_ylabel("n videos (local)")
    ax4.set_title("(e) Official PDF Source (not invented)", fontsize=9)
    for i, v in enumerate(vals):
        ax4.text(i, v + 0.5, str(v), ha="center", fontsize=8)

    # honest platform + proxy
    plat_keys = list(platform_counts.keys())
    plat_vals = [platform_counts[k] for k in plat_keys]
    ax5.bar(range(len(plat_keys)), plat_vals, color="#546e7a")
    ax5.set_xticks(range(len(plat_keys)))
    ax5.set_xticklabels(plat_keys, fontsize=8, rotation=20)
    ax5.set_ylabel("n videos")
    n_low = summary.get("n_low_motion_proxy", 0)
    ax5.set_title(f"(f) Platform from metadata\nlow-motion proxy n={n_low} (not official)", fontsize=9)
    for i, v in enumerate(plat_vals):
        ax5.text(i, v + 0.5, str(v), ha="center", fontsize=8)

    locked = summary.get("locked_auroc_all_platform", 0.41)
    fig.suptitle(
        "Figure 4 | BHI / foam-gap vs RipVIS rip-channel masks\n"
        f"Supplementary spatial experiment (locked mixed-platform AUROC remains {locked:.2f})",
        fontweight="bold", fontsize=12,
    )
    fig.savefig(fig_path, dpi=160, bbox_inches="tight", facecolor="white")
    fig.savefig(fig_path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {fig_path}")


def write_report(path: Path, summary: dict, source_counts: dict, platform_counts: dict) -> None:
    lines = [
        "# RipVIS fixed-camera / spatial consistency report",
        "",
        "Supplementary Fig 4 experiment. **Does not overwrite** `outputs/locked_results_v1/` "
        f"(locked mixed-platform AUROC remains **{summary.get('locked_auroc_all_platform', 0.41):.2f}**).",
        "",
        "## Platform split (from metadata, not invented)",
        "",
        "Source: `RipVISv1.8.4_dataset_info.pdf` column **Source** "
        "(de Silva et al. / Unibuc / Internet). Paper §3.2: 76 author videos were "
        "recorded with **drones and phone cameras**; 87 Internet; 21 de Silva. "
        "The PDF table covers rip videos (RipVIS-001…150). NR videos are not listed → **unknown**.",
        "",
        "**There is no per-video fixed-camera flag.** Videos are not labeled webcam vs drone vs phone "
        "except via the Unibuc=drone_or_phone mapping from the paper. Internet and de Silva remain unknown.",
        "",
        "### Official Source counts (local videos)",
    ]
    for k, v in sorted(source_counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"- `{k}`: **{v}**")
    lines += ["", "### Platform (documented mapping only)"]
    for k, v in sorted(platform_counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"- `{k}`: **{v}**")
    lines += [
        "",
        f"- Official `fixed_camera`: **{platform_counts.get('fixed_camera', 0)}** "
        "(none in public metadata).",
        f"- Low-motion **proxy** (bottom tertile of frame-to-frame mean absdiff; not metadata): "
        f"**n={summary.get('n_low_motion_proxy', 0)}**. Used only as a camera-stability stratum.",
        "",
        "## Spatial experiment",
        "",
        f"- Videos processed: **{summary.get('n_processed')}** "
        f"(train/val with COCO; test has no masks and is excluded from AUROC).",
        f"- Frames / video (target): {summary.get('n_frames_target')}; working max width {summary.get('max_width')} px.",
        "- Single-frame `D_type` = alongshore foam entropy only (no temporal term).",
        "- Gap columns: foam column-fraction "
        f"< {GAP_COL_THRESH}; rip columns: mask column-fraction > {RIP_COL_THRESH}.",
        "- Overlap is alongshore (columns). Bird's-eye drone views violate this assumption.",
        "",
        "## Video-level AUROC (grouped by video, train/val labels only)",
        "",
        "Do **not** treat the unlabeled test split as negatives (that confound is in the locked 0.41 run).",
        "",
    ]
    for name, block in (summary.get("auroc") or {}).items():
        auroc = block.get("auroc")
        auprc = block.get("auprc")
        lines.append(
            f"- **{name}**: n={block.get('n')} (pos={block.get('n_pos')}, neg={block.get('n_neg')}), "
            f"AUROC={auroc if auroc is not None else 'N/A'}, "
            f"AUPRC={auprc if auprc is not None else 'N/A'} "
            f"[score={block.get('score')}]"
        )
    spat = summary.get("spatial_has_rip") or {}
    lines += [
        "",
        "## Spatial overlap (has_rip videos, mean across sampled frames)",
        "",
        f"- n videos: {spat.get('n')}",
        f"- column IoU mean/median: {spat.get('iou_mean')} / {spat.get('iou_median')}",
        f"- precision-at-gap mean/median: {spat.get('prec_mean')} / {spat.get('prec_median')}",
        f"- recall-at-gap mean/median: {spat.get('rec_mean')} / {spat.get('rec_median')}",
        f"- corr(1−foam, rip) mean: {spat.get('corr_mean')}",
        "",
        "## Interpretation",
        "",
        summary.get("interpretation", ""),
        "",
        "## Files",
        "",
        "- `outputs/validation/ripvis/ripvis_spatial_metrics.json`",
        "- `outputs/validation/ripvis/ripvis_spatial_video.csv`",
        "- `outputs/validation/ripvis/ripvis_platform_manifest.csv` (rewritten from PDF Source)",
        "- `outputs/figures/fig4_bhi_ripvis_spatial.png` (+ pdf)",
        "",
        "Locked mixed-platform AUROC **0.41** is unchanged.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-width", type=int, default=MAX_WIDTH)
    parser.add_argument("--n-frames", type=int, default=N_FRAMES)
    parser.add_argument("--max-videos", type=int, default=0, help="0 = all train/val")
    args = parser.parse_args()

    root = repo_root()
    ripvis = root / "data" / "ripvis"
    out_dir = root / "outputs" / "validation" / "ripvis"
    fig_dir = root / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    pdf_info = parse_dataset_info_pdf(ripvis / "RipVISv1.8.4_dataset_info.pdf")
    print(f"dataset_info.pdf videos parsed: {len(pdf_info)}")

    video_idx_path = ripvis / "ripvis_video_index.csv"
    videos = []
    with video_idx_path.open(encoding="utf-8") as f:
        videos = list(csv.DictReader(f))
    print(f"video index: {len(videos)}")

    coco: dict[str, list[dict]] = {}
    for rel in [
        ripvis / "train" / "coco_annotations" / "train.json",
        ripvis / "val" / "coco_annotations" / "val.json",
    ]:
        part = load_coco(rel)
        for k, v in part.items():
            coco.setdefault(k, []).extend(v)
        print(f"COCO {rel.name}: {len(part)} videos")

    platform_rows = []
    source_counts: Counter = Counter()
    platform_counts: Counter = Counter()
    for row in videos:
        vid = row["video_id"]
        info = pdf_info.get(vid, {})
        source = info.get("source", "unknown")
        platform = platform_from_source(source)
        orientation = info.get("orientation", "unknown")
        vpath = row.get("video_path") or ""
        vpath_p = root / vpath.replace("\\", "/") if vpath else None
        platform_rows.append({
            "video_id": vid,
            "split": row.get("split", ""),
            "n_frames": row.get("n_frames", ""),
            "n_rip_frames": row.get("n_rip_frames", ""),
            "has_rip_index": int(float(row.get("n_rip_frames") or 0)) > 0,
            "source": source,
            "platform_type": platform,
            "fixed_camera_flag": 0,
            "orientation": orientation,
            "width_pdf": info.get("width_pdf") or "",
            "height_pdf": info.get("height_pdf") or "",
            "video_path": vpath,
            "video_exists": bool(vpath_p and vpath_p.exists()),
        })
        source_counts[source] += 1
        platform_counts[platform] += 1

    man_path = out_dir / "ripvis_platform_manifest.csv"
    with man_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(platform_rows[0].keys()))
        w.writeheader()
        w.writerows(platform_rows)
    print(f"Wrote {man_path}")
    print("Source counts:", dict(source_counts))
    print("Platform counts:", dict(platform_counts))

    # Process train/val videos that have COCO entries
    candidates = []
    for prow in platform_rows:
        if prow["split"] not in ("train", "val"):
            continue
        if prow["video_id"] not in coco:
            continue
        if not prow["video_exists"]:
            continue
        candidates.append(prow)
    if args.max_videos and args.max_videos < len(candidates):
        idxs = RNG.choice(len(candidates), size=args.max_videos, replace=False)
        candidates = [candidates[int(i)] for i in idxs]
    print(f"Processing {len(candidates)} train/val videos")

    video_out = []
    example = None
    best_iou = -1.0
    motion_vals = []

    for i, prow in enumerate(candidates, 1):
        vid = prow["video_id"]
        vpath = root / str(prow["video_path"]).replace("\\", "/")
        frames_meta = subsample(coco[vid], args.n_frames)
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            print(f"  [{i}/{len(candidates)}] {vid}: cannot open")
            continue
        bhis, gaps, dtypes, ious, precs, recs, corrs = [], [], [], [], [], [], []
        gray_prev = None
        absdiffs = []
        n_ok = 0
        n_rip_frames = 0
        last_pack = None
        for meta in frames_meta:
            frame = read_frame(cap, int(meta["frame_idx"]))
            if frame is None:
                continue
            rip = rasterize_rips(int(meta["height"]), int(meta["width"]), meta["anns"])
            # rip mask is at COCO size; video frame may differ — resize rip to frame first
            if rip.shape[:2] != frame.shape[:2]:
                rip = cv2.resize(rip, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
            frame_s, rip_s = resize_pair(frame, rip, args.max_width)
            feat = spatial_bhi(frame_s)
            col_rip = np.mean(rip_s > 0, axis=0) if rip_s is not None else np.zeros_like(feat["col_foam"])
            ov = column_overlap(feat["col_foam"], col_rip)
            bhis.append(feat["bhi"])
            gaps.append(feat["g_gap"])
            dtypes.append(feat["d_type"])
            ious.append(ov["iou_cols"])
            precs.append(ov["precision_at_gap"])
            recs.append(ov["recall_at_gap"])
            corrs.append(ov["corr_gap_rip"])
            n_ok += 1
            if meta["anns"]:
                n_rip_frames += 1
            g = cv2.cvtColor(frame_s, cv2.COLOR_BGR2GRAY)
            if gray_prev is not None:
                absdiffs.append(float(np.mean(np.abs(g.astype(np.float32) - gray_prev.astype(np.float32)))))
            gray_prev = g
            last_pack = {
                "frame": frame_s,
                "foam_mask": feat["foam_mask"],
                "rip_mask": rip_s,
                "col_foam": feat["col_foam"],
                "col_rip": col_rip,
                "video_id": vid,
            }
        cap.release()
        if n_ok == 0:
            print(f"  [{i}/{len(candidates)}] {vid}: no frames")
            continue
        has_rip = n_rip_frames > 0 or bool(prow["has_rip_index"])
        motion = float(np.median(absdiffs)) if absdiffs else float("nan")
        motion_vals.append(motion)
        iou_m = nanmean(ious)
        row = {
            "video_id": vid,
            "split": prow["split"],
            "source": prow["source"],
            "platform_type": prow["platform_type"],
            "orientation": prow["orientation"],
            "labeled": True,
            "has_rip": int(has_rip),
            "n_frames_processed": n_ok,
            "n_rip_sampled": n_rip_frames,
            "bhi": nanmean(bhis),
            "g_gap": nanmean(gaps),
            "d_type": nanmean(dtypes),
            "iou_cols_mean": iou_m,
            "precision_at_gap_mean": nanmean(precs),
            "recall_at_gap_mean": nanmean(recs),
            "corr_gap_rip_mean": nanmean(corrs),
            "motion_absdiff": motion,
            "low_motion_proxy": False,
        }
        video_out.append(row)
        if has_rip and np.isfinite(iou_m) and iou_m > best_iou and last_pack is not None:
            best_iou = iou_m
            example = last_pack
        if i % 10 == 0 or i == len(candidates):
            print(f"  [{i}/{len(candidates)}] last={vid} frames={n_ok} bhi={row['bhi']:.3f} iou={iou_m:.3f}")

    finite_m = [m for m in motion_vals if np.isfinite(m)]
    mot_cut = float(np.percentile(finite_m, MOTION_PROXY_PCTL)) if finite_m else float("inf")
    for r in video_out:
        r["low_motion_proxy"] = bool(np.isfinite(r["motion_absdiff"]) and r["motion_absdiff"] <= mot_cut)
    n_low = sum(1 for r in video_out if r["low_motion_proxy"])

    csv_path = out_dir / "ripvis_spatial_video.csv"
    if video_out:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(video_out[0].keys()))
            w.writeheader()
            w.writerows(video_out)

    labeled = video_out
    auroc = {
        "all_labeled_bhi": metrics_block(labeled, "bhi"),
        "all_labeled_ggap": metrics_block(labeled, "g_gap"),
    }
    lowm = [r for r in labeled if r["low_motion_proxy"]]
    if lowm:
        auroc["low_motion_proxy_bhi"] = metrics_block(lowm, "bhi")
        auroc["low_motion_proxy_ggap"] = metrics_block(lowm, "g_gap")
    for src in sorted({r["source"] for r in labeled}):
        sub = [r for r in labeled if r["source"] == src]
        if len(sub) >= 8 and len({r["has_rip"] for r in sub}) == 2:
            auroc[f"source_{src}_bhi"] = metrics_block(sub, "bhi")
    unibuc = [r for r in labeled if r["platform_type"] == "drone_or_phone"]
    unk = [r for r in labeled if r["platform_type"] == "unknown"]
    if len(unibuc) >= 8 and len({r["has_rip"] for r in unibuc}) == 2:
        auroc["drone_or_phone_bhi"] = metrics_block(unibuc, "bhi")
    if len(unk) >= 8 and len({r["has_rip"] for r in unk}) == 2:
        auroc["unknown_platform_bhi"] = metrics_block(unk, "bhi")

    rip_only = [r for r in labeled if r["has_rip"]]
    def med(key):
        a = np.asarray([r[key] for r in rip_only], dtype=float)
        a = a[np.isfinite(a)]
        if not a.size:
            return None, None
        return round(float(np.mean(a)), 4), round(float(np.median(a)), 4)

    iou_mean, iou_med = med("iou_cols_mean")
    p_mean, p_med = med("precision_at_gap_mean")
    r_mean, r_med = med("recall_at_gap_mean")
    c_mean, _ = med("corr_gap_rip_mean")

    all_auc = (auroc.get("all_labeled_bhi") or {}).get("auroc")
    low_auc = (auroc.get("low_motion_proxy_bhi") or {}).get("auroc")
    interp_bits = [
        f"Official metadata has 0 fixed-camera videos. Unibuc n={source_counts.get('unibuc', 0)} "
        f"mapped to drone_or_phone; remaining sources unknown.",
        f"Train/val video-level BHI AUROC={all_auc if all_auc is not None else 'N/A'} "
        f"(locked mixed-platform 0.41 used a different protocol including unlabeled test as negatives).",
        f"Low-motion camera-stability proxy AUROC={low_auc if low_auc is not None else 'N/A'} (n={n_low}).",
        f"Among has_rip videos, mean column IoU of foam-gap vs rip mask = {iou_mean}.",
    ]
    if all_auc is not None and all_auc < 0.55:
        interp_bits.append(
            "AUROC remains near chance (~0.4–0.5): foam-gap / BHI does not reliably rank RipVIS "
            "rip vs no-rip videos. Report this honestly; do not cite as a main positive result."
        )
    if iou_mean is not None and iou_mean < 0.25:
        interp_bits.append(
            "Low column IoU indicates alongshore foam gaps only weakly overlap RipVIS instance masks "
            "(viewpoint mix + HSV foam baseline)."
        )

    def _clean(obj):
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        return obj

    summary = {
        "locked_auroc_all_platform": 0.41,
        "n_local_videos": len(platform_rows),
        "n_processed": len(video_out),
        "n_frames_target": args.n_frames,
        "max_width": args.max_width,
        "source_counts": dict(source_counts),
        "platform_counts": dict(platform_counts),
        "n_fixed_camera_official": 0,
        "n_low_motion_proxy": n_low,
        "motion_absdiff_tertile_cut": mot_cut if np.isfinite(mot_cut) else None,
        "auroc": _clean(auroc),
        "spatial_has_rip": {
            "n": len(rip_only),
            "iou_mean": iou_mean,
            "iou_median": iou_med,
            "prec_mean": p_mean,
            "prec_median": p_med,
            "rec_mean": r_mean,
            "rec_median": r_med,
            "corr_mean": c_mean,
        },
        "gap_col_thresh": GAP_COL_THRESH,
        "rip_col_thresh": RIP_COL_THRESH,
        "d_type": "alongshore foam entropy (single frame; no temporal term)",
        "interpretation": " ".join(interp_bits),
        "example_video_id": example.get("video_id") if example else None,
        "note": "Supplementary. Locked AUROC 0.41 not overwritten.",
    }
    json_path = out_dir / "ripvis_spatial_metrics.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {json_path}")

    write_report(out_dir / "ripvis_fixedcam_report.md", summary, dict(source_counts), dict(platform_counts))
    plot_fig4(
        fig_dir / "fig4_bhi_ripvis_spatial.png",
        example,
        video_out,
        summary,
        dict(source_counts),
        dict(platform_counts),
    )


if __name__ == "__main__":
    main()
