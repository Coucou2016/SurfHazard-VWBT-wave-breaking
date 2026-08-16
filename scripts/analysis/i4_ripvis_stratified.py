"""I4 — RipVIS geometric audit, stratified.

Uses existing per-video spatial metrics (train/val, official Source mapping).
Optional --decode-sweep re-reads videos to vary foam-gap column threshold.

Does not overwrite outputs/locked_results_v1/ (locked mixed-platform AUROC 0.41).
"""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from innovation_common import (
    auroc_safe,
    auprc_safe,
    fnum,
    nanmean,
    nanmedian,
    read_csv,
    root,
    write_csv,
    write_json,
)


def _finite(xs):
    return [float(x) for x in xs if x is not None and np.isfinite(float(x))]


def _stratum_block(rows: list[dict], name: str) -> dict:
    labeled = [r for r in rows if str(r.get("labeled", "True")).lower() in {"true", "1"}]
    has = [r for r in labeled if int(float(r.get("has_rip") or 0)) == 1]
    iou = _finite([r.get("iou_cols_mean") for r in has])
    prec = _finite([r.get("precision_at_gap_mean") for r in has])
    rec = _finite([r.get("recall_at_gap_mean") for r in has])
    y = [int(float(r.get("has_rip") or 0)) for r in labeled]
    return {
        "stratum": name,
        "n_labeled": len(labeled),
        "n_pos": int(sum(y)),
        "n_neg": int(len(y) - sum(y)),
        "n_has_rip_spatial": len(has),
        "iou_mean": nanmean(iou),
        "iou_median": nanmedian(iou),
        "prec_mean": nanmean(prec),
        "prec_median": nanmedian(prec),
        "rec_mean": nanmean(rec),
        "rec_median": nanmedian(rec),
        "auroc_bhi": auroc_safe(y, [fnum(r.get("bhi")) for r in labeled]),
        "auroc_ggap": auroc_safe(y, [fnum(r.get("g_gap")) for r in labeled]),
        "auprc_bhi": auprc_safe(y, [fnum(r.get("bhi")) for r in labeled]),
        "auprc_ggap": auprc_safe(y, [fnum(r.get("g_gap")) for r in labeled]),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--decode-sweep", action="store_true")
    p.add_argument("--max-videos", type=int, default=0, help="Limit decode-sweep videos (0=all)")
    args = p.parse_args()
    r = root()
    out = r / "outputs/innovation"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = r / "outputs/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows = read_csv(r / "outputs/validation/ripvis/ripvis_spatial_video.csv")
    for row in rows:
        row["has_rip"] = int(float(row.get("has_rip") or 0))
        row["labeled"] = str(row.get("labeled", "True")).lower() in {"true", "1"}
        row["low_motion_proxy"] = str(row.get("low_motion_proxy", "False")).lower() in {"true", "1"}
        for k in ("bhi", "g_gap", "d_type", "iou_cols_mean", "precision_at_gap_mean",
                  "recall_at_gap_mean", "corr_gap_rip_mean", "motion_absdiff"):
            row[k] = fnum(row.get(k))

    labeled = [x for x in rows if x["labeled"]]
    has = [x for x in labeled if x["has_rip"] == 1]
    neg = [x for x in labeled if x["has_rip"] == 0]

    strata = [
        _stratum_block(labeled, "all_labeled"),
        _stratum_block([x for x in labeled if x.get("platform_type") == "drone_or_phone"], "drone_or_phone"),
        _stratum_block([x for x in labeled if x.get("platform_type") == "unknown"], "unknown_platform"),
        _stratum_block([x for x in labeled if x.get("source") == "internet"], "source_internet"),
        _stratum_block([x for x in labeled if x.get("source") == "unibuc"], "source_unibuc"),
        _stratum_block([x for x in labeled if x.get("source") == "de_silva"], "source_de_silva"),
        _stratum_block([x for x in labeled if x.get("orientation") == "landscape"], "landscape"),
        _stratum_block([x for x in labeled if x.get("orientation") == "portrait"], "portrait"),
        _stratum_block([x for x in labeled if x.get("low_motion_proxy")], "low_motion_proxy"),
        _stratum_block([x for x in labeled if not x.get("low_motion_proxy")], "not_low_motion"),
    ]
    # g_gap terciles among has_rip (how 'gappy' the foam is)
    gvals = np.array([x["g_gap"] for x in has], dtype=float)
    if np.isfinite(gvals).sum() >= 9:
        q1, q2 = np.nanquantile(gvals, [1 / 3, 2 / 3])
        for x in has:
            if x["g_gap"] <= q1:
                x["ggap_tercile"] = "low_gap"
            elif x["g_gap"] <= q2:
                x["ggap_tercile"] = "mid_gap"
            else:
                x["ggap_tercile"] = "high_gap"
        for lab in ("low_gap", "mid_gap", "high_gap"):
            sub = [x for x in has if x.get("ggap_tercile") == lab]
            # spatial only (all pos)
            strata.append({
                "stratum": f"has_rip_{lab}",
                "n_labeled": len(sub),
                "n_pos": len(sub),
                "n_neg": 0,
                "n_has_rip_spatial": len(sub),
                "iou_mean": nanmean([x["iou_cols_mean"] for x in sub]),
                "prec_mean": nanmean([x["precision_at_gap_mean"] for x in sub]),
                "rec_mean": nanmean([x["recall_at_gap_mean"] for x in sub]),
                "auroc_bhi": None,
                "auroc_ggap": None,
            })

    write_csv(out / "i4_strata.csv", strata)

    # False positives: high gap, no rip. False negatives: has rip, low recall
    fp = sorted(neg, key=lambda x: x["g_gap"], reverse=True)[:15]
    fn = sorted(
        [x for x in has if np.isfinite(x["recall_at_gap_mean"])],
        key=lambda x: x["recall_at_gap_mean"],
    )[:15]
    fp_rows = [{
        "kind": "false_positive_high_gap",
        "video_id": x["video_id"],
        "source": x.get("source"),
        "platform_type": x.get("platform_type"),
        "orientation": x.get("orientation"),
        "g_gap": x["g_gap"],
        "bhi": x["bhi"],
        "iou_cols_mean": x.get("iou_cols_mean"),
        "precision_at_gap_mean": x.get("precision_at_gap_mean"),
        "recall_at_gap_mean": x.get("recall_at_gap_mean"),
    } for x in fp]
    fn_rows = [{
        "kind": "false_negative_low_recall",
        "video_id": x["video_id"],
        "source": x.get("source"),
        "platform_type": x.get("platform_type"),
        "orientation": x.get("orientation"),
        "g_gap": x["g_gap"],
        "bhi": x["bhi"],
        "iou_cols_mean": x.get("iou_cols_mean"),
        "precision_at_gap_mean": x.get("precision_at_gap_mean"),
        "recall_at_gap_mean": x.get("recall_at_gap_mean"),
    } for x in fn]
    write_csv(out / "i4_error_cases.csv", fp_rows + fn_rows)

    sweep = None
    if args.decode_sweep:
        sweep = _decode_sweep(r, max_videos=args.max_videos or None)
        write_json(out / "i4_threshold_sweep.json", sweep)
        write_csv(out / "i4_threshold_sweep.csv", sweep.get("rows") or [])

    summary = {
        "n_processed_csv": len(rows),
        "n_labeled": len(labeled),
        "n_pos": len(has),
        "n_neg": len(neg),
        "locked_mixed_platform_auroc": 0.41,
        "spatial_all_has_rip": {
            "iou_mean": nanmean([x["iou_cols_mean"] for x in has]),
            "prec_mean": nanmean([x["precision_at_gap_mean"] for x in has]),
            "rec_mean": nanmean([x["recall_at_gap_mean"] for x in has]),
        },
        "strata": strata,
        "n_fp_listed": len(fp_rows),
        "n_fn_listed": len(fn_rows),
        "decode_sweep_ran": bool(args.decode_sweep),
        "design_constraints": [
            "Recall-at-gap ~0.74 with precision ~0.43: foam gaps cover most annotated channels but over-call.",
            "Official metadata has 0 fixed-camera flags; Unibuc = drone/phone only.",
            "Alongshore column overlap assumes a roughly shore-parallel FOV; bird's-eye drone views violate it.",
        ],
    }
    write_json(out / "i4_stratified_summary.json", summary)
    _write_report(out / "i4_stratified_report.md", summary)
    _plot(fig_dir / "fig_i4_geometry_audit.png", labeled, has, strata, sweep)
    print(f"I4 done → {out / 'i4_stratified_report.md'}")


def _decode_sweep(r: Path, max_videos: int | None) -> dict:
    """Re-decode a subset and vary GAP_COL_THRESH. Slow path."""
    import sys
    sys.path.insert(0, str(r / "scripts/analysis"))
    import ripvis_spatial_consistency as sp

    threshs = [0.05, 0.10, 0.15, 0.20, 0.30]
    coco_train = sp.load_coco(r / "data/ripvis/train/coco_annotations/train.json")
    coco_val = sp.load_coco(r / "data/ripvis/val/coco_annotations/val.json")
    by_video = {**coco_train, **coco_val}
    man = {row["video_id"]: row for row in read_csv(r / "outputs/validation/ripvis/ripvis_platform_manifest.csv")}
    video_csv = read_csv(r / "outputs/validation/ripvis/ripvis_spatial_video.csv")
    ids = [row["video_id"] for row in video_csv if str(row.get("labeled", "True")).lower() in {"true", "1"}]
    if max_videos:
        ids = ids[:max_videos]
    acc = {t: {"iou": [], "prec": [], "rec": []} for t in threshs}
    n_ok = 0
    for vid in ids:
        frames = by_video.get(vid)
        if not frames:
            continue
        prow = man.get(vid, {})
        vraw = (prow.get("video_path") or "").replace("\\", "/")
        mp4 = (r / vraw) if vraw else None
        if mp4 is None or not mp4.exists():
            continue
        import cv2
        cap = cv2.VideoCapture(str(mp4))
        sampled = sp.subsample(frames, sp.N_FRAMES)
        col_pairs = []
        for im in sampled:
            frame = sp.read_frame(cap, im["frame_idx"])
            if frame is None:
                continue
            rip = sp.rasterize_rips(im["height"], im["width"], im["anns"])
            frame, rip = sp.resize_pair(frame, rip, sp.MAX_WIDTH)
            feat = sp.spatial_bhi(frame)
            col_rip = np.mean(rip > 0, axis=0) if rip is not None else np.zeros_like(feat["col_foam"])
            col_pairs.append((feat["col_foam"], col_rip, bool(im["anns"])))
        cap.release()
        if not col_pairs:
            continue
        n_ok += 1
        has_rip = any(h for _, _, h in col_pairs)
        if not has_rip:
            continue
        for t in threshs:
            ious, precs, recs = [], [], []
            for cf, cr, _h in col_pairs:
                gap = cf < t
                ripc = cr > sp.RIP_COL_THRESH
                inter = int(np.logical_and(gap, ripc).sum())
                union = int(np.logical_or(gap, ripc).sum())
                n_gap = int(gap.sum())
                n_rip = int(ripc.sum())
                ious.append(inter / union if union else float("nan"))
                precs.append(inter / n_gap if n_gap else float("nan"))
                recs.append(inter / n_rip if n_rip else float("nan"))
            acc[t]["iou"].append(nanmean(ious))
            acc[t]["prec"].append(nanmean(precs))
            acc[t]["rec"].append(nanmean(recs))
    rows = []
    for t in threshs:
        rows.append({
            "gap_col_thresh": t,
            "n_videos_has_rip": len(acc[t]["iou"]),
            "iou_mean": nanmean(acc[t]["iou"]),
            "prec_mean": nanmean(acc[t]["prec"]),
            "rec_mean": nanmean(acc[t]["rec"]),
        })
    return {"n_decoded": n_ok, "rows": rows, "note": "has_rip videos only; alongshore column overlap"}


def _write_report(path: Path, s: dict) -> None:
    def fmt(x, nd=3):
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return "NA"
        return f"{x:.{nd}f}"

    lines = [
        "# I4 RipVIS geometric audit (stratified)",
        "",
        "Supplementary. Locked mixed-platform AUROC **0.41** is unchanged. "
        "Official metadata has **0** fixed-camera flags.",
        "",
        f"- Labeled videos: **{s['n_labeled']}** (pos={s['n_pos']}, neg={s['n_neg']}).",
        f"- Has-rip column IoU mean={fmt(s['spatial_all_has_rip']['iou_mean'])}, "
        f"precision-at-gap={fmt(s['spatial_all_has_rip']['prec_mean'])}, "
        f"recall-at-gap={fmt(s['spatial_all_has_rip']['rec_mean'])}.",
        "",
        "## Strata",
        "",
        "| Stratum | n | pos | IoU | Prec | Rec | AUROC BHI | AUROC G_gap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in s["strata"]:
        lines.append(
            f"| {d['stratum']} | {d.get('n_labeled', '')} | {d.get('n_pos', '')} | "
            f"{fmt(d.get('iou_mean'))} | {fmt(d.get('prec_mean'))} | {fmt(d.get('rec_mean'))} | "
            f"{fmt(d.get('auroc_bhi'))} | {fmt(d.get('auroc_ggap'))} |"
        )
    lines += ["", "## Design constraints", ""]
    for c in s["design_constraints"]:
        lines.append(f"- {c}")
    lines += [
        "",
        "## Files",
        "",
        "- `outputs/innovation/i4_strata.csv`",
        "- `outputs/innovation/i4_error_cases.csv`",
        "- `outputs/figures/fig_i4_geometry_audit.png`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot(path, labeled, has, strata, sweep) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from plot_style import FIG_DPI, use_science_style

    use_science_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))
    ax = axes[0, 0]
    plat = defaultdict(list)
    for x in has:
        plat[x.get("platform_type") or "unknown"].append(x["iou_cols_mean"])
    labs = sorted(plat)
    ax.boxplot([_finite(plat[k]) for k in labs], tick_labels=labs, showfliers=False)
    ax.set_ylabel("Column IoU")
    ax.set_title("(a) Foam-gap vs rip IoU by platform")

    ax = axes[0, 1]
    src = defaultdict(list)
    for x in has:
        src[x.get("source") or "unknown"].append(x["precision_at_gap_mean"])
    labs = sorted(src)
    recs = [_finite([x["recall_at_gap_mean"] for x in has if (x.get("source") or "unknown") == k]) for k in labs]
    precs = [_finite(src[k]) for k in labs]
    ax.boxplot(precs, positions=np.arange(len(labs)) - 0.15, widths=0.28, showfliers=False)
    ax.boxplot(recs, positions=np.arange(len(labs)) + 0.15, widths=0.28, showfliers=False)
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(labs, rotation=20, ha="right")
    ax.set_ylabel("Precision / recall at gap")
    ax.set_title("(b) Precision (left) vs recall (right) by Source")

    ax = axes[1, 0]
    ax.scatter(
        [x["precision_at_gap_mean"] for x in has],
        [x["recall_at_gap_mean"] for x in has],
        c=["#6a1b9a" if x.get("platform_type") == "drone_or_phone" else "#1565c0" for x in has],
        s=28, alpha=0.75,
    )
    ax.set_xlabel("Precision-at-gap")
    ax.set_ylabel("Recall-at-gap")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("(c) Has-rip videos: precision–recall")
    ax.plot([0, 1], [0, 1], "k--", lw=0.6, alpha=0.4)

    ax = axes[1, 1]
    if sweep and sweep.get("rows"):
        th = [d["gap_col_thresh"] for d in sweep["rows"]]
        ax.plot(th, [d["iou_mean"] for d in sweep["rows"]], "o-", label="IoU")
        ax.plot(th, [d["prec_mean"] for d in sweep["rows"]], "s-", label="Precision")
        ax.plot(th, [d["rec_mean"] for d in sweep["rows"]], "^-", label="Recall")
        ax.set_xlabel("Gap column threshold")
        ax.set_ylabel("Mean (has-rip videos)")
        ax.set_title("(d) Threshold sweep (decoded)")
        ax.legend(fontsize=7)
    else:
        names = [d["stratum"] for d in strata if d.get("n_neg", 1) >= 0 and d["stratum"].startswith("all") or d["stratum"] in {
            "drone_or_phone", "unknown_platform", "landscape", "portrait", "low_motion_proxy",
        }]
        use = [d for d in strata if d["stratum"] in {
            "all_labeled", "drone_or_phone", "unknown_platform", "landscape", "portrait", "low_motion_proxy",
        }]
        x = np.arange(len(use))
        ax.bar(x - 0.2, [d.get("auroc_bhi") or 0 for d in use], 0.4, label="AUROC BHI")
        ax.bar(x + 0.2, [d.get("auroc_ggap") or 0 for d in use], 0.4, label="AUROC G_gap")
        ax.axhline(0.5, color="k", ls="--", lw=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([d["stratum"] for d in use], rotation=25, ha="right", fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_ylabel("AUROC")
        ax.set_title("(d) Video-level AUROC by stratum (NA if one class)")
        ax.legend(fontsize=7)

    fig.suptitle("I4 | Foam-gap ≠ rip channel: stratified geometry audit", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
