"""Compute spatial-only BHI on WebCOOS full-FOV stills and match to rip labels.

Single-still D_type uses alongshore foam entropy only (no temporal term).
Does not overwrite outputs/locked_results_v1/.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "features"))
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
MATCH_MINUTES = 30


def parse_ts(raw: str) -> datetime | None:
    if not raw:
        return None
    s = raw.replace("-", "").replace(":", "").replace("T", "").replace("Z", "")
    s = s[:14]
    try:
        return datetime.strptime(s, "%Y%m%d%H%M%S")
    except ValueError:
        return None


def still_dt_from_name(name: str) -> datetime | None:
    # camera_YYYYMMDDTHHMMSSZ.jpg
    stem = Path(name).stem
    parts = stem.rsplit("_", 1)
    if len(parts) != 2:
        return None
    return parse_ts(parts[1])


def camera_from_name(name: str) -> str:
    stem = Path(name).stem
    parts = stem.rsplit("_", 1)
    return parts[0] if len(parts) == 2 else stem


def compute_fov_bhi(img_bgr: np.ndarray) -> dict:
    mask = segment_foam_bgr(img_bgr)
    p_bar, _ = breaking_probability_map(mask, n_bins=20)
    cv_y = cv_along_profile(p_bar)
    g_gap = gap_metric(mask)
    o_off = offshore_contrast(p_bar)
    d_type = alongshore_foam_entropy(mask)  # spatial only
    bhi = cv_y + LAMBDA_GAP * g_gap + LAMBDA_OFFSHORE * o_off + LAMBDA_DTYPE * d_type
    foam_frac = float(np.mean(mask > 0))
    return {
        "cv_y": round(cv_y, 6),
        "g_gap": round(g_gap, 6),
        "o_offshore": round(o_off, 6),
        "d_type": round(d_type, 6),
        "bhi": round(bhi, 6),
        "foam_frac": round(foam_frac, 6),
        "height": int(img_bgr.shape[0]),
        "width": int(img_bgr.shape[1]),
    }


def load_rip_times(rip_csv: Path) -> list[datetime]:
    times = []
    with rip_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            dt = parse_ts(r.get("timestamp_utc") or "")
            if dt:
                times.append(dt)
    times.sort()
    return times


def nearest_rip(dt: datetime, rip_ts: np.ndarray) -> tuple[float, int]:
    """Return (abs_delta_seconds, y_within_30min)."""
    t = dt.timestamp()
    j = int(np.searchsorted(rip_ts, t))
    cands = []
    if j < len(rip_ts):
        cands.append(abs(rip_ts[j] - t))
    if j > 0:
        cands.append(abs(rip_ts[j - 1] - t))
    if not cands:
        return math.inf, 0
    delta = float(min(cands))
    return delta, int(delta <= MATCH_MINUTES * 60.0)


def auroc_auprc(y: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    if len(set(y.tolist())) < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(y, scores)), float(average_precision_score(y, scores))


def logistic_cv_auroc(X: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos < 5 or n_neg < 5:
        return {"auroc": float("nan"), "auprc": float("nan"), "note": "too few class members for CV"}
    n_splits = min(5, n_pos, n_neg)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000)),
    ])
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    yp = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    return {
        "auroc": round(float(roc_auc_score(y, yp)), 4),
        "auprc": round(float(average_precision_score(y, yp)), 4),
        "n_splits": n_splits,
    }


def write_report(path: Path, stats: dict) -> None:
    locked = stats["locked_reference"]
    lines = [
        "# WebCOOS full-FOV BHI vs rip-detection",
        "",
        "Windowed one-minute stills (not the million-image archive). "
        "BHI is computed on the **full field of view**. "
        "`D_type` is **spatial alongshore foam entropy only** (single stills have no temporal term).",
        "",
        "Does **not** overwrite `outputs/locked_results_v1/`. Locked WebCOOS BHI+Hs+Tp AUROC remains **0.52**.",
        "",
        "## Sample",
        "",
        f"- Stills with BHI: **{stats['n_stills']}**",
        f"- Cameras: {', '.join(stats['cameras'])}",
        f"- Unique dates: **{stats['n_dates']}**",
        f"- Overlap (rip-positive plan) dates in sample: {stats['n_overlap_dates_in_sample']}",
        f"- Currituck stills: {stats['n_currituck']}",
        "",
        "## Labels (Currituck only)",
        "",
        f"- Rip catalog records parsed: {stats['n_rip_records']}",
        f"- Nearest-timestamp window: ±{MATCH_MINUTES} min",
        f"- y=1 (rip within ±{MATCH_MINUTES} min): {stats['n_pos_nearest']} / {stats['n_currituck']} "
        f"(prevalence {stats['prevalence_nearest']:.3f})",
        f"- y=1 (same calendar date has any rip): {stats['n_pos_date']} / {stats['n_currituck']} "
        f"(prevalence {stats['prevalence_date']:.3f})",
        f"- Median |Δt| to nearest rip (min): {stats['median_dt_min']}",
        "",
        "## FOV-BHI vs rip (raw score = BHI)",
        "",
        "Higher BHI scored as more rip-like (same direction as locked BHI-only).",
        "",
        f"- Nearest-timestamp AUROC = **{stats['auroc_nearest']}**  AUPRC = {stats['auprc_nearest']}",
        f"- Same-date AUROC = **{stats['auroc_date']}**  AUPRC = {stats['auprc_date']}",
        "",
        "## Logistic 5-fold CV (FOV-BHI only, Currituck)",
        "",
        f"- Nearest-timestamp: AUROC = {stats['logit_nearest'].get('auroc')}  "
        f"AUPRC = {stats['logit_nearest'].get('auprc')}",
        f"- Same-date: AUROC = {stats['logit_date'].get('auroc')}  "
        f"AUPRC = {stats['logit_date'].get('auprc')}",
        "",
        "## vs locked 0.52",
        "",
        f"- Locked (`outputs/locked_results_v1/webcoos_results_locked.json`): "
        f"VWBT-clip BHI+Hs+Tp logistic AUROC = **{locked['bhi_hs_tp']}**, "
        f"BHI-only = **{locked['bhi_only']}** (295/1289 same-date labels, 19 overlap dates).",
        f"- This run is a **different experiment**: full-FOV stills + spatial BHI, no Hs/Tp.",
        f"- FOV-BHI nearest-timestamp AUROC **{stats['auroc_nearest']}** vs locked 0.52.",
        f"- FOV-BHI same-date AUROC **{stats['auroc_date']}** vs locked 0.52.",
        "",
        "## BHI summary (all stills)",
        "",
        f"- mean={stats['bhi_mean']}  std={stats['bhi_std']}  "
        f"pos_mean={stats['bhi_pos_mean']}  neg_mean={stats['bhi_neg_mean']}",
        "",
        "## Files",
        "",
        "- `outputs/validation/webcoos/webcoos_window_bhi.csv`",
        "- `outputs/validation/webcoos/webcoos_fov_bhi_metrics.json`",
        "- `data/webcoos/downloads/download_plan.json`",
        "",
        f"Generated: {stats['generated']}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    dl = ROOT / "data" / "webcoos" / "downloads"
    out_dir = ROOT / "outputs" / "validation" / "webcoos"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "webcoos_window_bhi.csv"
    report_path = out_dir / "webcoos_fov_bhi_report.md"
    metrics_path = out_dir / "webcoos_fov_bhi_metrics.json"
    plan_path = dl / "download_plan.json"
    rip_csv = ROOT / "data" / "webcoos" / "currituck_rip_detection_full.csv"

    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else {}
    overlap_dates = set(plan.get("overlap_dates") or [])
    rip_times = load_rip_times(rip_csv)
    rip_ts = np.array([t.timestamp() for t in rip_times], dtype=np.float64)
    rip_dates = {t.date().isoformat() for t in rip_times}

    import re
    still_re = re.compile(r"^[a-z0-9_]+_\d{8}T\d{6}Z\.(jpg|jpeg)$", re.I)
    jpgs = sorted(
        p for p in dl.iterdir()
        if still_re.match(p.name)
    )
    rows = []
    for i, fp in enumerate(jpgs, 1):
        dt = still_dt_from_name(fp.name)
        cam = camera_from_name(fp.name)
        img = cv2.imread(str(fp))
        if img is None:
            print(f"SKIP unreadable {fp.name}")
            continue
        feat = compute_fov_bhi(img)
        rec = {
            "filename": fp.name,
            "camera": cam,
            "timestamp_utc": dt.strftime("%Y%m%dT%H%M%SZ") if dt else "",
            "date": dt.date().isoformat() if dt else "",
            **feat,
        }
        if dt is not None and cam == "currituck_hampton_inn" and len(rip_ts):
            delta, y_near = nearest_rip(dt, rip_ts)
            rec["dt_nearest_rip_sec"] = round(delta, 1)
            rec["y_rip_nearest_30min"] = y_near
            rec["y_rip_same_date"] = int(rec["date"] in rip_dates)
        else:
            rec["dt_nearest_rip_sec"] = ""
            rec["y_rip_nearest_30min"] = ""
            rec["y_rip_same_date"] = ""
        rec["is_overlap_date"] = int(rec["date"] in overlap_dates)
        rows.append(rec)
        if i % 25 == 0 or i == len(jpgs):
            print(f"BHI {i}/{len(jpgs)} {fp.name} bhi={feat['bhi']:.4f}")

    if not rows:
        print("No stills found")
        return 1

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    cur = [r for r in rows if r["camera"] == "currituck_hampton_inn" and r["y_rip_nearest_30min"] != ""]
    y_near = np.array([int(r["y_rip_nearest_30min"]) for r in cur], dtype=int)
    y_date = np.array([int(r["y_rip_same_date"]) for r in cur], dtype=int)
    scores = np.array([float(r["bhi"]) for r in cur], dtype=float)
    auroc_n, auprc_n = auroc_auprc(y_near, scores)
    auroc_d, auprc_d = auroc_auprc(y_date, scores)
    X = scores.reshape(-1, 1)
    logit_n = logistic_cv_auroc(X, y_near) if len(cur) else {}
    logit_d = logistic_cv_auroc(X, y_date) if len(cur) else {}

    dts = [float(r["dt_nearest_rip_sec"]) for r in cur if r["dt_nearest_rip_sec"] != ""]
    pos_bhi = [float(r["bhi"]) for r in cur if int(r["y_rip_nearest_30min"]) == 1]
    neg_bhi = [float(r["bhi"]) for r in cur if int(r["y_rip_nearest_30min"]) == 0]
    all_bhi = [float(r["bhi"]) for r in rows]
    cameras = sorted({r["camera"] for r in rows})
    dates = sorted({r["date"] for r in rows if r["date"]})

    def fmt(x):
        return None if x != x else round(float(x), 4)  # NaN check

    stats = {
        "n_stills": len(rows),
        "n_currituck": len(cur),
        "n_dates": len(dates),
        "cameras": cameras,
        "n_overlap_dates_in_sample": len({r["date"] for r in rows if r["is_overlap_date"]}),
        "n_rip_records": len(rip_times),
        "n_pos_nearest": int(y_near.sum()) if len(cur) else 0,
        "n_pos_date": int(y_date.sum()) if len(cur) else 0,
        "prevalence_nearest": round(float(y_near.mean()), 4) if len(cur) else 0.0,
        "prevalence_date": round(float(y_date.mean()), 4) if len(cur) else 0.0,
        "median_dt_min": round(float(np.median(dts) / 60.0), 1) if dts else None,
        "auroc_nearest": fmt(auroc_n),
        "auprc_nearest": fmt(auprc_n),
        "auroc_date": fmt(auroc_d),
        "auprc_date": fmt(auprc_d),
        "logit_nearest": logit_n,
        "logit_date": logit_d,
        "bhi_mean": round(float(np.mean(all_bhi)), 4),
        "bhi_std": round(float(np.std(all_bhi)), 4),
        "bhi_pos_mean": round(float(np.mean(pos_bhi)), 4) if pos_bhi else None,
        "bhi_neg_mean": round(float(np.mean(neg_bhi)), 4) if neg_bhi else None,
        "locked_reference": {"bhi_hs_tp": 0.52, "bhi_only": 0.43},
        "generated": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": "FOV spatial BHI on windowed stills. Not a replacement for locked 0.52.",
    }
    metrics_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    write_report(report_path, stats)
    print(f"Wrote {csv_path} ({len(rows)} rows)")
    print(f"Wrote {report_path}")
    print(
        f"Currituck n={len(cur)} nearest AUROC={stats['auroc_nearest']} "
        f"same-date AUROC={stats['auroc_date']} vs locked 0.52"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
