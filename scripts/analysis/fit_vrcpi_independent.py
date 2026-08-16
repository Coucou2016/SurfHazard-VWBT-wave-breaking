"""Fit vRCPI logistic regression on independent rip labels only (not BHI pseudo-labels).

Sources:
  - WebCOOS Currituck YOLOv8n+SAHI rip detections vs VWBT Currituck BHI clips
  - RipVIS video-level foam BHI vs has_rip

Cross-validation is grouped by date (WebCOOS) or video/platform (RipVIS),
never a random row split of leaked same-day samples.

Does not overwrite locked JSON files.
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _parse_clip_dt(clip_id: str) -> datetime | None:
    ts = clip_id.rsplit("-", 1)[-1]
    if ts.endswith("Z") and len(ts) >= 15:
        try:
            return datetime.strptime(ts[:14], "%Y%m%d%H%M%S")
        except ValueError:
            return None
    return None


def _parse_rip_ts(ts: str) -> datetime | None:
    if not ts:
        return None
    s = ts.replace("-", "").replace(":", "").replace("T", "")
    if s.endswith("Z"):
        s = s[:-1]
    s = s[:14]
    try:
        return datetime.strptime(s, "%Y%m%d%H%M%S")
    except ValueError:
        return None


def load_currituck_clips(bhi_csv: Path) -> list[dict]:
    rows = []
    with bhi_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if "currituck" not in (r.get("camera") or "").lower():
                continue
            dt = _parse_clip_dt(r.get("clip_id", ""))
            if dt is None:
                continue
            rows.append({
                "clip_id": r["clip_id"],
                "dt": dt,
                "date": dt.date().isoformat(),
                "cv_y": float(r.get("cv_y") or 0),
                "g_gap": float(r.get("g_gap") or 0),
                "o_offshore": float(r.get("o_offshore") or 0),
                "bhi": float(r.get("bhi") or 0),
                "Hs": float(r.get("wave_height") or 0),
                "Tp": float(r.get("wave_period") or 0),
            })
    return rows


def load_rip_times(rip_csv: Path) -> list[datetime]:
    times = []
    with rip_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            dt = _parse_rip_ts(r.get("timestamp_utc") or "")
            if dt:
                times.append(dt)
    return times


def label_clips_same_date(clips: list[dict], rip_times: list[datetime]) -> tuple[np.ndarray, list[str]]:
    rip_dates = {t.date().isoformat() for t in rip_times}
    y = np.array([1 if c["date"] in rip_dates else 0 for c in clips], dtype=int)
    groups = [c["date"] for c in clips]
    return y, groups


def label_clips_window(clips: list[dict], rip_times: list[datetime], minutes: int = 30) -> np.ndarray:
    if not rip_times:
        return np.zeros(len(clips), dtype=int)
    rip_arr = np.array([t.timestamp() for t in rip_times], dtype=np.float64)
    rip_arr.sort()
    half = minutes * 60.0
    y = np.zeros(len(clips), dtype=int)
    for i, c in enumerate(clips):
        t = c["dt"].timestamp()
        j = int(np.searchsorted(rip_arr, t))
        cand = []
        if j < len(rip_arr):
            cand.append(abs(rip_arr[j] - t))
        if j > 0:
            cand.append(abs(rip_arr[j - 1] - t))
        if cand and min(cand) <= half:
            y[i] = 1
    return y


def grouped_logistic(X: np.ndarray, y: np.ndarray, groups: np.ndarray, feature_names: list[str]) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    n = len(y)
    n_pos = int(y.sum())
    n_neg = n - n_pos
    out = {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "prevalence": round(float(y.mean()), 4) if n else None,
        "feature_names": feature_names,
    }
    if n < 20 or n_pos < 3 or n_neg < 3:
        out["error"] = "too few samples or classes for CV"
        return out

    n_groups = len(set(groups.tolist()))
    n_splits = int(min(5, n_groups, n_pos, n_neg))
    if n_splits < 2:
        n_splits = 2
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")),
    ])
    try:
        cv = GroupKFold(n_splits=n_splits)
        y_prob = cross_val_predict(pipe, X, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
        cv_name = f"GroupKFold(n_splits={n_splits}, grouped by date/video)"
    except Exception as exc:
        cv = StratifiedKFold(n_splits=min(5, n_pos, n_neg), shuffle=True, random_state=42)
        y_prob = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
        cv_name = f"StratifiedKFold fallback ({exc})"

    pipe.fit(X, y)
    coef = pipe.named_steps["lr"].coef_[0]
    out.update({
        "cv": cv_name,
        "auroc": round(float(roc_auc_score(y, y_prob)), 4),
        "auprc": round(float(average_precision_score(y, y_prob)), 4),
        "brier": round(float(brier_score_loss(y, y_prob)), 4),
        "intercept": round(float(pipe.named_steps["lr"].intercept_[0]), 6),
        "coefficients": {name: round(float(c), 6) for name, c in zip(feature_names, coef)},
    })
    return out


def load_windows(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    names = ["bhi_mean", "wave_height_mean", "wave_period_mean", "cv_y_mean", "g_gap_mean"]
    X = np.column_stack([[float(r[k]) for r in rows] for k in names])
    y = np.array([int(r["rip_detected"]) for r in rows], dtype=int)
    groups = np.array([str(r["window_start"])[:10] for r in rows])
    return X, y, groups, names


def load_ripvis(path: Path, platform_path: Path | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    plat = {}
    if platform_path and platform_path.exists():
        with platform_path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                plat[r.get("video_id", "")] = r.get("platform_type") or r.get("split") or "unk"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    names = ["cv_y", "g_gap", "o_offshore", "bhi"]
    X = np.column_stack([[float(r[k]) for r in rows] for k in names])
    y = np.array([1 if str(r.get("has_rip", "")).lower() in ("true", "1") else 0 for r in rows], dtype=int)
    groups = np.array([
        plat.get(r["video_id"], r.get("split") or r["video_id"])
        for r in rows
    ])
    return X, y, groups, names


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bhi-csv", type=Path, default=Path("outputs/bhi/bhi_features.csv"))
    parser.add_argument("--rip-csv", type=Path, default=Path("data/webcoos/currituck_rip_detection_full.csv"))
    parser.add_argument("--window-csv", type=Path, default=Path("outputs/validation/webcoos/window_level/currituck_window_features.csv"))
    parser.add_argument("--ripvis-csv", type=Path, default=Path("outputs/validation/ripvis/ripvis_real_bhi_all.csv"))
    parser.add_argument("--ripvis-platform", type=Path, default=Path("outputs/validation/ripvis/ripvis_platform_manifest.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/vrcpi_model"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results: dict = {
        "statement": (
            "vRCPI AUROC=1.00 / AUPRC=1.00 from BHI-percentile pseudo-labels is INVALID "
            "(circular: the same BHI components are used as features and to define y). "
            "This report uses independent WebCOOS and RipVIS rip labels only."
        ),
        "locked_independent_reference": {
            "webcoos_auroc": 0.52,
            "ripvis_auroc": 0.41,
            "source": "outputs/locked_results_v1/",
        },
    }

    clips = load_currituck_clips(args.bhi_csv)
    rip_times = load_rip_times(args.rip_csv) if args.rip_csv.exists() else []
    print(f"Currituck clips: {len(clips)}; rip timestamps: {len(rip_times)}")

    if clips and rip_times:
        y_date, groups = label_clips_same_date(clips, rip_times)
        y_win = label_clips_window(clips, rip_times, 30)
        X = np.column_stack([
            [c["cv_y"] for c in clips],
            [c["g_gap"] for c in clips],
            [c["o_offshore"] for c in clips],
            [c["bhi"] for c in clips],
            [c["Hs"] for c in clips],
            [c["Tp"] for c in clips],
        ])
        names = ["cv_y", "g_gap", "o_offshore", "bhi", "Hs", "Tp"]
        g_arr = np.array(groups)
        results["webcoos_clip_same_date"] = grouped_logistic(X, y_date, g_arr, names)
        results["webcoos_clip_same_date"]["label_rule"] = (
            "y=1 if clip calendar date has any WebCOOS rip detection (matches locked 295-pos construction if counts agree)"
        )
        results["webcoos_clip_pm30min"] = grouped_logistic(X, y_win, g_arr, names)
        results["webcoos_clip_pm30min"]["label_rule"] = "y=1 if a rip detection falls within ±30 min of clip timestamp"
        X_bht = np.column_stack([
            [c["bhi"] for c in clips],
            [c["Hs"] for c in clips],
            [c["Tp"] for c in clips],
        ])
        results["webcoos_clip_same_date_BHI_Hs_Tp"] = grouped_logistic(X_bht, y_date, g_arr, ["BHI", "Hs", "Tp"])
        print("WebCOOS same-date AUROC", results["webcoos_clip_same_date"].get("auroc"),
              "n_pos", results["webcoos_clip_same_date"].get("n_pos"))
        print("WebCOOS ±30min AUROC", results["webcoos_clip_pm30min"].get("auroc"),
              "n_pos", results["webcoos_clip_pm30min"].get("n_pos"))

    if args.window_csv.exists():
        Xw, yw, gw, nw = load_windows(args.window_csv)
        results["webcoos_window_30min"] = grouped_logistic(Xw, yw, gw, nw)
        results["webcoos_window_30min"]["label_rule"] = "Existing 30-min windows; y=rip_detected; GroupKFold by date"
        print("WebCOOS window AUROC", results["webcoos_window_30min"].get("auroc"))

    if args.ripvis_csv.exists():
        Xr, yr, gr, nr = load_ripvis(args.ripvis_csv, args.ripvis_platform)
        results["ripvis_video"] = grouped_logistic(Xr, yr, gr, nr)
        results["ripvis_video"]["label_rule"] = (
            "One row per RipVIS video; y=has_rip from annotations; grouped by platform/split (not random frames)"
        )
        print("RipVIS AUROC", results["ripvis_video"].get("auroc"))

    json_path = args.out_dir / "vrcpi_independent_metrics.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    def _block(title: str, d: dict) -> list[str]:
        if not d:
            return []
        lines = [f"## {title}", ""]
        if d.get("error"):
            lines += [f"- Error: {d['error']}", ""]
            return lines
        lines += [
            f"- Label rule: {d.get('label_rule', '')}",
            f"- N = {d.get('n')} (pos={d.get('n_pos')}, neg={d.get('n_neg')}, prevalence={d.get('prevalence')})",
            f"- CV: {d.get('cv')}",
            f"- **AUROC = {d.get('auroc')}**",
            f"- AUPRC = {d.get('auprc')}",
            f"- Brier = {d.get('brier')}",
            f"- Intercept = {d.get('intercept')}",
            "",
            "| Feature | Coefficient |",
            "|---------|-------------|",
        ]
        for k, v in (d.get("coefficients") or {}).items():
            lines.append(f"| {k} | {v:+.6f} |")
        lines.append("")
        return lines

    md = [
        "# Independent-label vRCPI (logistic regression)",
        "",
        "## Invalid circular result",
        "",
        "**AUROC = 1.00 and AUPRC = 1.00 must not appear in the paper.**",
        "Those numbers come from logistic regression trained on BHI-percentile *pseudo-labels*",
        "(high-risk = BHI ≥ P90, low-risk = BHI ≤ P50) using BHI components as features.",
        "That is circular by construction. Locked independent numbers are WebCOOS AUROC **0.52**",
        "and RipVIS AUROC **0.41** (`outputs/locked_results_v1/`).",
        "",
        "This file refits L2 logistic regression on **independent** rip labels only.",
        "CV is grouped by date (WebCOOS) or platform/split (RipVIS), not a random row split.",
        "",
    ]
    md += _block("WebCOOS Currituck — clip-level, same-date rip presence", results.get("webcoos_clip_same_date") or {})
    md += _block("WebCOOS Currituck — clip-level, BHI+Hs+Tp, same-date labels", results.get("webcoos_clip_same_date_BHI_Hs_Tp") or {})
    md += _block("WebCOOS Currituck — clip-level, ±30 min matching", results.get("webcoos_clip_pm30min") or {})
    md += _block("WebCOOS Currituck — 30-min windows (existing features)", results.get("webcoos_window_30min") or {})
    md += _block("RipVIS — video-level foam BHI vs has_rip", results.get("ripvis_video") or {})
    md += [
        "## What this does not replace",
        "",
        "- Locked JSON files under `outputs/locked_results_v1/` are unchanged.",
        "- Pseudo-label coefficients in `vrcpi_coefficients.json` remain historical (do not cite 1.00).",
        "",
        f"Machine-readable: `{json_path.as_posix()}`.",
        "",
    ]
    report_path = args.out_dir / "vrcpi_independent_report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
