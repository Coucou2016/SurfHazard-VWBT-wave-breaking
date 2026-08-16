"""Physics-only leave-one-camera-out on clip covariates (CPU-friendly).

Answers: can Hs/Tp/tide/ξ/obliquity classify VWBT breaking type across cameras
without video? Complements (does not replace) locked video LOCO 54.21%.

Does not overwrite outputs/locked_results_v1/.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from innovation_common import camera_to_group, fnum, root, write_csv, write_json

TYPES = ["Plunging", "Spilling", "Surging"]
FEATURE_SETS = {
    "waves": ["hs", "tp"],
    "waves_dir": ["hs", "tp", "obliquity_deg", "wave_direction"],
    "waves_xi": ["hs", "tp", "xi0_camera", "tan_beta_used", "obliquity_deg"],
    "waves_tide": ["hs", "tp", "eta_m", "tide_phase"],
    "full_phys": ["hs", "tp", "eta_m", "tide_phase", "xi0_camera", "obliquity_deg", "wave_direction", "wind_speed"],
    "bhi_only": ["bhi", "cv_y", "g_gap", "o_offshore"],
    "bhi_phys": ["bhi", "cv_y", "g_gap", "o_offshore", "hs", "tp", "eta_m", "tide_phase", "xi0_camera"],
}


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            bt = r.get("breaking_type") or ""
            if bt not in TYPES:
                continue
            g = r.get("group") or camera_to_group(r.get("camera") or "")
            rec = {
                "clip_id": r["clip_id"],
                "group": g,
                "breaking_type": bt,
                "us_tide": int(float(r.get("us_tide") or 0)),
            }
            for k in (
                "bhi", "cv_y", "g_gap", "o_offshore", "hs", "tp", "wave_direction",
                "wind_speed", "obliquity_deg", "xi0_camera", "tan_beta_used",
                "eta_m", "tide_phase", "sky_frac", "foam_frac", "blur_laplacian",
            ):
                rec[k] = fnum(r.get(k))
            rows.append(rec)
    return rows


def impute_matrix(rows: list[dict], keys: list[str]) -> np.ndarray:
    X = np.array([[r[k] for k in keys] for r in rows], dtype=float)
    med = np.nanmedian(X, axis=0)
    for j in range(X.shape[1]):
        col = X[:, j]
        fill = med[j] if np.isfinite(med[j]) else 0.0
        col[np.isnan(col)] = fill
        X[:, j] = col
    return X


def majority_baseline(y: np.ndarray) -> float:
    if len(y) == 0:
        return float("nan")
    c = Counter(y.tolist())
    return c.most_common(1)[0][1] / len(y)


def loco_eval(rows: list[dict], keys: list[str], name: str) -> dict:
    groups = sorted({r["group"] for r in rows})
    le = LabelEncoder().fit(TYPES)
    per_cam = []
    y_all, p_all = [], []
    for held in groups:
        train = [r for r in rows if r["group"] != held]
        valid = [r for r in rows if r["group"] == held]
        if len(valid) < 20 or len(train) < 50:
            continue
        Xtr = impute_matrix(train, keys)
        Xva = impute_matrix(valid, keys)
        ytr = le.transform([r["breaking_type"] for r in train])
        yva = le.transform([r["breaking_type"] for r in valid])
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, C=1.0)),
        ])
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xva)
        maj = majority_baseline(yva)
        acc = float(accuracy_score(yva, pred))
        bal = float(balanced_accuracy_score(yva, pred))
        per_cam.append({
            "held_out": held,
            "n_valid": int(len(valid)),
            "n_train": int(len(train)),
            "accuracy": acc,
            "balanced_accuracy": bal,
            "majority_baseline": float(maj),
            "acc_minus_majority": float(acc - maj),
            "macro_f1": float(f1_score(yva, pred, average="macro", zero_division=0)),
        })
        y_all.extend(yva.tolist())
        p_all.extend(pred.tolist())
    mean_acc = float(np.mean([c["accuracy"] for c in per_cam])) if per_cam else float("nan")
    return {
        "feature_set": name,
        "features": keys,
        "n_clips": len(rows),
        "mean_accuracy": mean_acc,
        "mean_balanced_accuracy": float(np.mean([c["balanced_accuracy"] for c in per_cam])) if per_cam else float("nan"),
        "mean_acc_minus_majority": float(np.mean([c["acc_minus_majority"] for c in per_cam])) if per_cam else float("nan"),
        "pooled_accuracy": float(accuracy_score(y_all, p_all)) if y_all else float("nan"),
        "cameras": per_cam,
        "locked_video_loco_mean": 0.5421,
    }


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    r = root()
    out = r / "outputs/innovation"
    rows = load_rows(r / "outputs/innovation/clip_physics_covariates.csv")
    us_rows = [x for x in rows if x["us_tide"] == 1]

    results = []
    for name, keys in FEATURE_SETS.items():
        # full_phys / waves_tide need tide → US only for fair matrix; others use all
        use = us_rows if ("eta_m" in keys or "tide_phase" in keys) else rows
        # still allow missing tide filled; prefer US for tide features
        res = loco_eval(use, keys, name)
        res["subset"] = "us_tide" if use is us_rows else "all_clips"
        results.append(res)
        print(f"{name:12s} subset={res['subset']:10s} mean_acc={res['mean_accuracy']:.3f} "
              f"Δmaj={res['mean_acc_minus_majority']:+.3f} n={res['n_clips']}")

    # Best set detailed CSV
    best = max(results, key=lambda d: d["mean_accuracy"] if np.isfinite(d["mean_accuracy"]) else -1)
    write_csv(out / "i_phys_loco_by_camera.csv", [
        {**c, "feature_set": best["feature_set"]} for c in best["cameras"]
    ])
    summary = {
        "statement": (
            "Physics-only multinomial logistic LOCO on clip covariates. "
            "Does not overwrite locked video CRNN 54.21%."
        ),
        "results": results,
        "best_feature_set": best["feature_set"],
        "best_mean_accuracy": best["mean_accuracy"],
        "interpretation": _interpret(results),
    }
    write_json(out / "i_phys_loco_summary.json", summary)
    _report(out / "i_phys_loco_report.md", summary)
    print(f"Best={best['feature_set']} mean_acc={best['mean_accuracy']:.3f}")


def _interpret(results: list[dict]) -> list[str]:
    by = {r["feature_set"]: r for r in results}
    lines = []
    v = 0.5421
    for name in ("waves", "waves_xi", "waves_tide", "full_phys", "bhi_only", "bhi_phys"):
        r = by.get(name)
        if not r:
            continue
        lines.append(
            f"{name}: mean LOCO acc={r['mean_accuracy']:.3f} "
            f"(Δ vs majority {r['mean_acc_minus_majority']:+.3f}; "
            f"locked video CRNN={v:.3f})."
        )
    w = by.get("waves")
    fx = by.get("full_phys")
    if w and fx and np.isfinite(w["mean_accuracy"]) and np.isfinite(fx["mean_accuracy"]):
        d = fx["mean_accuracy"] - w["mean_accuracy"]
        if abs(d) < 0.02:
            lines.append("Adding tide/ξ to Hs/Tp barely changes LOCO accuracy (|Δ|<0.02).")
        elif d > 0:
            lines.append(f"full_phys beats waves-only by {d:+.3f} mean LOCO accuracy.")
        else:
            lines.append(f"full_phys is worse than waves-only by {d:+.3f} (tide subset / leakage check).")
    lines.append(
        "If physics-only LOCO is near the video CRNN mean, domain shift is partly "
        "environmental prior shift; if it is near majority baselines only, video "
        "geometry still dominates."
    )
    return lines


def _report(path: Path, summary: dict) -> None:
    lines = [
        "# Physics-only LOCO (innovation)",
        "",
        summary["statement"],
        "",
        f"**Best feature set: `{summary['best_feature_set']}`** "
        f"(mean accuracy {summary['best_mean_accuracy']:.3f}).",
        "",
        "Locked video CRNN LOCO mean remains **54.21%**.",
        "",
        "| Feature set | Subset | n | Mean acc | Mean bal.acc | Mean Δ vs majority |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in summary["results"]:
        lines.append(
            f"| {r['feature_set']} | {r['subset']} | {r['n_clips']} | "
            f"{r['mean_accuracy']:.3f} | {r['mean_balanced_accuracy']:.3f} | "
            f"{r['mean_acc_minus_majority']:+.3f} |"
        )
    lines += ["", "## Interpretation", ""]
    for s in summary["interpretation"]:
        lines.append(f"- {s}")
    best = next(r for r in summary["results"] if r["feature_set"] == summary["best_feature_set"])
    lines += ["", f"## Best set by camera (`{best['feature_set']}`)", "",
              "| Held out | n | Acc | Majority | Δ | Bal.acc |",
              "|---|---:|---:|---:|---:|---:|"]
    for c in best["cameras"]:
        lines.append(
            f"| {c['held_out']} | {c['n_valid']} | {c['accuracy']:.3f} | "
            f"{c['majority_baseline']:.3f} | {c['acc_minus_majority']:+.3f} | "
            f"{c['balanced_accuracy']:.3f} |"
        )
    lines += [
        "",
        "## Files",
        "",
        "- `outputs/innovation/i_phys_loco_summary.json`",
        "- `outputs/innovation/i_phys_loco_by_camera.csv`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
