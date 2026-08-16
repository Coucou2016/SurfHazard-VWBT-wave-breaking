"""Stage 1: WebCOOS window-level validation."""
import csv, json, numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
import warnings; warnings.filterwarnings('ignore')

out_dir = Path("outputs/validation/webcoos/window_level")
out_dir.mkdir(parents=True, exist_ok=True)

rip_records = list(csv.DictReader(open("data/webcoos/currituck_rip_detection_full.csv", encoding="utf-8")))
rip_times = []
for r in rip_records:
    ts = r["timestamp_utc"]
    if ts and len(ts) >= 14:
        try:
            rip_times.append(datetime.strptime(ts[:14], "%Y%m%d%H%M%S"))
        except: pass
print(f"Rip records parsed: {len(rip_times)}")

bhi_rows = []
with open("outputs/bhi/bhi_features.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if "currituck" in r.get("camera", "").lower():
            bhi_rows.append(r)

vwbt_clips = []
for r in bhi_rows:
    ts_str = r["clip_id"].split("-")[-1]
    if ts_str.endswith("Z") and len(ts_str) == 15:
        try:
            vwbt_clips.append({
                "dt": datetime.strptime(ts_str[:14], "%Y%m%d%H%M%S"),
                "bhi": float(r["bhi"]), "vrcpi": float(r.get("vrcpi", 0)),
                "cv_y": float(r.get("cv_y", 0)), "g_gap": float(r.get("g_gap", 0)),
                "o_offshore": float(r.get("o_offshore", 0)),
                "wave_height": float(r.get("wave_height", 0)),
                "wave_period": float(r.get("wave_period", 0)),
            })
        except: pass
print(f"VWBT clips parsed: {len(vwbt_clips)}")

W = 30  # 30-minute windows
t0 = min(min(c["dt"] for c in vwbt_clips), min(rip_times))
t0 = t0.replace(minute=(t0.minute // W) * W, second=0, microsecond=0)
t1 = max(max(c["dt"] for c in vwbt_clips), max(rip_times))

windows = []
t = t0
while t < t1:
    tn = t + timedelta(minutes=W)
    n_rips = sum(1 for rt in rip_times if t <= rt < tn)
    clips_w = [c for c in vwbt_clips if t <= c["dt"] < tn]
    if clips_w:
        windows.append({
            "window_start": t.isoformat(), "window_end": tn.isoformat(),
            "n_rip_detections": n_rips, "rip_detected": 1 if n_rips > 0 else 0,
            "n_vwbt_clips": len(clips_w),
            "bhi_mean": round(float(np.mean([c["bhi"] for c in clips_w])), 4),
            "vrcpi_mean": round(float(np.mean([c["vrcpi"] for c in clips_w])), 4),
            "cv_y_mean": round(float(np.mean([c["cv_y"] for c in clips_w])), 4),
            "g_gap_mean": round(float(np.mean([c["g_gap"] for c in clips_w])), 4),
            "wave_height_mean": round(float(np.mean([c["wave_height"] for c in clips_w])), 3),
            "wave_period_mean": round(float(np.mean([c["wave_period"] for c in clips_w])), 2),
        })
    t = tn

valid = [w for w in windows if w["bhi_mean"] is not None and w["wave_height_mean"] is not None]
print(f"\nWindows: {len(windows)} total, {len(valid)} with complete data")
print(f"Rip-positive: {sum(1 for w in valid if w['rip_detected'])}/{len(valid)} ({100*sum(1 for w in valid if w['rip_detected'])/len(valid):.1f}%)")

if len(valid) >= 30:
    y = np.array([w["rip_detected"] for w in valid])
    X_bhi = np.array([w["bhi_mean"] for w in valid]).reshape(-1, 1)
    X_env = np.column_stack([[w["wave_height_mean"] for w in valid],
                              [w["wave_period_mean"] for w in valid]])
    X_full = np.column_stack([[w["bhi_mean"] for w in valid],
                               [w["wave_height_mean"] for w in valid],
                               [w["wave_period_mean"] for w in valid]])

    results = {}
    for name, X in [("BHI_only", X_bhi), ("Environment_only", X_env), ("BHI_Hs_Tp", X_full)]:
        lr = LogisticRegression(penalty=None, max_iter=1000)
        try:
            cv = StratifiedKFold(n_splits=min(5, min(np.bincount(y))), shuffle=True, random_state=42)
            yp = cross_val_predict(lr, X, y, cv=cv, method="predict_proba")[:, 1]
        except:
            lr_now = LogisticRegression(penalty=None, max_iter=1000)
            lr_now.fit(X, y); yp = lr_now.predict_proba(X)[:, 1]

        auroc = roc_auc_score(y, yp) if len(set(y)) >= 2 else float('nan')
        auprc = average_precision_score(y, yp)
        brier = brier_score_loss(y, yp)
        y_pred = (yp > 0.5).astype(int)
        tp = sum((y == 1) & (y_pred == 1)); fp = sum((y == 0) & (y_pred == 1)); fn = sum((y == 1) & (y_pred == 0))
        p = tp/(tp+fp) if (tp+fp)>0 else 0; r = tp/(tp+fn) if (tp+fn)>0 else 0
        f2 = 5*p*r/(4*p+r) if (p+r)>0 else 0; fnr = fn/(tp+fn) if (tp+fn)>0 else 0

        results[name] = {"auroc": round(auroc,4), "auprc": round(auprc,4),
                         "brier": round(brier,4), "f2": round(f2,4),
                         "recall": round(r,4), "false_negative_rate": round(fnr,4)}
        print(f"  {name}: AUROC={auroc:.4f} AUPRC={auprc:.4f} F2={f2:.4f} FNR={fnr:.4f}")

    lr_full_model = LogisticRegression(penalty=None, max_iter=1000)
    lr_full_model.fit(X_full, y)
    out_data = {
        "window_size_minutes": W, "n_windows": len(valid),
        "rip_prevalence": round(float(np.mean(y)), 4),
        "models": results,
        "coefficients": dict(zip(["BHI","Hs","Tp"], [round(float(c),6) for c in lr_full_model.coef_[0]])),
        "note": "LOCKED window-level (30-min) WebCOOS validation. Same camera (Currituck).",
    }
    json.dump(out_data, (out_dir / "window_validation_results.json").open("w"), indent=2)
    with (out_dir / "currituck_window_features.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(valid[0].keys())); w.writeheader(); w.writerows(valid)
    print(f"\nSaved: {out_dir}/")
else:
    print(f"ERROR: Need >=30 windows, got {len(valid)}")

print("=== STAGE 1 DONE ===")
