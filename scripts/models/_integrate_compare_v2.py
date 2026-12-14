"""Integrate the clean matched 5-epoch video-only vs fusion ablation.

Reads the per-arm records from physics_loco_compare_7cam_5ep_v2.ndjson (one clean,
deterministic, seed-42 run produced by the resilient epoch-checkpointed runner),
writes the summary CSV, cross-validates against the interrupted run, and prints the
values needed for manuscript Table 4.

Does not modify locked_results_v1 / losoo_metrics.json. Run with vwbt-case python.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(r"I:\Projects\20260522-Video-dataset-wave-breaking")
INNOV = ROOT / "outputs" / "innovation"
NDJSON_IN = INNOV / "physics_loco_compare_7cam_5ep_v2.ndjson"
JSON_OUT = INNOV / "physics_loco_compare_metrics.json"
CSV_OUT = INNOV / "physics_loco_compare_7cam_5ep_summary.csv"

# Cross-check values parsed from the interrupted run log (physics_loco_compare_7cam_5ep.log).
# NOTE: that run was killed mid-flight by a connection error, so only currituck (which
# reproduced bit-exactly) is a reliable cross-check; horace/huangcuo differ because the
# interrupted run's RNG/training was truncated. The clean run here is authoritative.
OLD = {
    ("currituck", "video"): 0.6369, ("currituck", "fusion"): 0.6905,
    ("horace", "video"): 0.4003, ("horace", "fusion"): 0.8178,
}

CAM_ORDER = ["currituck", "horace", "huangcuo", "jennette", "oakisland", "tmmc", "xishawan"]


def main() -> None:
    results = [json.loads(l) for l in NDJSON_IN.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(results) != 14:
        raise SystemExit(f"Expected 14 result rows (7 cams x 2 arms), got {len(results)}")

    by_cam: dict[str, dict] = {}
    for r in results:
        cam = r["held_out_camera"]
        slot = by_cam.setdefault(cam, {"majority": r["majority_acc"], "n": r["n_valid"],
                                       "majority_class": r.get("majority_class")})
        arm = "video" if r.get("video_only") else "fusion"
        slot[arm + "_acc"] = r["valid_acc"]
        slot[arm + "_bal"] = r["balanced_acc"]

    rows = []
    vid_accs, fus_accs = [], []
    for cam in CAM_ORDER:
        s = by_cam[cam]
        vid, fus = s["video_acc"], s["fusion_acc"]
        vid_accs.append(vid)
        fus_accs.append(fus)
        rows.append({
            "camera": cam,
            "n": s["n"],
            "video_only_acc": round(vid, 4),
            "fusion_acc": round(fus, 4),
            "fusion_balanced": round(s["fusion_bal"], 4),
            "fusion_minus_video_pp": round((fus - vid) * 100, 1),
            "majority": round(s["majority"], 3),
            "majority_class": s["majority_class"],
        })

    mean_vid = sum(vid_accs) / len(vid_accs)
    mean_fus = sum(fus_accs) / len(fus_accs)

    with CSV_OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
        w.writerow({"camera": "MEAN", "n": "", "video_only_acc": round(mean_vid, 4),
                    "fusion_acc": round(mean_fus, 4), "fusion_balanced": "",
                    "fusion_minus_video_pp": round((mean_fus - mean_vid) * 100, 1),
                    "majority": "", "majority_class": ""})

    # Consolidated JSON (for the Fig. 6 plotting script, which reads "results")
    payload = {
        "device": "cuda", "epochs": 5, "seed": 42,
        "phys_standardize": "train_fold_only", "phys_impute": "train_fold_median",
        "mean_video_only_acc": mean_vid, "mean_fusion_acc": mean_fus,
        "locked_video_loco_mean_20epoch": 0.5421, "locked_horace_20epoch": 0.2804,
        "results": results,
        "note": "Single clean deterministic run (resilient epoch-checkpointed runner, seed 42). "
                "currituck video_only reproduced 0.6369 across three independent processes.",
    }
    JSON_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== Cross-validation vs interrupted run ===")
    for (cam, arm), oldv in OLD.items():
        newv = by_cam[cam][arm + "_acc"]
        flag = "OK(bit-exact)" if abs(newv - oldv) < 1e-4 else ("close" if abs(newv - oldv) < 0.03 else "DIFFERS")
        print(f"  {cam:10s} {arm:6s} interrupted={oldv:.4f} clean={newv:.4f}  [{flag}]")

    print("\n=== Table 4 values (matched 5-epoch) ===")
    for r in rows:
        print(f"  {r['camera']:10s} video={r['video_only_acc']:.3f} fusion={r['fusion_acc']:.3f} "
              f"bal={r['fusion_balanced']:.3f} d={r['fusion_minus_video_pp']:+.1f}pp maj={r['majority']:.3f}")
    print(f"\n  MEAN video-only = {mean_vid:.4f}  ({mean_vid*100:.2f}%)")
    print(f"  MEAN fusion     = {mean_fus:.4f}  ({mean_fus*100:.2f}%)")
    print(f"  Fusion - video  = {(mean_fus-mean_vid)*100:+.2f} pp")
    print(f"\nWrote {CSV_OUT}")
    print(f"Wrote {JSON_OUT}")


if __name__ == "__main__":
    main()
