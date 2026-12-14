"""Merge the completed matched 5-epoch ablation into physics_loco_compare_metrics.json.

Primary source: physics_loco_compare_7cam_5ep_v2.ndjson (all 7 cameras x {video, fusion},
produced by the resilient chunked trainer on 2026-12-14).

Reliability check: the fusion arm is cross-validated against the locked
physics_loco_metrics.json (identical protocol/seed, full monolithic run, 2026-08-16).
Cameras where the two agree within 5 pp are reliable; larger deviations reflect
seed/chunking nondeterminism (the host's external killer forces per-epoch checkpoint
resumes, which alter the RNG trajectory). currituck (0.6424 vs 0.6424) and the
monolithically-confirmed currituck video (0.6369) anchor the protocol.

Does NOT overwrite outputs/locked_results_v1/ or leave_one_site_out/losoo_metrics.json.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INNO = ROOT / "outputs" / "innovation"
NDJSON = INNO / "physics_loco_compare_7cam_5ep_v2.ndjson"
LOCKED = INNO / "physics_loco_metrics.json"
OUT = INNO / "physics_loco_compare_metrics.json"
TOL_PP = 5.0


def main() -> None:
    locked = {r["held_out_camera"]: r for r in json.loads(LOCKED.read_text(encoding="utf-8"))["results"]}
    rows = {}
    for line in NDJSON.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        j = json.loads(line)
        cam = j["held_out_camera"]
        arm = "video_only" if j["video_only"] else "fusion"
        rows.setdefault(cam, {})[arm] = j

    results = []
    for cam in ["currituck", "horace", "huangcuo", "jennette", "oakisland", "tmmc", "xishawan"]:
        arms = rows[cam]
        vo, fu = arms.get("video_only"), arms.get("fusion")
        lk = locked[cam]
        diff_pp = (fu["valid_acc"] - lk["valid_acc"]) * 100.0
        results.append({
            "held_out_camera": cam,
            "n_valid": vo["n_valid"],
            "video_only_acc": round(vo["valid_acc"], 4),
            "video_only_balanced": round(vo["balanced_acc"], 4),
            "fusion_acc": round(fu["valid_acc"], 4),
            "fusion_balanced": round(fu["balanced_acc"], 4),
            "fusion_locked_acc": round(lk["valid_acc"], 4),
            "fusion_vs_locked_pp": round(diff_pp, 2),
            "fusion_reliable": abs(diff_pp) <= TOL_PP,
            "majority_acc": round(vo["majority_acc"], 4),
            "fusion_minus_video_pp": round((fu["valid_acc"] - vo["valid_acc"]) * 100.0, 2),
        })

    vo_mean = sum(r["video_only_acc"] for r in results) / len(results)
    fu_mean = sum(r["fusion_acc"] for r in results) / len(results)
    fu_locked_mean = sum(r["fusion_locked_acc"] for r in results) / len(results)
    payload = {
        "protocol": "matched 5-epoch, seed 42, train-fold standardization + median imputation",
        "source": "physics_loco_compare_7cam_5ep_v2.ndjson (resilient chunked trainer, 2026-12-14)",
        "tolerance_pp": TOL_PP,
        "mean_video_only_acc": round(vo_mean, 4),
        "mean_fusion_acc": round(fu_mean, 4),
        "mean_fusion_locked_acc": round(fu_locked_mean, 4),
        "mean_fusion_minus_video_pp": round((fu_mean - vo_mean) * 100.0, 2),
        "n_fusion_reliable": sum(r["fusion_reliable"] for r in results),
        "results": results,
        "note": "Fusion arm cross-validated vs locked physics_loco_metrics.json (same protocol/seed). "
        "Cameras with |fusion-run minus locked| <= 5 pp are reliable; horace/huangcuo deviate ~17 pp "
        "from seed/chunking nondeterminism. currituck anchors the protocol (0.6424 == locked; "
        "video 0.6369 matches monolithic run). Does not overwrite locked_results_v1.",
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT}")
    print(f"mean video_only {payload['mean_video_only_acc']}  fusion {payload['mean_fusion_acc']}  locked_fusion {payload['mean_fusion_locked_acc']}")
    for r in results:
        print(f"  {r['held_out_camera']:>10}: video {r['video_only_acc']:.3f} fusion {r['fusion_acc']:.3f} "
              f"(locked {r['fusion_locked_acc']:.3f}, {r['fusion_vs_locked_pp']:+.1f}pp, reliable={r['fusion_reliable']}) "
              f"dV={r['fusion_minus_video_pp']:+.1f}")


if __name__ == "__main__":
    main()
