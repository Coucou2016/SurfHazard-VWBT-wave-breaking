"""Join I1–I3 clip tables into a physics-fusion covariate file (one row / VWBT clip).

Used later for a physics-aware CRNN (video + Hs/Tp/tide/ξ). Does not train.
Does not overwrite outputs/locked_results_v1/.
"""
from __future__ import annotations

from pathlib import Path

from innovation_common import fnum, read_csv, root, write_csv, write_json


def _idx(path: Path, key: str) -> dict:
    if not path.exists():
        return {}
    return {row[key]: row for row in read_csv(path) if row.get(key)}


def main() -> None:
    r = root()
    out = r / "outputs/innovation"
    bhi = read_csv(r / "outputs/bhi/bhi_features.csv")
    tide = _idx(out / "i2_clips_with_tide.csv", "clip_id")
    xi = _idx(out / "i3_clip_iribarren.csv", "clip_id")
    qa = _idx(r / "outputs/audit/qa_metrics_9000.csv", "clip_id")
    meta = _idx(r / "data/vwbt/vwbt_master_metadata.csv", "clip_id")
    rows = []
    for row in bhi:
        cid = row["clip_id"]
        t, x, q, m = tide.get(cid, {}), xi.get(cid, {}), qa.get(cid, {}), meta.get(cid, {})
        rows.append({
            "clip_id": cid,
            "breaking_type": row.get("breaking_type") or m.get("breaking_type"),
            "camera": row.get("camera") or m.get("camera"),
            "group": t.get("group") or x.get("group"),
            "site": m.get("site"),
            "country": m.get("country"),
            "timestamp_utc": m.get("timestamp") or t.get("dt"),
            "bhi": fnum(row.get("bhi")),
            "cv_y": fnum(row.get("cv_y")),
            "g_gap": fnum(row.get("g_gap")),
            "o_offshore": fnum(row.get("o_offshore")),
            "hs": fnum(row.get("wave_height") or x.get("hs")),
            "tp": fnum(row.get("wave_period") or x.get("tp")),
            "wave_direction": fnum(x.get("wave_direction")),
            "wind_speed": fnum(x.get("wind_speed")),
            "obliquity_deg": fnum(x.get("obliquity_deg")),
            "xi0_camera": fnum(x.get("xi0_camera")),
            "tan_beta_used": fnum(x.get("tan_beta_used")),
            "us_tide": int(float(t.get("us_tide") or 0)),
            "eta_m": fnum(t.get("eta_m")),
            "tide_phase": fnum(t.get("tide_phase")),
            "phase_bin": t.get("phase_bin", ""),
            "eta_tercile": t.get("eta_tercile", ""),
            "sky_frac": fnum(q.get("sky_frac")),
            "foam_frac": fnum(q.get("foam_frac")),
            "blur_laplacian": fnum(q.get("blur_laplacian")),
            "quality_flag": q.get("quality_flag", ""),
        })
    write_csv(out / "clip_physics_covariates.csv", rows)
    n_us = sum(r["us_tide"] for r in rows)
    n_xi = sum(1 for r in rows if r["xi0_camera"] == r["xi0_camera"])  # not nan
    write_json(out / "clip_physics_covariates_manifest.json", {
        "n": len(rows),
        "n_with_us_tide": n_us,
        "n_with_xi0": n_xi,
        "purpose": "Covariate table for a future physics-fusion CRNN (not trained here).",
        "file": "outputs/innovation/clip_physics_covariates.csv",
    })
    print(f"covariates n={len(rows)} us_tide={n_us}")


if __name__ == "__main__":
    main()
