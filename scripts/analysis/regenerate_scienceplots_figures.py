"""Regenerate paper/innovation figures with SciencePlots from EXISTING CSVs/JSON.

Plot-only paths: does not retrain models or overwrite locked_results_v1 /
leave_one_site_out/losoo_metrics.json. Innovation CSVs are read, not rewritten
when --plot-only is set (default).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from innovation_common import (  # noqa: E402
    TYPES,
    XI_BATTJES,
    fnum,
    iribarren_xi0,
    read_csv,
    root,
    xi_to_type,
)
from plot_style import use_science_style, style_info_markdown  # noqa: E402


def _plot_i1(fig_dir: Path) -> None:
    import i1_domain_shift_qa as i1

    cam_rows = read_csv(root() / "outputs/innovation/i1_camera_panel.csv")
    for c in cam_rows:
        for k, v in list(c.items()):
            if k in {"group", "majority_class"}:
                continue
            try:
                c[k] = float(v) if v not in ("", None) else float("nan")
            except (TypeError, ValueError):
                pass
    i1._plot(fig_dir / "fig_i1_domain_shift.png", cam_rows, [])


def _plot_i2(fig_dir: Path) -> None:
    import i2_tidal_modulation as i2

    r = root()
    summary = json.loads((r / "outputs/innovation/i2_tidal_summary.json").read_text(encoding="utf-8"))
    us = []
    for row in read_csv(r / "outputs/innovation/i2_clips_with_tide.csv"):
        if int(float(row.get("us_tide") or 0)) != 1:
            continue
        row["bhi"] = fnum(row.get("bhi"))
        us.append(row)
    cur = read_csv(r / "outputs/innovation/i2_currituck_clips_labeled.csv")
    det_ok = read_csv(r / "outputs/innovation/i2_rip_detections_with_tide.csv")
    i2._plot(fig_dir / "fig_i2_tidal_modulation.png", us, cur, det_ok, summary)


def _plot_i3(fig_dir: Path) -> None:
    import i3_iribarren_audit as i3

    r = root()
    sweep = read_csv(r / "outputs/innovation/i3_beta_sweep_global.csv")
    for d in sweep:
        for k in d:
            if k == "tan_beta" or k.startswith("kappa") or k.startswith("balacc") or k.startswith("acc") or k == "n":
                d[k] = fnum(d[k]) if k != "n" else int(float(d[k]))
    cam_inv = read_csv(r / "outputs/innovation/i3_camera_inverted_slope.csv")
    for d in cam_inv:
        d["tan_beta_star"] = fnum(d.get("tan_beta_star"))
    clips = read_csv(r / "outputs/innovation/i3_clip_iribarren.csv")
    labeled = []
    beta_by_g = {}
    for c in cam_inv:
        beta_by_g[c["group"]] = float(c["tan_beta_star"])
    for row in clips:
        bt = row.get("breaking_type", "")
        hs = fnum(row.get("hs"))
        tp = fnum(row.get("tp"))
        g = row.get("group") or ""
        if bt not in TYPES or not np.isfinite(hs) or not np.isfinite(tp) or hs <= 0 or tp <= 0:
            continue
        labeled.append({"breaking_type": bt, "hs": hs, "tp": tp, "group": g})
    best = max(sweep, key=lambda d: d["kappa_battjes"] if np.isfinite(d["kappa_battjes"]) else -1)
    i3._plot(fig_dir / "fig_i3_iribarren.png", sweep, cam_inv, labeled, beta_by_g, best)


def _plot_i4(fig_dir: Path) -> None:
    import i4_ripvis_stratified as i4

    r = root()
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
    strata = read_csv(r / "outputs/innovation/i4_strata.csv")
    for d in strata:
        for k, v in list(d.items()):
            if k == "stratum":
                continue
            d[k] = fnum(v) if v not in ("", None) else float("nan")
    sweep = None
    sweep_path = r / "outputs/innovation/i4_threshold_sweep.json"
    if sweep_path.exists():
        sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
    i4._plot(fig_dir / "fig_i4_geometry_audit.png", labeled, has, strata, sweep)


def _plot_paper(fig_dir: Path, figures: list[str]) -> None:
    import generate_paper_figures as gpf

    use_science_style()
    bhi = gpf.load_bhi(root() / "outputs/bhi/bhi_features.csv")
    for row in bhi:
        if not row.get("site"):
            row["site"] = gpf.infer_site(row.get("camera", ""))
    for fig_num in figures:
        print(f"Generating paper Figure {fig_num}...")
        if fig_num == "1":
            gpf.fig1_study_framework(fig_dir)
        elif fig_num == "2":
            gpf.fig2_breaking_phase_space(bhi, fig_dir)
        elif fig_num == "3":
            gpf.fig3_bhi_extraction(fig_dir)
        elif fig_num == "4":
            gpf.fig4_ripvis_spatial(fig_dir)
        elif fig_num == "6":
            gpf.fig6_risk_screening(bhi, fig_dir)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-paper", action="store_true")
    p.add_argument("--skip-innovation", action="store_true")
    p.add_argument("--skip-i5", action="store_true")
    p.add_argument("--skip-fig5", action="store_true")
    args = p.parse_args()

    r = root()
    fig_dir = r / "outputs/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    info = use_science_style(force=True)
    print("Style:", style_info_markdown())
    print("Info:", info)

    status: dict[str, str] = {}

    if not args.skip_innovation:
        for name, fn in [
            ("fig_i1_domain_shift", _plot_i1),
            ("fig_i2_tidal_modulation", _plot_i2),
            ("fig_i3_iribarren", _plot_i3),
            ("fig_i4_geometry_audit", _plot_i4),
        ]:
            try:
                print(f"\n=== {name} ===")
                fn(fig_dir)
                status[name] = "PASS"
            except Exception as e:
                status[name] = f"FAIL: {e}"
                print(status[name])

    if not args.skip_i5:
        try:
            print("\n=== fig_i5_physics_fusion ===")
            from plot_fig_i5_physics_fusion import plot_fig_i5

            plot_fig_i5(fig_dir=fig_dir)
            status["fig_i5_physics_fusion"] = "PASS"
        except Exception as e:
            status["fig_i5_physics_fusion"] = f"FAIL: {e}"
            print(status["fig_i5_physics_fusion"])

    if not args.skip_paper:
        try:
            print("\n=== paper figures 1-4,6 ===")
            _plot_paper(fig_dir, ["1", "2", "3", "4", "6"])
            for n in ["fig1_study_framework", "fig2_breaking_phase_space",
                      "fig3_bhi_extraction", "fig4_bhi_ripvis_spatial",
                      "fig6_risk_screening"]:
                png = fig_dir / f"{n}.png"
                status[n] = "PASS" if png.exists() else "FAIL: missing png"
        except Exception as e:
            status["paper_figures"] = f"FAIL: {e}"
            print(status["paper_figures"])

    if not args.skip_fig5:
        try:
            print("\n=== fig5_xbeach ===")
            # Apply style then exec script body carefully
            use_science_style()
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            # Prefer lightweight restyle of existing fig5 by re-running optimized script
            # only if NetCDF present; otherwise leave backup as-is.
            msg = _try_restyle_fig5(fig_dir)
            status["fig5_xbeach_real_data"] = msg
            print(msg)
        except Exception as e:
            status["fig5_xbeach_real_data"] = f"FAIL: {e}"
            print(status["fig5_xbeach_real_data"])

    print("\n=== STATUS ===")
    for k, v in status.items():
        print(f"  {k}: {v}")

    # Write machine-readable status for the report builder
    (r / "outputs/innovation/_figure_regen_status.json").write_text(
        json.dumps({"style": info, "status": status}, indent=2), encoding="utf-8"
    )


def _try_restyle_fig5(fig_dir: Path) -> str:
    """Re-run fig5_xbeach_optimized with SciencePlots (already patched in script)."""
    import subprocess

    base = root() / "outputs/simulation/currituck_real"
    if not (base / "median" / "xboutput.nc").exists():
        return "SKIP: NetCDF scenarios missing (left previous PNG; not restyled)"

    script = Path(__file__).resolve().parent / "fig5_xbeach_optimized.py"
    py = sys.executable
    proc = subprocess.run(
        [py, str(script)],
        cwd=str(root()),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return f"FAIL: fig5 exit {proc.returncode}: {proc.stderr[-500:]}"
    out = fig_dir / "fig5_xbeach_real_data.png"
    return "PASS" if out.exists() else "FAIL: png missing after fig5 run"


if __name__ == "__main__":
    main()
