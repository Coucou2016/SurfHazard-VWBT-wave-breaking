"""Cluster-aware significance for I2 BHI vs tide (camera/day dependence).

Naive clip-level Mann-Whitney / Spearman treat clips as independent; many clips
share a camera and calendar day. This script reports:

1) Clip-level baselines (replication of i2_tidal report).
2) Cluster bootstrap of (mean_BHI_low - mean_BHI_high) resampling camera-days.
3) Mixed-effects OLS: BHI ~ C(eta_tercile) with camera random intercept
   (statsmodels MixedLM when available; else camera-day aggregated OLS).
4) Day-aggregated Spearmans (one mean BHI / mean eta per camera-day).

Does NOT overwrite locked_results_v1.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
IN_CSV = ROOT / "outputs/innovation/i2_clips_with_tide.csv"
OUT_JSON = ROOT / "outputs/innovation/i2_cluster_significance.json"
OUT_MD = ROOT / "outputs/innovation/i2_cluster_significance.md"
N_BOOT = 5000
RNG = np.random.default_rng(42)


def _camera_day(df: pd.DataFrame) -> pd.Series:
    dt = pd.to_datetime(df["dt"], utc=True, errors="coerce")
    return df["camera"].astype(str) + "|" + dt.dt.strftime("%Y-%m-%d")


def clip_level(df: pd.DataFrame) -> dict:
    us = df[df["us_tide"] == 1].copy()
    low = us.loc[us["eta_tercile"] == "low", "bhi"].astype(float)
    high = us.loc[us["eta_tercile"] == "high", "bhi"].astype(float)
    mw = stats.mannwhitneyu(low, high, alternative="two-sided")
    spear = stats.spearmanr(us["bhi"].astype(float), us["eta_m"].astype(float))
    return {
        "n_us": int(len(us)),
        "mean_bhi_low": float(low.mean()),
        "mean_bhi_high": float(high.mean()),
        "delta_low_minus_high": float(low.mean() - high.mean()),
        "mannwhitney_p": float(mw.pvalue),
        "spearman_rho": float(spear.correlation),
        "spearman_p": float(spear.pvalue),
    }


def cluster_bootstrap_delta(df: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    """Resample camera-day clusters with replacement; recompute low-high delta."""
    us = df[df["us_tide"] == 1].copy()
    us["camera_day"] = _camera_day(us)
    us = us[us["eta_tercile"].isin(["low", "high"])].copy()
    g = (
        us.groupby(["camera_day", "eta_tercile"])["bhi"]
        .agg(["sum", "count"])
        .unstack(fill_value=0.0)
    )
    # Ensure both terciles exist as columns
    for terc in ("low", "high"):
        if ("sum", terc) not in g.columns:
            g[("sum", terc)] = 0.0
        if ("count", terc) not in g.columns:
            g[("count", terc)] = 0.0
    sl = g[("sum", "low")].to_numpy(dtype=float)
    cl = g[("count", "low")].to_numpy(dtype=float)
    sh = g[("sum", "high")].to_numpy(dtype=float)
    ch = g[("count", "high")].to_numpy(dtype=float)
    n = len(g)
    deltas = np.empty(n_boot, dtype=float)
    keep = 0
    for _ in range(n_boot):
        draw = RNG.integers(0, n, size=n)
        cl_c = cl[draw].sum()
        ch_c = ch[draw].sum()
        if cl_c == 0 or ch_c == 0:
            continue
        deltas[keep] = sl[draw].sum() / cl_c - sh[draw].sum() / ch_c
        keep += 1
    deltas = deltas[:keep]
    obs_low = us.loc[us["eta_tercile"] == "low", "bhi"].mean()
    obs_high = us.loc[us["eta_tercile"] == "high", "bhi"].mean()
    obs = float(obs_low - obs_high)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_boot = float(2 * min(np.mean(deltas <= 0), np.mean(deltas >= 0)))
    p_boot = min(p_boot, 1.0)
    return {
        "n_camera_days": int(n),
        "n_boot": int(keep),
        "observed_delta": obs,
        "boot_mean_delta": float(deltas.mean()),
        "boot_ci95": [float(lo), float(hi)],
        "boot_p_two_sided_vs_0": p_boot,
        "fraction_delta_gt_0": float(np.mean(deltas > 0)),
    }


def day_aggregated_spearman(df: pd.DataFrame) -> dict:
    us = df[df["us_tide"] == 1].copy()
    us["camera_day"] = _camera_day(us)
    g = (
        us.groupby("camera_day", as_index=False)
        .agg(bhi=("bhi", "mean"), eta_m=("eta_m", "mean"), n=("bhi", "size"))
    )
    spear = stats.spearmanr(g["bhi"], g["eta_m"])
    return {
        "n_camera_days": int(len(g)),
        "mean_clips_per_day": float(g["n"].mean()),
        "spearman_rho": float(spear.correlation),
        "spearman_p": float(spear.pvalue),
    }


def mixedlm_or_fallback(df: pd.DataFrame) -> dict:
    us = df[df["us_tide"] == 1].copy()
    us = us[us["eta_tercile"].isin(["low", "mid", "high"])].copy()
    us["camera_day"] = _camera_day(us)
    try:
        import statsmodels.formula.api as smf

        model = smf.mixedlm(
            "bhi ~ C(eta_tercile, Treatment(reference='high'))",
            data=us,
            groups=us["camera"],
        )
        fit = model.fit(reml=True, method="lbfgs")
        params = {k: float(v) for k, v in fit.params.items()}
        pvals = {k: float(v) for k, v in fit.pvalues.items()}
        return {
            "method": "MixedLM_camera_random_intercept",
            "n": int(len(us)),
            "n_cameras": int(us["camera"].nunique()),
            "params": params,
            "pvalues": pvals,
            "converged": bool(fit.converged),
            "note": (
                "Coefficient C(eta_tercile)[T.low] is low-minus-high contrast "
                "vs reference high."
            ),
        }
    except Exception as exc:  # noqa: BLE001
        g = (
            us.groupby(["camera", "camera_day", "eta_tercile"], as_index=False)
            .agg(bhi=("bhi", "mean"))
        )
        low = g.loc[g["eta_tercile"] == "low", "bhi"]
        high = g.loc[g["eta_tercile"] == "high", "bhi"]
        mw = stats.mannwhitneyu(low, high, alternative="two-sided")
        return {
            "method": "fallback_camera_day_mean_mannwhitney",
            "error": str(exc),
            "n_camera_day_cells": int(len(g)),
            "mean_bhi_low": float(low.mean()),
            "mean_bhi_high": float(high.mean()),
            "delta": float(low.mean() - high.mean()),
            "mannwhitney_p": float(mw.pvalue),
        }


def camera_stratified_delta(df: pd.DataFrame) -> dict:
    us = df[df["us_tide"] == 1].copy()
    rows = []
    for cam, sub in us.groupby("camera"):
        low = sub.loc[sub["eta_tercile"] == "low", "bhi"]
        high = sub.loc[sub["eta_tercile"] == "high", "bhi"]
        if len(low) < 5 or len(high) < 5:
            continue
        rows.append(
            {
                "camera": cam,
                "n_low": int(len(low)),
                "n_high": int(len(high)),
                "delta": float(low.mean() - high.mean()),
                "mannwhitney_p": float(
                    stats.mannwhitneyu(low, high, alternative="two-sided").pvalue
                ),
            }
        )
    return {"per_camera": rows, "n_cameras_tested": len(rows)}


def main() -> None:
    df = pd.read_csv(IN_CSV)
    out = {
        "clip_level": clip_level(df),
        "cluster_bootstrap_camera_day": cluster_bootstrap_delta(df),
        "day_aggregated_spearman": day_aggregated_spearman(df),
        "mixed_effects": mixedlm_or_fallback(df),
        "camera_stratified": camera_stratified_delta(df),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = [
        "# I2 cluster-aware significance",
        "",
        "Clip-level tests treat each VWBT clip as independent; many clips share a "
        "`camera` and calendar day. This report adds camera-day cluster bootstrap, "
        "day-aggregated Spearman, MixedLM (camera random intercept) when available, "
        "and per-camera low−high ΔBHI.",
        "",
        "## Clip-level (baseline)",
        f"- n_US = {out['clip_level']['n_us']}",
        f"- mean BHI low/high = {out['clip_level']['mean_bhi_low']:.3f} / "
        f"{out['clip_level']['mean_bhi_high']:.3f}",
        f"- Δ = {out['clip_level']['delta_low_minus_high']:.3f}",
        f"- Mann–Whitney p = {out['clip_level']['mannwhitney_p']:.4g}",
        f"- Spearman ρ(BHI, η) = {out['clip_level']['spearman_rho']:.4f} "
        f"(p={out['clip_level']['spearman_p']:.4g})",
        "",
        "## Camera-day cluster bootstrap (low−high ΔBHI)",
        f"- n camera-days = {out['cluster_bootstrap_camera_day']['n_camera_days']}",
        f"- observed Δ = {out['cluster_bootstrap_camera_day']['observed_delta']:.3f}",
        f"- bootstrap mean Δ = {out['cluster_bootstrap_camera_day']['boot_mean_delta']:.3f}",
        f"- 95% CI = [{out['cluster_bootstrap_camera_day']['boot_ci95'][0]:.3f}, "
        f"{out['cluster_bootstrap_camera_day']['boot_ci95'][1]:.3f}]",
        f"- bootstrap two-sided p vs 0 ≈ "
        f"{out['cluster_bootstrap_camera_day']['boot_p_two_sided_vs_0']:.4g}",
        f"- fraction(Δ>0) = {out['cluster_bootstrap_camera_day']['fraction_delta_gt_0']:.4f}",
        "",
        "## Day-aggregated Spearman (mean BHI vs mean η per camera-day)",
        f"- n camera-days = {out['day_aggregated_spearman']['n_camera_days']}",
        f"- ρ = {out['day_aggregated_spearman']['spearman_rho']:.4f} "
        f"(p={out['day_aggregated_spearman']['spearman_p']:.4g})",
        "",
        "## Mixed effects / fallback",
        f"- method = `{out['mixed_effects']['method']}`",
        "```json",
        json.dumps(out["mixed_effects"], indent=2),
        "```",
        "",
        "## Per-camera low−high ΔBHI",
    ]
    for row in out["camera_stratified"]["per_camera"]:
        lines.append(
            f"- {row['camera']}: Δ={row['delta']:.3f} "
            f"(n_low={row['n_low']}, n_high={row['n_high']}, "
            f"MW p={row['mannwhitney_p']:.4g})"
        )
    lines.extend(
        [
            "",
            "## Interpretation notes",
            "- If cluster bootstrap CI excludes 0 and MixedLM low-vs-high remains "
            "significant, the tide organization claim is robust to camera/day dependence.",
            "- Locked numbers (BHI mean 1.1401, WebCOOS 0.52, etc.) are unchanged.",
            "",
            f"Artifacts: `{OUT_JSON.relative_to(ROOT)}`, `{OUT_MD.relative_to(ROOT)}`.",
        ]
    )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")
    print(json.dumps(out["clip_level"], indent=2))
    print(json.dumps(out["cluster_bootstrap_camera_day"], indent=2))
    print(json.dumps(out["day_aggregated_spearman"], indent=2))
    print(json.dumps(out["mixed_effects"], indent=2)[:1500])


if __name__ == "__main__":
    main()
