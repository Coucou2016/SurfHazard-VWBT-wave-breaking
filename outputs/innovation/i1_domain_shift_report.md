# I1 Cross-camera domain-shift audit

Leave-one-camera-out CRNN accuracy vs per-camera QA and geometry proxies.
Does **not** overwrite `outputs/locked_results_v1/` (mean **54.21%**, Horace **28.04%**).

- Clips: **9000**. Camera groups: **7**.
- Camera-level Spearman uses n=7; p-values are descriptive.

## Camera panel

| Group | n | LOCO % | Majority type | Majority baseline % | Δ vs majority (pp) | % OK | sky_frac | foam_frac |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| currituck | 1289 | 61.52 | Spilling | 45.2 | 16.4 | 93.7 | 0.0080 | 0.0602 |
| horace | 642 | 28.04 | Spilling | 91.6 | -63.6 | 99.2 | 0.0557 | 0.0733 |
| huangcuo | 694 | 55.04 | Plunging | 40.5 | 14.6 | 86.0 | 0.0009 | 0.0584 |
| jennette | 710 | 48.73 | Spilling | 50.4 | -1.7 | 82.7 | 0.0365 | 0.1228 |
| oakisland | 2558 | 54.61 | Plunging | 44.6 | 10.0 | 88.7 | 0.0263 | 0.0938 |
| tmmc | 466 | 76.82 | Surging | 98.7 | -21.9 | 100.0 | 0.0158 | 0.0345 |
| xishawan | 2641 | 54.68 | Surging | 37.8 | 16.9 | 92.4 | 0.0045 | 0.0514 |

## Horace vs imaging quality

Horace LOCO **28.04%** with QA pass **99.2%** (locked 99.2%). Majority class on Horace is **Spilling** (91.59%); accuracy − majority = **-63.55 pp**.

## Standardized OLS (n=7)

R² = 0.736. Coefficients (z-scored):
- `sky_frac_mean`: -0.448
- `foam_frac_mean`: +0.407
- `blur_laplacian_mean`: +0.165
- `pct_ok`: +0.240
Residuals (observed − predicted LOCO fraction):
- currituck: -0.104
- horace: -0.062
- huangcuo: -0.020
- jennette: +0.022
- oakisland: +0.066
- tmmc: +0.117
- xishawan: -0.019

## Spearman |ρ| vs LOCO (top)

- `brightness_mean_mean`: ρ=-0.964, p=0.000
- `v_mean_mean`: ρ=-0.929, p=0.003
- `glare_frac_mean`: ρ=-0.821, p=0.023
- `hs_mean`: ρ=0.821, p=0.023
- `foam_frac_mean`: ρ=-0.750, p=0.052
- `sky_frac_mean`: ρ=-0.679, p=0.094
- `frac_spilling`: ρ=-0.643, p=0.119
- `frac_surging`: ρ=0.536, p=0.215

## Interpretation

- Horace LOCO is **28.04%** with QA pass **99.2%**: unusable frames do not explain the failure.
- Horace is **91.6% Spilling**. Always predicting the held-out majority class would score 91.6%; the CRNN is **63.6 pp below** that. This is a visual domain shift, not a class-prior trick.
- tmmc LOCO **76.82%** looks strong vs 33% chance, but the camera is **98.7% Surging**, so 76.8% is still 22 pp below a majority classifier. Report both chance and majority baselines.
- Across n=7 cameras, mean brightness/V/glare track LOCO better than `pct_ok`. Horace vs rest: sky_frac AUROC 0.87 and blur_laplacian AUROC 0.88 (Horace is *sharper* and shows more sky) — geometry/exposure of the view, not motion blur.
- OLS n=7 is descriptive only (R²=0.74). Locked QA: overall 91.2% OK.

## Files

- `outputs/innovation/i1_camera_panel.csv`
- `outputs/innovation/i1_spearman_loco_vs_covariates.csv`
- `outputs/innovation/i1_ols_loco.json`
- `outputs/figures/fig_i1_domain_shift.png`
