# I2 cluster-aware significance

Clip-level tests treat each VWBT clip as independent; many clips share a `camera` and calendar day. This report adds camera-day cluster bootstrap, day-aggregated Spearman, MixedLM (camera random intercept) when available, and per-camera low−high ΔBHI.

## Clip-level (baseline)
- n_US = 5652
- mean BHI low/high = 1.180 / 0.940
- Δ = 0.240
- Mann–Whitney p = 9.001e-51
- Spearman ρ(BHI, η) = -0.0826 (p=4.956e-10)

## Camera-day cluster bootstrap (low−high ΔBHI)
- n camera-days = 262
- observed Δ = 0.240
- bootstrap mean Δ = 0.240
- 95% CI = [0.111, 0.369]
- bootstrap two-sided p vs 0 ≈ 0
- fraction(Δ>0) = 1.0000

## Day-aggregated Spearman (mean BHI vs mean η per camera-day)
- n camera-days = 351
- ρ = -0.0422 (p=0.4311)

## Mixed effects / fallback
- method = `MixedLM_camera_random_intercept`
```json
{
  "method": "MixedLM_camera_random_intercept",
  "n": 5652,
  "n_cameras": 7,
  "params": {
    "Intercept": -0.10779213423679423,
    "C(eta_tercile, Treatment(reference='high'))[T.low]": 0.2294941891526395,
    "C(eta_tercile, Treatment(reference='high'))[T.mid]": 0.09353340952849033,
    "Group Var": 0.0
  },
  "pvalues": {
    "Intercept": 0.9999993479732636,
    "C(eta_tercile, Treatment(reference='high'))[T.low]": 1.179472658919642e-37,
    "C(eta_tercile, Treatment(reference='high'))[T.mid]": 1.6372637458754075e-07,
    "Group Var": NaN
  },
  "converged": true,
  "note": "Coefficient C(eta_tercile)[T.low] is low-minus-high contrast vs reference high."
}
```

## Per-camera low−high ΔBHI
- currituck_hampton_inn: Δ=0.038 (n_low=430, n_high=430, MW p=2.33e-05)
- horace_caldwell: Δ=0.120 (n_low=214, n_high=202, MW p=0.01792)
- jennette_north: Δ=0.053 (n_low=68, n_high=87, MW p=0.3253)
- jennette_south: Δ=0.261 (n_low=170, n_high=149, MW p=6.933e-06)
- oakisland_east: Δ=0.452 (n_low=520, n_high=405, MW p=4.495e-40)
- oakisland_west: Δ=0.193 (n_low=330, n_high=442, MW p=1.668e-18)
- tmmc_prls: Δ=0.348 (n_low=156, n_high=154, MW p=3.491e-15)

## Interpretation notes
- If cluster bootstrap CI excludes 0 and MixedLM low-vs-high remains significant, the tide organization claim is robust to camera/day dependence.
- Locked numbers (BHI mean 1.1401, WebCOOS 0.52, etc.) are unchanged.

Artifacts: `outputs\innovation\i2_cluster_significance.json`, `outputs\innovation\i2_cluster_significance.md`.
