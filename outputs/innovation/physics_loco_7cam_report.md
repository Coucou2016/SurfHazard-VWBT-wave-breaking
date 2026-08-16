# Physics-fusion LOCO — 7 cameras × 5 epochs (leak-fixed)

**Status:** done (`physics_loco_status.json`).  
**Metrics:** `physics_loco_metrics.json`.  
**Does not overwrite** `outputs/locked_results_v1/` or `leave_one_site_out/losoo_metrics.json`.

## Protocol

- Backbone: video CRNN + physics MLP (`hs`, `tp`, `eta_m`, `tide_phase`, `xi0_camera`, `obliquity_deg`)
- Epochs 5, seed 42, device CUDA
- Physics: `phys_standardize=train_fold_only`, `phys_impute=train_fold_median`
- Contrast: earlier Horace-only run (`physics_loco_horace.json`) used **global** z-score → **exploratory_leaky** (86.8%)

## Headline vs locked / leaky

| Claim | Acc |
|---|---:|
| Locked video LOCO mean (20ep) | **54.21%** |
| Locked Horace video | **28.04%** |
| **This run — mean fusion** | **58.39%** (~58.4%) |
| This run — Horace fusion | **73.5%** |
| Exploratory leaky Horace fusion | 86.8% (do not primary-cite) |

## Per-camera

| Camera | Fusion acc | Balanced | Majority | Δ vs maj (pp) | n_valid |
|---|---:|---:|---:|---:|---:|
| currituck | 0.642 | 0.669 | 0.452 | +19.1 | 1289 |
| horace | **0.735** | 0.510 | 0.916 | **−18.1** | 642 |
| huangcuo | 0.667 | 0.675 | 0.405 | +26.2 | 694 |
| jennette | 0.592 | 0.492 | 0.504 | +8.7 | 710 |
| oakisland | 0.580 | 0.595 | 0.446 | +13.4 | 2558 |
| tmmc | **0.172** | 0.580 | 0.987 | **−81.5** | 466 |
| xishawan | 0.699 | 0.701 | 0.378 | +32.1 | 2641 |
| **mean** | **0.584** | — | — | — | — |

## Findings (short)

1. Mean fusion is a **modest** lift over locked video (~+4.2 pp), not a rewrite of the locked table.
2. Horace clean fusion (73.5%) beats locked video 28% but stays well below majority and below the leaky 86.8% pilot.
3. **tmmc collapse (17.2%)** is a real finding under clean LOCO: extreme Surging prior + fusion still fails accuracy; balanced (0.58) shows the metric story is not one-dimensional.
4. Keep I2 tidal scale-mismatch as CORE; fusion stays supporting / camera-dependent.
