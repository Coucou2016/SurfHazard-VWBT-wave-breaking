# I3 Iribarren ξ₀ physical audit

Offshore Iribarren number ξ₀ = tanβ / √(H₀/L₀) with H₀ = ERA5 Hs and L₀ = gTp²/(2π). Thresholds: Battjes 1974 (0.5/3.3) applied to **ξ₀, not ξ_b**. No shoaling.

- Labeled clips with Hs, Tp > 0: **9000** / 9000.
- Global tanβ maximizing kappa: **0.07** (kappa=0.198, balanced acc=0.465, acc=0.465).
- Pooled accuracy with **per-camera inverted** tanβ: acc=0.498, kappa=0.246, balanced acc=0.498.
- Wave steepness vs ordinal type (Spilling=0, Plunging=1, Surging=2): ρ=-0.320, p=0.0000.

## Inverted effective slope by camera

| Group | n | tanβ* | β (deg) | kappa | bal. acc | acc | ρ(ξ, type) |
|---|---:|---:|---:|---:|---:|---:|---:|
| currituck | 1289 | 0.065 | 3.72 | 0.279 | 0.478 | 0.564 | 0.394 |
| horace | 642 | 0.060 | 3.43 | 0.316 | 0.485 | 0.858 | 0.265 |
| huangcuo | 694 | 0.055 | 3.15 | 0.231 | 0.483 | 0.491 | 0.545 |
| jennette | 710 | 0.055 | 3.15 | 0.160 | 0.416 | 0.514 | 0.200 |
| oakisland | 2558 | 0.070 | 4.00 | 0.155 | 0.470 | 0.440 | 0.321 |
| tmmc | 466 | 0.075 | 4.29 | 0.012 | 0.500 | 0.013 | 0.179 |
| xishawan | 2641 | 0.080 | 4.57 | 0.301 | 0.559 | 0.516 | 0.134 |

Inverted tanβ* is **0.055–0.080**, inside the Duck FRF foreshore band (~0.05–0.12). The three-class rule does not fail because the inverted slopes are absurd.

## Confusion (pooled, camera-specific β; rows=true Spilling/Plunging/Surging)

`[[1942, 1058, 0], [464, 2536, 0], [1760, 1240, 0]]`

**No clip is classified as Surging.** At camera-specific β*, ξ₀ median ≈ 0.47, p95 ≈ 0.82, **max = 1.07**. Battjes surging (ξ ≥ 3.3) is never reached; ξ ≥ 2.0 is also never reached. Point Reyes (`tmmc`) is **460/466 Surging** in VWBT, yet all 466 have ξ₀ < 1.1. VWBT “Surging” is therefore **not** Iribarren surging — it is a visual/label class under moderate offshore steepness. Wave steepness vs ordinal type is still physically signed (ρ = −0.32): steeper waves → more Spilling.

## Files

- `outputs/innovation/i3_beta_sweep_global.csv`
- `outputs/innovation/i3_camera_inverted_slope.csv`
- `outputs/innovation/i3_clip_iribarren.csv`
- `outputs/figures/fig_i3_iribarren.png`
