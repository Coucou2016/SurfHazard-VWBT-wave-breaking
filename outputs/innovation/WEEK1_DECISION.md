# Innovation week-1 decision (2026-08-15)

Does **not** overwrite `outputs/locked_results_v1/`. Locked CRNN mean **54.21%**, Horace **28.04%**, WebCOOS AUROC **0.52**, RipVIS AUROC **0.41**, BHI mean **1.1401** remain the manuscript primary numbers. New analyses live in `outputs/innovation/` and `outputs/figures/fig_i*.png`.

**Go/no-go on I2: CORE.** Write the paper around tidal modulation + scale mismatch, with domain shift and Iribarren as supporting results. Do not wait for AUROC to improve.

## Headline numbers

| Claim | Number | n | Test |
|---|---|---:|---|
| US-camera BHI, low vs high water-level tercile | 1.180 vs 0.940 (Δ = +0.240) | 5,652 clips (1,888 / 1,869) | permutation p = 0.0005 (2,000); MW p ≈ 10⁻⁵⁰ |
| BHI at low-water vs high-water **phase** | 1.286 vs 0.938 | same US clips | descriptive |
| Currituck P(same-date rip) low / mid / high tide | 0.270 / 0.231 / 0.186 | 1,289 clips; pos = 116+99+80 = **295** (matches locked) | monotonic |
| Clip-level BHI AUROC (same-date) | **0.471** | 1,289 | near chance |
| Same AUROC inside low-tide tercile | 0.552 | 430 | still weak |
| Horace LOCO vs majority baseline | 28.04% vs 91.6% Spilling (−63.6 pp) | 642 | QA pass 99.2% |
| tmmc LOCO vs majority baseline | 76.82% vs 98.7% Surging (−21.9 pp) | 466 | |
| ξ₀ 3-class acc (camera-specific tanβ*) | 0.498; kappa 0.246 | 9,000 | **0 clips predicted Surging**; max ξ₀ = 1.07 |
| RipVIS has-rip column IoU / prec / rec | 0.355 / 0.433 / 0.740 | 89 videos | G_gap AUROC 0.60 on 111 labeled |

## I2 — why CORE, with two honest limits

BHI (US cameras, station-specific NOAA CO-OPS GMT predictions) and locked-style Currituck **same-date** rip prevalence both rise toward low water, while ranking clips inside a tercile with BHI does not (AUROC 0.47 overall, 0.55 at best). That is the scale-mismatch sentence: BHI tracks a **tidally modulated condition**, not an instantaneous detector.

Limits that must appear in the paper:

1. China cameras (3,335 clips) have no CO-OPS station and are out of I2.
2. The raw WebCOOS **detection catalog vs background tide hours** is *not* the same story: detections are slightly ebb-heavy (0.279 vs 0.242 background), not low-water-heavy. The CORE claim uses clip same-date labels (295/1289), not the catalog-vs-background test.
3. ±30 min matching is **not** monotonic (mid tercile prevalence 0.172 > low 0.088). Instantaneous co-occurrence is weaker than the daily envelope — consistent with scale mismatch, and a reason not to sell ±30 min AUROC.
4. Tides are **predictions** (MLLW, hourly, GMT), not verified water-level observations. 2022 was added so Jennette 2022 clips match (now 710/710).

## I1 — domain shift is prior shift + view, not blur

Horace is 91.6% Spilling and 99.2% QA-OK. A majority classifier on the held-out camera would score 91.6%; LOCO scores 28%. tmmc’s 76.8% looks strong against 33% chance and weak against a 98.7% Surging prior. Mean brightness / V / glare across n=7 cameras track LOCO better than `pct_ok`. Horace vs rest: sky_frac AUROC 0.87 (more sky in the crop). n=7 OLS is mechanistic only.

Paper language: report **chance and majority baselines** for every LOCO camera. Do not call 76.8% a success.

## I3 — VWBT Surging is not Iribarren surging

Inverted tanβ* = 0.055–0.080 (inside a Duck FRF foreshore band). Pooled 3-class accuracy 49.8%. Confusion third column is all zeros: **no clip has ξ₀ ≥ 2**, max ξ₀ = 1.07. Point Reyes is 460/466 labeled Surging anyway. Steepness vs ordinal type is still physically signed (ρ = −0.32): steeper → more Spilling. Use I3 as a **label audit**, not as a skill claim.

## I4 — foam gap covers channels and over-calls

Recall-at-gap 0.74, precision 0.43, IoU 0.35. High-gap tercile recall 0.94 / precision 0.41; low-gap recall 0.48. Threshold sweep (89 has-rip videos): precision is **flat ~0.42–0.44** from thresh 0.05 to 0.30 while recall goes 0.37 → 0.93. Over-call is structural. Drone/phone (Unibuc) has no NR videos in this subset so no AUROC. Design constraint: raise precision (persistence, not a looser gap).

## What goes in paper 1 vs later

**Paper 1 (now):** I2 core + I1 majority-baseline LOCO + I3 label audit + I4 as supplement + **physics-only LOCO** (`bhi_phys` mean 55.6%; Horace tabular 77% vs video 28%). Title stays in the *tidally modulated but does not detect rips* family. Target *Coastal Engineering* or *Environmental Modelling & Software*.

**Done (2026-08-16):** leak-fixed 7-camera fusion LOCO, 5 epoch, seed 42 → `physics_loco_metrics.json`. Mean fusion **58.4%**. Horace clean **73.5%** (−18.1 pp vs majority; bal 0.51) — do **not** cite leaky 86.8%. tmmc 17.2% (−81.5 pp vs majority). Next optional: multi-seed / early-stopping 20ep; physics shuffle. Keep I2 CORE.

**Paper 2:** WebCOOS video-archive time series; China tides (FES2014); 9,000 BHI recompute with new D_type (n=210 sample: mean ΔBHI +0.10, mean D_type 0.51 — still does not replace locked 1.1401).

## Physics-only LOCO (added 2026-08-15)

| Set | n | Mean acc | Horace | tmmc |
|---|---:|---:|---:|---:|
| locked video CRNN | 9000 | 0.542 | 0.280 | 0.768 |
| bhi_phys logistic | 5652 US | **0.556** | **0.773** | 0.418 |
| waves only | 9000 | 0.343 | — | — |

## Video vs fusion on Horace (5 epoch, 2026-08-15) — EXPLORATORY

| Mode | Valid acc | n |
|---|---:|---:|
| video-only | **0.302** | 642 |
| video + physics fusion | **0.868** | 642 |
| locked 20-epoch video (reference) | 0.280 | 642 |
| majority Spilling baseline | 0.916 | 642 |

**Status:** pilot / diagnostic only. Preprocessing used **global** z-score (held-out in μ/σ) → not a clean LOCO claim. Fusion lifts Horace from ~30% to **86.8%** but remains **−4.8 pp vs majority**. Do not put in primary results table until train-fold-only re-run. File: `outputs/innovation/physics_loco_horace.json`.

Interpretation (provisional): physics head can change Horace failure mode; confirm on other cameras with leak-fixed script before claiming a general fix. Keep I2 as CORE; fusion stays secondary.

## Leak-fixed 7-camera fusion (5 epoch, seed 42)

| Camera | Fusion acc | Balanced | Majority | Δ pp |
|---|---:|---:|---:|---:|
| currituck | 0.642 | 0.669 | 0.452 | +19.1 |
| horace | **0.735** | 0.510 | 0.916 | **−18.1** |
| huangcuo | 0.667 | 0.675 | 0.405 | +26.2 |
| jennette | 0.592 | 0.492 | 0.504 | +8.7 |
| oakisland | 0.580 | 0.595 | 0.446 | +13.4 |
| tmmc | 0.172 | 0.580 | 0.987 | **−81.5** |
| xishawan | 0.699 | 0.701 | 0.378 | +32.1 |
| **mean** | **0.584** | — | — | — |

Locked video CRNN mean remains **54.21%**. Fusion is a modest mean lift under clean LOCO, not a Horace miracle. File: `physics_loco_metrics.json`.

## ChatGPT consult (2026-08-16)

URL + adopt/reject: `outputs/innovation/chatgpt_consultation_log.md`. Agreed path executed: leak fix → 5ep × 7 → do not elevate fusion to CORE.

## Matched 5-epoch video-only vs fusion ablation (added 2026-12-14) — CLEAN, supersedes schedule-confounded reading

The 2026-08-16 fusion mean (58.4%) used 5 epochs against a 20-epoch locked video benchmark, so the comparison was confounded by training schedule. A matched same-epoch ablation (5 epochs, seed 42, train-fold-only standardization, both arms) was run as one clean deterministic pass (`physics_loco_compare_7cam_5ep_v2.ndjson`; note `v2_new_analysis.md`). currituck video-only reproduced bit-exactly (0.6369).

| Camera | Video-only acc | Fusion acc | Fusion balanced | Fusion − video (pp) | Majority |
|---|---:|---:|---:|---:|---:|
| currituck | 0.637 | 0.642 | 0.669 | +0.5 | 0.452 |
| horace | 0.583 | 0.903 | 0.667 | +32.1 | 0.916 |
| huangcuo | 0.566 | 0.501 | 0.535 | −6.5 | 0.405 |
| jennette | 0.365 | 0.562 | 0.473 | +19.7 | 0.504 |
| oakisland | 0.562 | 0.595 | 0.600 | +3.3 | 0.446 |
| tmmc | 0.361 | 0.152 | 0.571 | −20.8 | 0.987 |
| xishawan | 0.714 | 0.668 | 0.679 | −4.6 | 0.378 |
| **Mean** | **0.541** | **0.575** | — | **+3.40** | — |

**Decision:** at matched schedule fusion gives a modest +3.40 pp mean gain that is strongly camera dependent (large gains at horace/jennette, losses at tmmc/huangcuo/xishawan). Fusion redistributes skill across cameras rather than removing domain dependence. This matched table replaces the confounded 58.4% vs 54.21% comparison in the paper (Table 4, Fig. 6, §3.5, §4, Conclusion 5). Keep I2 CORE; fusion stays a secondary, camera-dependent result.

## Forbidden (unchanged)

AUROC 1.00; Horace 13.7%; CRNN mean 52.9%; WebCOOS 0.59 as locked; Bondi/Norderney geography; “324 XBeach cases”; “BHI detects rips”.
