# SurfHazard / VWBT Paper 1 — Outline (synthesis, 2026-08-16)

## Title
When wave-breaking classifiers leave the camera: domain shift, physical label mismatch, and scale limits for rip-current inference

**CE process-leaning alt.:** From tidal breaking heterogeneity to rip-current inference: scale, label, and camera-transfer limits in shore-video observations

## Target
Preferred: *Environmental Modelling & Software* (methods / evaluation-led) or *Coastal Engineering* (I2-led).  
Deferred: *Communications Earth & Environment*. Out: Nature / Science Advances.

## One-sentence argument
In shore-video nearshore monitoring, breaking heterogeneity is tidally organized yet camera-dependent visual breaker classification and physics fusion do not yield uniform cross-camera or event-scale rip inference, using VWBT LOCO, NOAA-tide joins, Iribarren audits, and independent WebCOOS/RipVIS tests — with boundaries set by China-tide absence, a 7-camera analysis subset of VWBT’s 15 cameras / 6 sites, and leak-safe evaluation only.

## Organizing claim
Three validation mismatches: **domain** (camera LOCO), **construct** (visual VWBT vs Battjes ξ₀), **scale** (tide-conditioned BHI ≠ instantaneous rip detector).

## Section order
1. Abstract  
2. Introduction (observation-system validity; five RQs)  
3. Data and evaluation design  
4. Results (evidence ladder)  
   - 4.1 Overview / BHI distribution  
   - 4.2 I1 LOCO credibility (+ majority baselines)  
   - 4.3 I2a CORE tide-conditioned BHI  
   - 4.4 I2b CORE scale-mismatch falsification (+ locked external AUROCs)  
   - 4.5 I3 construct mismatch (Iribarren audit)  
   - 4.6 Fusion stress test (leak-fixed; exploratory leaky appendix)  
5. Discussion (three mismatches → coastal-video ML implications → limitations)  
6. Conclusions (four beats + boundary)  
7. Data / code availability  
8. References (VERIFIED only)

## Figures (SciencePlots; `outputs/figures/`)
| Paper fig | File | Role |
|---|---|---|
| Fig. 1 | `fig1_study_framework.png` | Domain / construct / scale + workflow |
| Fig. 2 | `fig_i1_domain_shift.png` | LOCO vs majority; view covariates |
| Fig. 3 | `fig_i2_tidal_modulation.png` | I2 BHI vs tide; Currituck P(rip) |
| Fig. 4 | `fig4_bhi_ripvis_spatial.png` | External / spatial gap audit (RipVIS) |
| Fig. 5 | `fig_i3_iribarren.png` | ξ₀ vs VWBT class (empty Surging) |
| Fig. 6 | `fig_i5_physics_fusion.png` | Video / physics / fusion by camera |
| Methods | `fig2_breaking_phase_space.png`, `fig3_bhi_extraction.png` | Phase space; BHI schematic |
| Supp. | `fig_i4_geometry_audit.png` | I4 foam-gap IoU / PR |

## Locked + innovation numbers (primary)
| Claim | Number |
|---|---|
| BHI mean | **1.1401** |
| CRNN LOCO mean / Horace | **54.21%** / **28.04%** |
| WebCOOS / RipVIS AUROC | **~0.52** / **~0.41** |
| I2 BHI low/high | **1.180 / 0.940** (Δ +0.240, perm p=0.0005) |
| Currituck P(rip) L/M/H | **0.270 / 0.231 / 0.186** |
| Clip BHI AUROC | **0.471** |
| Physics-only US LOCO | **55.6%** |
| Leak-fixed fusion mean | **~58.4%** (Horace clean **73.5%**; tmmc **17.2%**) |
| Horace leaky fusion | **86.8%** exploratory only |

## Forbidden
See `outputs/locked_results_v1/DEPRECATED_NUMBERS.md`. Never flip RipVIS 0.41; never primary-cite leaky 86.8%; never claim “BHI detects rips.”
