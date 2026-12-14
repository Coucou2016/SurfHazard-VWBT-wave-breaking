# V2 paper plan (2026-12-14)

## 1. Chosen topic

**Keep the "deployment validity envelope" (domain / construct / scale) as the core contribution.** The 2024–2026 literature refresh confirms this slot is still unoccupied: the two closest 2026 competitors on the same VWBT task (WaveBreakingNet, SSRN 5659491; Ullah et al., Ocean Engineering 376:129914) report standard-split skill only, with no camera-held-out panel, no majority-baseline reading, no ξ₀ construct check, and no event-scale external test. The paper's innovation is therefore not a detector or an index; it is a reusable evaluation protocol plus a set of measured validity boundaries that agencies and model developers must respect before treating shore-video optical scores as hazard products. This is a genuine scientific contribution (a new, verifiable evaluation result with negative and boundary findings), not a routine technical report, because each of the three tests overturns a plausible default assumption: accuracy transfer across cameras, visual–hydraulic label equivalence, and condition-to-event scale transfer.

**One new analysis added (this pass):** the matched same-epoch (5 epochs, seed 42, train-fold standardization) video-only versus video–physics fusion ablation across all seven camera groups. It materially raises the credibility of the fusion section because Ullah et al. (2026) now claim hybrid fusion gains on the same task under a standard split; without a matched camera-held-out ablation, the present fusion numbers are vulnerable to the "epoch-count artifact" objection. No further new analysis is added in this pass; China tides, WebCOOS archive time series, and the 9,000-clip D_type recompute remain Paper 2.

## 2. Table 1 — Claim–evidence map

| Claim ID | Claim | Direct evidence | Comparator | Numbers | Scope | Status |
|---|---|---|---|---|---|---|
| C1 | Breaker-type skill does not transfer across cameras | Table 2, Fig. 2 | Chance 1/3; held-out majority | LOCO mean 54.21%; Horace 28.04% vs 91.6% majority | 7 groups, 9,000 clips | verified |
| C2 | Optical breaking heterogeneity is tidally organized (condition scale) | Table (§3.3), Fig. 3 | High-tercile baseline | BHI 1.180 vs 0.940; Δ=0.240; CI [0.111, 0.369] | 5,652 US clips, 262 camera-days | verified |
| C3 | Condition-scale organization does not yield event-scale rip ranking | Table 3, Fig. 4 | Chance AUROC 0.5 | 0.471 / ~0.52 / 0.41 | Currituck, WebCOOS, RipVIS | verified |
| C4 | Visual VWBT Surging ≠ Iribarren surging | Fig. 5 | Battjes regimes | max ξ₀ 1.07; 0 clips ξ₀ ≥ 2; κ=0.246 | 9,000 clips | verified |
| C5 | Physics fusion does not remove camera dependence at matched schedule | Table 4, Fig. 6 (updated after ablation) | matched 5-epoch video-only | pending ablation JSON | 7 groups | pending |

## 3. Table 2 — Question–gap–contribution

| Core question | Known facts | Missing evidence | This paper adds | Why substantive |
|---|---|---|---|---|
| Does a trained breaker classifier survive a camera change? | High standard-split skill on VWBT (Yin 2025; WaveBreakingNet; Ullah 2026); TL+HITL works with target labels (Sáez 2026) | Zero-label camera-held-out panel with majority baselines | 7-group LOCO with chance+majority readings | First zero-shot camera-held-out panel on this task; overturns transfer assumption |
| Do visual breaker classes equal hydraulic regimes? | ξ₀ regime theory (Battjes 1974); flume ML reproduces steepness–slope relations (Yun 2026) | Field-scale visual–hydraulic alignment check on 9,000 labelled clips | Camera-inverted slope ξ₀ construct check | Shows label-taxonomy mismatch at field scale |
| Does a tidally organized optical index detect rips? | Tide organizes breaking/rips (Bruneau 2009/2014; Yin 2024; Castelle 2025) | Dependence-aware test plus event-scale external ranking | Camera-day bootstrap + frozen external AUROC protocols | Separates condition-scale skill from event-scale failure |

## 4. Table 3 — Figure–section–conclusion map

| Figure | Question answered | Contents | Conclusion it supports |
|---|---|---|---|
| Fig. 1 | What are the three validity tests? | Framework schematic | §1.3 contribution statement |
| Fig. 2 | Does skill transfer across cameras? | LOCO accuracy vs majority baseline + view covariates | C1 (§3.2) |
| Fig. 3 | Is heterogeneity tidally organized? | BHI and Currituck same-date fraction by tercile | C2 (§3.3) |
| Fig. 4 | Why does clip-scale ranking fail? | RipVIS gap-vs-mask IoU/precision/recall | C3 (§3.4) |
| Fig. 5 | Do visual classes match ξ₀ regimes? | Construct check scatter/confusion | C4 (§3.5) |
| Fig. 6 | Does fusion remove camera dependence? | Matched video-only vs fusion by camera (after ablation) | C5 (§3.6) |

## 5. Table 4 — Reproducibility

| Item | Source |
|---|---|
| Dataset | VWBT-9000, DOI 10.6084/m9.figshare.28814993; descriptor 10.1038/s41597-025-06005-5 |
| Locked primary metrics | outputs/locked_results_v1; outputs/leave_one_site_out/losoo_metrics.json |
| I1–I4 analyses | outputs/innovation/i1_*..i4_*; figures fig_i1..fig_i5 |
| Fusion + ablation | scripts/models/train_crnn_physics_loco.py; outputs/innovation/physics_loco_metrics.json; physics_loco_compare_7cam_5ep.json (this pass) |
| Code availability | github.com/Coucou2016/SurfHazard-VWBT-wave-breaking (paper/docs commit this pass) |

## 6. Target journals

1. **Environmental Modelling & Software** (primary): validity-envelope/evaluation-protocol framing fits; Shi & Cai 2025 precedent for held-out-site extrapolability.
2. **Coastal Engineering** (alternate): emphasize the shore-video measurement validity and the Iribarren construct check; Sáez 2021/2026, Yun 2026, Ullah 2026 are in-family.

## 7. Title candidates

1. "A deployment validity envelope for shore-video wave-breaking inference in rip-current assessment" (recommended)
2. "When do shore-video breaker labels transfer? Domain, construct, and scale limits for rip-current assessment"
3. "Camera-held-out validity of shore-video wave-breaking inference for rip-current assessment" (current)

Recommendation: candidate 1. It is plain, names the contribution (validity envelope), and keeps the application (rip-current assessment) without claiming detection skill. Candidate 2 is more attractive but slightly flashy; candidate 3 stays as fallback.

## 8. Section-by-section plan (V2 constraints respected)

- **Abstract**: 8 sentences, plain, ≤3 load-bearing numbers (LOCO mean + Horace contrast; tercile Δ with CI; near-chance AUROC summary). No abbreviations beyond BHI (defined once).
- **1. Introduction** (3 subsections max): P1 problem; P2–P4 categorized review (detection / breaker typing / cross-site & tide), ending in a specific gap; P5 objectives with four-step close (question → approach → scope → roadmap). Add Ullah 2026, Yun 2026, Castelle 2025, Ishikawa 2025; flag Català-Gonell 2026 as preprint.
- **2. Methods** (5 subsections, unchanged skeleton): data/geometry; validation hierarchy; BHI + water level (Eq. 1); Iribarren check (Eq. 2); classification and fusion arms (matched 5-epoch protocol described here once, including seed).
- **3. Results** (6 subsections → keep, all ≤5 per V2? V2 allows ≤5; current has 6. Fix: merge 3.1 camera-mean BHI into 3.2 lead-in paragraph → 5 subsections).
- **4. Discussion**: flowing paragraphs, no subsections. Order: envelope reading of the three tests → matched-fusion interpretation → comparison with 2026 competitors → practice guidance → limitations (compressed).
- **5. Conclusions**: multi-paragraph: 2-sentence summary + 5 numbered findings + closing paragraph on the envelope product and boundary.
- **6–7. Data/Code availability**: unchanged, repo link only.
- **Figures/Tables**: Fig. 6 regenerated as matched grouped bars post-ablation; Table 4 replaced by matched table; table titles shortened; caption leads "Fig. N."; body citations "Fig. N"; "Eq. (x)" in text, "Equation (x)" at sentence start.
- **Language**: plain connectors; <5 em dashes; "audit"→"check"; no paths/scripts/seeds-as-values outside one Methods sentence; no [TBD]/待补充.
