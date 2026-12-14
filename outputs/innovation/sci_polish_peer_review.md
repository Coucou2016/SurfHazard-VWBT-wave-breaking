# SCI late-stage peer-style diagnosis (2026-11-06)

Backup: `backups/pre_sci_polish_20261106_014536.zip`

Scope: current English manuscript + SciencePlots figures + innovation numbers. User instructed **not** to follow minimal-edit only. This note records hard problems and the rewrite plan. Teaching-example numbers from the writing guide are **not** used as results.

---

## 1. Data / logic / correctness issues

| ID | Issue | Severity | Evidence | Fix in this round |
|----|-------|----------|----------|-------------------|
| D1 | Authors listed as `[TBD]` | Hard (submission) | manuscript header | Use double-blind anonymous header. No open placeholders in body. |
| D2 | Prose uses ≠ / ≈ / > outside equations | Style + clarity | Abstract, Discussion | Spell out in words. Keep symbols only in numbered equations/tables. |
| D3 | Defensive AI cadence ("not X, rather Y"; checklist tone) | Style | Intro end, 4.3 | Rewrite with affirmative academic register (anti-defensive). |
| D4 | Fusion 58.4% vs video 54.21% easy to misread as uplift | Logic | §3.6 | State epoch mismatch first. Label as descriptive only. |
| D5 | Same-date Currituck fraction called "prevalence" risk | Construct | §3.3 | Keep "date-level catalog fraction" language only. |
| D6 | Primary BHI has D_type = 0 for all rows | Data honesty | Methods | State explicitly that reported BHI is three-component. |
| D7 | China clips excluded from tide analysis | Coverage | Methods | Keep as design boundary, not open "TBD". |
| D8 | Incomplete author strings in refs (Dusek 2019; Zhu 2022) | Citation | References | Expand from DOI metadata where available. |

## 2. Figure correctness and order

| Fig | Role | Risk | Action |
|-----|------|------|--------|
| Fig. 1 framework | Study design | OK if cited first | Keep as Fig. 1 |
| Fig. 2 LOCO / domain | I1 | Was labeled inconsistently vs phase-space asset | Map `fig_i1_domain_shift` → Fig. 2 |
| Fig. 3 tidal BHI | I2 CORE | OK | Map `fig_i2_tidal_modulation` → Fig. 3 |
| Fig. 4 external/RipVIS | Scale falsification | Order OK after I2 | Map `fig4` / `fig_i4` carefully |
| Fig. 5 Iribarren | Construct | OK | Map `fig_i3_iribarren` → Fig. 5 |
| Fig. 6 fusion | Conditional | OK | Map `fig_i5_physics_fusion` → Fig. 6 |
| Methods foam/phase | Support | Must not break citation order | Move to Methods as Fig. M1–M2 or cite after main sequence only as Supplementary |

Visual: SciencePlots already applied (Times New Roman, no-latex). This round re-exports Word with embedded PNGs and tightens caption wording. No locked metric recomputation.

## 3. Content / logic

Innovation is a **validity envelope** (domain, construct, scale), not a new detector. Prior draft buried contribution under hedging. Rewrite will:

1. Front the contribution in Abstract sentence 8 and Introduction part 3.
2. Give each Results subsection one claim, one table/figure, one number block.
3. Move evaluation checklist language out of Discussion academic body (keep short implications).
4. Separate paper from research report (no paths, env names, tooling).

## 4. Four evidence tables (pre-write)

### Table A — Claim–evidence map

| Claim ID | Claim | Direct evidence | Contrast | Numbers | Scope | Status |
|----------|-------|-----------------|----------|---------|-------|--------|
| C1 | Camera-held-out CRNN transfer is weak and prior-sensitive | Table 2, Fig. 2 | Majority baseline | Mean 54.21%; Horace 28.04% vs 91.6% | 7 camera groups | Verified |
| C2 | Low vs high water-level tercile raises mean BHI | Fig. 3, cluster bootstrap | Mid tercile | 1.180 vs 0.940; CI [0.111, 0.369] | 5,652 US clips / 262 camera-days | Verified |
| C3 | Condition-scale BHI does not rank rip events | Table 3 | Chance AUROC 0.5 | 0.471 / ~0.52 / ~0.41 | Currituck + WebCOOS + RipVIS | Verified |
| C4 | Visual Surging ≠ Iribarren surging | Fig. 5 | ξ₀ thresholds | max ξ₀ 1.07; zero clips with ξ₀ ≥ 2 | Full VWBT with ERA5 | Verified |
| C5 | Physics fusion is camera-dependent | Table 4, Fig. 6 | Majority / video LOCO | Mean ~58.4%; Horace 73.5%; tmmc 17.2% | 5-epoch leak-safe LOCO | Verified (descriptive vs 20-ep video) |

### Table B — Question–prior work–contribution

| Question | Known | Missing | This paper adds | Why it counts |
|----------|-------|---------|-----------------|---------------|
| Does LOCO breaker CRNN transfer? | Within-source CV strong in literature | Majority-aware held-out camera panel | 7-group LOCO + majority deltas | Shows raw accuracy can mislead |
| Does tide organize optical heterogeneity? | Beach-scale tide–breaking studies | Cluster-aware multi-camera BHI contrast | Camera-day bootstrap ΔBHI | Condition-scale fact with dependence control |
| Can BHI detect rips? | Rip CV detectors exist | Independent AUROC of optical index | Frozen WebCOOS/RipVIS protocols | Negative result with protocol lock |
| Are VWBT labels hydraulic regimes? | Iribarren taxonomy classic | Label–ξ₀ audit on VWBT | Zero ξ₀-surging clips | Construct mismatch evidence |
| Does physics fusion fix domain shift? | Fusion common intuition | Leak-safe multi-camera panel | Full 7-cam table | Shows conditional, not universal, gain |

### Table C — Figure–section–conclusion map

| Figure | Question answered | Core sentence |
|------|-------------------|---------------|
| Fig. 1 | What is tested? | Three validity tests on one pipeline |
| Fig. 2 | Does camera transfer work? | Horace far below majority prior |
| Fig. 3 | How does tide organize BHI? | Low tercile BHI higher than high tercile |
| Fig. 4 | Does BHI locate rips in masks? | Gap precision stays flat near 0.43 |
| Fig. 5 | Do labels match ξ₀ regimes? | No clip reaches ξ₀ ≥ 2 |
| Fig. 6 | Is fusion uniform? | Horace rises, tmmc collapses |

### Table D — Reproducibility ledger (paper-facing)

| Item | Source in study | Paper wording |
|------|-----------------|---------------|
| VWBT | Figshare DOI 10.6084/m9.figshare.28814993 | Public dataset citation |
| Tide | NOAA CO-OPS predictions | Station IDs listed |
| Waves | ERA5 Hs/Tp bundled with VWBT | Named product |
| Code | GitHub SurfHazard-VWBT-wave-breaking | Code availability |
| Locked LOCO | leave_one_site_out metrics | Numbers only, no local paths |

---

## 5. Rewrite plan executed in this round

1. Full SCI-baguwen restructuring of English manuscript (8-sentence abstract, 3-part intro, numbered equations, ordered figs/tables/refs).
2. Humanizer pass: cut A-B-C quotes, cut defensive "not X / rather Y", shorten sentences, basic connectors, Phrasebank-style moves without template openings.
3. SciencePlots figures retained; captions rewritten; Word export with embedded figures.
4. Research report kept as process document. Paper cleaned of engineering runbook tone.

---

## 6. Deliverables after rewrite

| Artifact | Path |
|----------|------|
| English manuscript | `paper/manuscript_draft.md`, `paper/paper.md` |
| Word manuscript | `paper/SurfHazard_VWBT_manuscript.docx` |
| Self-contained HTML | `paper/paper.html` (6 main figures, Base64) |
| Outline | `paper/OUTLINE.md` |
| Backup zip | `backups/pre_sci_polish_20261106_014536.zip` |

Citation fixes applied after Crossref/Frontiers checks: Dusek et al. (2019) author list; Zhu et al. (2022) = Zhu, Qi, Hu, Su, Qin, Li; Bruneau et al. (2009) = Crossref author list ending in Sénéchal.
