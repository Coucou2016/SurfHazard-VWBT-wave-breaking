# Paper build notes (Workstream A — manuscript + paper HTML)

**Date:** 2026-08-16  
**Scope:** `paper/manuscript_draft.md`, `paper/OUTLINE.md`, `paper/paper.md`, `paper/paper.html`  
**Out of scope:** `report.html` / Chinese research PDF (Workstream B)  
**Git:** project has **no `.git`**; **no commit / push / PR** performed.

## Axes (nature-writing)

`task=manuscript`, `paper_type=methods` (diagnostic / methods-heavy research per framework), `journal=generic` → EM&S or Coastal Engineering, `language=en`, sections = full manuscript.

**One-sentence argument (locked):** In shore-video nearshore monitoring, breaking heterogeneity is tidally organized yet camera-dependent visual breaker classification and physics fusion do not yield uniform cross-camera or event-scale rip inference — boundaries: China-tide absence, 7-camera analysis subset of VWBT 15 cameras / 6 sites, leak-safe evaluation only.

## Adopted from ChatGPT (`chatgpt_paper_framework_log.md`)

| Item | Decision |
|------|----------|
| Three-mismatch spine (domain / construct / scale) | **ADOPTED** |
| Genre = diagnostic / deployment-validity benchmark | **ADOPTED** |
| Model papers van der Grinten 2025 CE; Shi & Cai 2025 EM&S | **ADOPTED** |
| Sáez 2026 as complementary TL+HITL contrast (not style clone) | **ADOPTED** |
| EM&S preferred if methods-led; CE co-equal if I2-led | **ADOPTED** |
| 7-cam LOCO subset vs published 15 cameras / 6 sites wording | **ADOPTED** |
| Fusion framing: 58.4% mean → Horace 73.5% below majority → tmmc 17.2%; never elevate 86.8% | **ADOPTED** |
| I2 novelty = scale mismatch (not “tides affect breaking”) | **ADOPTED** |
| Nature / Sci Adv / Comm. Earth Env. as primary | **REJECTED** / deferred |
| Elevate fusion above I2 CORE | **REJECTED** |
| Flip RipVIS AUROC 0.41 | **REJECTED** |
| Unverified DOIs / Sun 2025 JGR Oceans | **REJECTED** (omitted) |

ChatGPT session URL unchanged: https://chatgpt.com/c/6a815c5c-de78-83ea-aefa-d879ace7e887 — **no new ChatGPT paste this turn** (narrative not stuck).

## Independent citation verification this turn

| Item | Action |
|------|--------|
| Robertson et al. authorship of CE 104902 | **VERIFIED** via Crossref API `10.1016/j.coastaleng.2025.104902` (Robertson, Alvaro, Verma, Jones, Levy, Gokdepe, Huang). **Cited** in manuscript. |
| Sun et al. 2025 *JGR Oceans* | Still **UNVERIFIED** → **omitted** (待补充 if needed later). |

## Figures embedded in `paper/paper.html`

All as Base64 data URIs (SciencePlots PNGs from `outputs/figures/`):

1. `fig1_study_framework.png` — Figure 1  
2. `fig2_breaking_phase_space.png` — Methods Figure M1  
3. `fig3_bhi_extraction.png` — Methods Figure M2  
4. `fig_i1_domain_shift.png` — Figure 2  
5. `fig_i2_tidal_modulation.png` — Figure 3  
6. `fig4_bhi_ripvis_spatial.png` — Figure 4  
7. `fig_i3_iribarren.png` — Figure 5  
8. `fig_i5_physics_fusion.png` — Figure 6  
9. `fig_i4_geometry_audit.png` — Supplementary Figure S1  

Builder: `paper/build_paper_html.py` (re-runnable). HTML ≈ 3.3 MiB; inline CSS only; no CDN.

## 待补充

- Author list / affiliations / acknowledgements / funding.  
- Cluster-aware permutation / mixed-effects check for I2 before submission (noted in Discussion).  
- Optional multi-seed / longer-epoch fusion (does not change I2 CORE).  
- Sun 2025 JGR Oceans if independently verified.  
- Public GitHub deposit URL on submission.  
- Journal choice lock (EM&S vs CE) and house style (reference format, highlights).  
- Combined single-panel “three AUROC protocols” figure (currently Table 3 + Fig. 4 RipVIS spatial).

## Word-count estimate

~**3,700** words for `manuscript_draft.md` including tables, number freeze, and references (~**2,800–3,100** body Abstract–Conclusions if tables/refs excluded). Suitable for EM&S / CE research article after house trimming.

## Claim–number map (primary)

All primary claims map to locked or innovation files; see manuscript “Number freeze” table. No invented numbers. Leaky Horace **86.8%** appendix/exploratory only.
