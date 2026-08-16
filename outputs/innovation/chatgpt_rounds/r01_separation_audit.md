# Round 1 — Paper vs research-report separation audit

**Repo:** https://github.com/Coucou2016/SurfHazard-VWBT-wave-breaking  
**Manuscript (for you to also skim):** `paper/manuscript_draft.md`  
**Raw brief URL (this file):** https://raw.githubusercontent.com/Coucou2016/SurfHazard-VWBT-wave-breaking/main/outputs/innovation/chatgpt_rounds/r01_separation_audit.md  

**Target journals:** *Environmental Modelling & Software* or *Coastal Engineering*.  
**Genre:** diagnostic / deployment-validity benchmark (not a SOTA rip detector).  
**Role of ChatGPT:** EXTERNAL ADVISOR only. Propose academic rewrites; do not invent numbers.

---

## Goal

Audit the manuscript for **non-academic leakage** (repo paths, file names used as evidence citations, engineering runbook notes, secret-handling language, Chinese “待补充” markers, internal tooling). Propose **journal-ready rewrites** of flagged passages. Confirm that a **research report** may keep paths/tooling (we will keep those in `research_report.md` locally — you need not rewrite the report this round).

---

## Known facts (DO NOT change numbers)

- BHI mean **1.1401**; CRNN LOCO mean **54.21%**; Horace **28.04%**
- WebCOOS AUROC **~0.52**; RipVIS **~0.41**
- I2 ΔBHI low−high **≈0.24**, camera-day bootstrap 95% CI **[0.105, 0.369]**
- Fusion 7-cam mean **~58.4%** (Horace **73.5%**, tmmc **17.2%**); 5-epoch vs locked 20-epoch is descriptive, not matched ablation
- Three-mismatch framing: domain / construct / scale

---

## Constraints

1. Paper must **NOT** contain: Windows drive letters, absolute filesystem paths, env names (`vwbt-case`), Cursor/agent notes, secret-handling runbook (`accounts/.env`), internal CSV/JSON evidence paths as parenthetical citations, raw PNG filenames as the only figure identifier.
2. Paper **MAY** contain: public DOIs, GitHub repo URL (code availability), dataset names (VWBT, RipVIS, WebCOOS), NOAA station IDs, standard method descriptions.
3. Prefer EM&S / Coastal Engineering register (van der Grinten 2025 CE; Shi & Cai 2025 EM&S).
4. Keep honest negative/mixed results; do not soften AUROC 0.41–0.52 into a success claim.
5. Deliver rewrites we can paste after local verification — concise, not wholesale manuscript replacement.

---

## Flagged excerpts from CURRENT `paper/manuscript_draft.md`

### A. Header / status (engineering ledger)

```
**Target journal (preferred):** *Environmental Modelling & Software* (methods / evaluation-led) or *Coastal Engineering* (I2 process-led).  
**Genre:** diagnostic / deployment-validity benchmark (not a SOTA rip detector).  
**Authors:** [TBD]  
**Status:** Full coherent draft aligned with `outputs/innovation/paper_framework.md` (2026-08-16). Primary numbers from `outputs/locked_results_v1/` and innovation CORE/fusion reports. Forbidden numbers: `outputs/locked_results_v1/DEPRECATED_NUMBERS.md`.
```

**Ask:** Propose a submission-ready header (title stays; drop or academicize Status). Authors may remain `[TBD]`.

### B. Methods — script path leakage

```
Cluster-aware I2 inference uses camera-day resampling and MixedLM with camera random intercepts (`scripts/analysis/i2_cluster_significance.py`); clip-level Mann–Whitney / permutation *p*-values are archived sensitivities.
```

**Ask:** Academic rewrite without script path; keep scientific content.

### C. Figure / table path leakage (representative)

```
**Figure 1** (`outputs/figures/fig1_study_framework.png`) summarizes the three-mismatch spine and workflow. Supporting methods panels (`fig2_breaking_phase_space.png`, `fig3_bhi_extraction.png`) show ERA5 Hs/Tp phase space and the foam-mask / alongshore profile underlying *CV*_y and *G*_gap; they are embedded in the HTML companion as Methods Figures M1–M2 and do not renumber Results Figures 2–6.
```

```
**Table 2.** Leave-one-camera-out CRNN (20 epochs, locked) versus held-out majority baseline (`outputs/innovation/i1_camera_panel.csv`).
```

```
**Figure 2** (`fig_i1_domain_shift.png`) shows per-camera LOCO versus majority and view covariates.
```

**Ask:** Journal-style figure/table callouts (Figure 1 …; Table 2 …) without repo filenames. Mentioning “supplementary methods figures” is OK if academic.

### D. Chinese placeholder in English paper

```
Matched same-epoch video-only versus fusion ablations across all seven groups remain **待补充**.
```

```
- Missing figure panels noted by external review (cluster-aware I2 forest plot; matched video↔fusion paired bars) remain 待补充.
```

**Ask:** English journal phrasing for deferred items (e.g., “not reported here”, “deferred to future work”) without sounding like an internal ticket tracker. Do **not** invent that the ablations were run.

### E. Code availability — secret runbook

```
Analysis scripts live in this repository (`scripts/`, `outputs/innovation/`). Public snapshot: https://github.com/Coucou2016/SurfHazard-VWBT-wave-breaking (no raw data or secrets). Do not commit `accounts/.env`.
```

**Ask:** Academic Code availability paragraph. OK to link the public GitHub repo and say analysis code and processed summaries are archived there. Remove `.env` / `accounts/` / folder-path runbook tone.

### F. Internal “Number freeze” appendix (end of manuscript)

The draft ends with a markdown table “Number freeze (claim → evidence)” mapping claims to `locked` / `i2_tidal_summary` / file stubs.  

**Ask:** Should this stay in the submission manuscript, move to SI, or be removed from the paper entirely (kept only in the research report)? Recommend one option and a 2–3 sentence SI alternative if useful.

---

## Explicit deliverables (respond in this order)

1. **Leakage inventory** — bullet list of non-academic items in the excerpts (and any you spot if you also open `paper/manuscript_draft.md` on GitHub).
2. **Rewritten passages A–E** — drop-in replacements (English).
3. **Recommendation for F** (Number freeze table).
4. **KEEP-in-report checklist** — which of the removed details should remain in a research report (paths, scripts, evidence files) — short bullets only.
5. **Do-not-touch list** — numbers/claims that must stay unchanged.

Web search ON. Read this brief from GitHub (prefer the raw URL above). Do not invent new AUROC/accuracy values.
