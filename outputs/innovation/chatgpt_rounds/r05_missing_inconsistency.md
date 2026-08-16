# Round 5 — Missing pieces + inconsistency hunt

**Repo:** https://github.com/Coucou2016/SurfHazard-VWBT-wave-breaking  
**Raw:** https://raw.githubusercontent.com/Coucou2016/SurfHazard-VWBT-wave-breaking/main/outputs/innovation/chatgpt_rounds/r05_missing_inconsistency.md  

## Goal
Cross-check manuscript vs `WEEK1_DECISION.md`, `FINAL_ACCEPTANCE_REPORT.md`, innovation CSV/JSON summaries for: missing tables/figures, contradictory numbers, unverified citations, deferred items that can close vs must remain. Propose fixes that do **not** invent data.

## Files to open
- `paper/manuscript_draft.md`
- `outputs/innovation/WEEK1_DECISION.md`
- `outputs/innovation/FINAL_ACCEPTANCE_REPORT.md`
- `outputs/innovation/i2_cluster_significance.md` / `.json`
- `outputs/innovation/physics_loco_metrics.json` (if present) or `physics_loco_7cam_report.md`
- `outputs/innovation/i1_domain_shift_summary.json` / `i2_tidal_summary.json`

## Known open items (local)
- Matched 7-cam same-epoch fusion ablation: 未运行 / not reported
- Forest plot / paired fusion bars: not regenerated
- Full Crossref poll of every reference: not run this turn
- China tides / FES2014 / WebCOOS archive: follow-on

## Deliverables
1. **Contradiction table**: Claim in paper | Source value | Verdict (OK / mismatch / ambiguous).
2. **Missing artifacts** that a referee would ask for — mark closable now vs must remain deferred.
3. **Citation risk list** (authors/years that look shaky) — do not invent DOIs.
4. **Minimal paper edits** to close closable gaps (text only).
5. **Research-report alignment notes** (what report should still keep that paper must not).
