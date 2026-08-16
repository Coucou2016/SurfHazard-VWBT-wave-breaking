# ROUND_LOG — ChatGPT 5-round manuscript polish (SurfHazard / VWBT)

**Primary chat:** https://chatgpt.com/c/6a81f0b5-ee28-83ea-94a1-f7c0108d74d7  
**Polluted attempt (discarded):** https://chatgpt.com/c/6a81f023-9408-83ea-84bb-64805821e75e  
**Repo:** https://github.com/Coucou2016/SurfHazard-VWBT-wave-breaking  
**Baseline HEAD:** `528427d`

---

## Round 1 — Separation audit
- **Brief:** https://raw.githubusercontent.com/Coucou2016/SurfHazard-VWBT-wave-breaking/main/outputs/innovation/chatgpt_rounds/r01_separation_audit.md
- **Adopted:** scrub Status/ledger/Number-freeze; remove script/PNG/CSV/`accounts/.env`; English deferred phrasing; soften locked/CORE.
- **Rejected:** wholesale I1/I2/I3 rename.
- **Files:** `paper/manuscript_draft.md`, `paper/paper.md`

## Round 2 — Style imitation
- **Brief:** https://raw.githubusercontent.com/Coucou2016/SurfHazard-VWBT-wave-breaking/main/outputs/innovation/chatgpt_rounds/r02_style_imitation.md
- **ChatGPT:** EM&S spine + CE grounding; denser Abstract diagnosis; full Abstract/Intro rewrite proposals.
- **Adopted:** Local rewrite of Abstract + Introduction (not paste-wholesale); “does not support” hedging.
- **Rejected:** Changing locked AUROC/accuracy values.

## Round 3 — Methods & Results rigor
- **Brief:** https://raw.githubusercontent.com/Coucou2016/SurfHazard-VWBT-wave-breaking/main/outputs/innovation/chatgpt_rounds/r03_methods_results_rigor.md
- **Key finding:** Paper CI **[0.105, 0.369]** mismatched local `i2_cluster_significance.md` **[0.111, 0.369]**; bootstrap mean should be **0.240**.
- **Adopted:** Update CI/mean; MixedLM as sensitivity; fusion descriptive language reinforced.
- **Rejected:** Causal fusion “+4.2 pp improvement”.

## Round 4 — Discussion / Limitations
- **Brief:** https://raw.githubusercontent.com/Coucou2016/SurfHazard-VWBT-wave-breaking/main/outputs/innovation/chatgpt_rounds/r04_discussion_limitations.md
- **Adopted:** Rewrote §4.1, §4.4, §5 Conclusions; AUROC non-success sentence; five referee preempt themes folded in.
- **Rejected:** Unique causal hierarchy for domain shift; detector framing.

## Round 5 — Missing / inconsistency hunt
- **Brief:** https://raw.githubusercontent.com/Coucou2016/SurfHazard-VWBT-wave-breaking/main/outputs/innovation/chatgpt_rounds/r05_missing_inconsistency.md
- **Adopted:** Confirmed primary numeric inconsistency was the I2 CI (already fixed); list deferred items that must remain 待补充/未运行 (matched fusion, China tides, forest figures, full Crossref).
- **Rejected:** Inventing closable results without recompute.

## Quality gates (final)
- Paper path scrub: PASS
- HTML self-contained paper + report: PASS
- report.pdf: PASS via chrome.exe
- Matched fusion ablation: 未运行
