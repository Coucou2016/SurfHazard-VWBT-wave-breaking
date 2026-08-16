# ChatGPT repo review log (2026-08-16)

## Chat session
- **URL:** https://chatgpt.com/c/6a818b3b-a51c-83ea-8555-1dbcfce33daf
- **Title:** GitHub Repository Review
- **Mode:** fresh chat (not continuation of https://chatgpt.com/c/6a815c5c-de78-83ea-aefa-d879ace7e887)
- **Web search:** ON (confirmed in-product: browsing GitHub raw + DOI publishers)
- **Model UI:** 极高 / Pro account

## Repo given to ChatGPT
- **Public:** https://github.com/Coucou2016/SurfHazard-VWBT-wave-breaking
- **Initial commit:** `544c608dcb650bd563279ce834c89c99cb1814ee`
- **Confirmation:** ChatGPT explicitly stated it opened/read manuscript, OUTLINE, research_report, innovation reports, locked README/JSONs, `i2_tidal_modulation.py`, `train_crnn_physics_loco.py`, and inspected fig_i1–fig_i5 PNGs from GitHub/raw — not only the prompt paste.

## Ask (summarized)
Six deliverables: (1) three-mismatch manuscript review; (2) cluster-aware I2 stats; (3) fusion framing; (4) top-5 referee objections; (5) fig_i1–i5 critique; (6) citation check + Sun 2025 JGR Oceans.

## ChatGPT answers (summarized)

| # | Advice | Local verdict |
|---|--------|---------------|
| 1 | Keep three-mismatch spine; prefer EM&S first; soften I2 “prevalence” / Abstract *p*; fusion “increase” is overclaim (5ep vs 20ep) | **Accepted** (text edits) |
| 2 | Pseudoreplication is real; recommend camera×tidal-cycle / cluster bootstrap / MixedLM; cite Hurlbert / Cameron&Miller / Winkler | **Accepted in spirit**; implemented camera-day bootstrap + MixedLM (statsmodels); tidal-cycle delimitation **待补充** |
| 3 | Present 58.4/73.5/17.2 as heterogeneous multimodal, not average improvement; report balanced acc | **Accepted** |
| 4 | Top-5: pseudo-replication; same-date label copy; BHI weights/D_type=0; fusion epoch mismatch; Iribarren ≠ ground truth | **Accepted** as preempt text |
| 5 | Need cluster forest plot + matched video↔fusion panel; rename fig_i2 prevalence axis | **Partially accepted** (text); new figure panels **待补充** |
| 6 | Sun 2025 JGR Oceans **CONFIRMED** (doi:10.1029/2024JC022214); fix Casper/Dusek titles; other author-initial nits | **Accepted** Sun + Casper + Dusek after independent web verify; other author-initial sweeps **deferred** (not blocking) |

## Rejected / deferred (with evidence)
- **Matched 7-cam same-epoch video vs fusion ablation:** ChatGPT recommended; **未运行** (GPU training budget). Marked 待补充 in manuscript.
- **Tidal-cycle block permutation as sole primary test:** We used camera-day bootstrap (feasible with existing CSV). Cycle delimitation from CO-OPS series not implemented this turn.
- **Regenerate fig_i2/fig_i5 with new panels:** Deferred; evidence already in `i2_cluster_significance.md` + Table 4.
- **Adopt ChatGPT’s claim that I2 Δ would likely vanish after clustering:** **Rejected** — local camera-day bootstrap CI **[0.105, 0.369]** excludes 0; MixedLM low-vs-high **+0.229**, *p*≪10⁻³⁰. Day-aggregated continuous Spearman *is* NS (ρ=−0.042), which we report honestly as a nuance, not as collapse of the tercile claim.
- **Changing locked numbers:** Forbidden; not done.

## Local independent verification
- Sun et al. 2025: AGU/Wiley record + related Geomatics paper cite confirm Yan Sun et al., *JGR Oceans*, doi:10.1029/2024JC022214.
- Casper 2024: AMS WAF record — Audrey Casper, Emma S. Nuss, et al.; full title with lifeguard/bathymetric/transient wording.
- Dusek 2019: Frontiers title ends with **“for Diverse Applications”**.
- Cluster script: `D:\miniforge3\envs\vwbt-case\python.exe scripts/analysis/i2_cluster_significance.py` → PASS (see JSON/MD).

## Adopted file edits
- `paper/manuscript_draft.md`, `paper/paper.md`
- `research_report.md` (Chinese methods revision note)
- New: `scripts/analysis/i2_cluster_significance.py`, `outputs/innovation/i2_cluster_significance.{md,json}`
- Rebuilt: `paper/paper.html`, `report.html`, `report.pdf`
