# Round 3 — Methods & Results rigor (numbers + framing)

**Repo:** https://github.com/Coucou2016/SurfHazard-VWBT-wave-breaking  
**Raw:** https://raw.githubusercontent.com/Coucou2016/SurfHazard-VWBT-wave-breaking/main/outputs/innovation/chatgpt_rounds/r03_methods_results_rigor.md  

## Goal
Audit Methods/Results for numeric consistency, cluster-aware I2 wording, fusion 5ep-vs-20ep honesty, majority baselines, LOCO framing. Propose **targeted sentence edits only** (not a full rewrite).

## Locked numbers (verify; do not invent)
- BHI mean 1.1401; CRNN LOCO mean 54.21%; Horace 28.04%; majority Horace Spilling 91.6%
- WebCOOS ~0.52; RipVIS ~0.41; clip BHI AUROC 0.471
- I2: 1.180 vs 0.940, Δ+0.240; camera-day bootstrap CI [0.105, 0.369]; MixedLM +0.229; day Spearman −0.042 n.s.
- Fusion mean ~58.4% / Horace 73.5% / tmmc 17.2%; physics-only 55.6%
- ξ₀: 0 clips ≥2; max 1.07; 3-class acc 0.498

## Evidence URLs to open if needed
- `outputs/innovation/i2_cluster_significance.md`
- `outputs/innovation/WEEK1_DECISION.md`
- `outputs/innovation/physics_loco_7cam_report.md`
- Current paper: `paper/manuscript_draft.md` (post R1 scrub)

## Current excerpts (post-R1)

### I2 cluster paragraph (abbreviated)
On US clips (n=5,652), low/mid/high BHI = 1.180 / 1.041 / 0.940; Δ=+0.240. Camera-day bootstrap (262 days, 5000) mean Δ 0.239, 95% CI [0.105, 0.369], p≈0.0004. MixedLM +0.229. Day Spearman ρ=−0.042, p=0.43. Clip-level permutation p=0.0005 is sensitivity only.

### Fusion framing (abbreviated)
Leak-safe 5-epoch fusion mean ~58.4% (Horace 73.5%, tmmc 17.2%). Compared descriptively to 20-epoch video 54.21%; matched same-epoch ablation not reported.

### Table 2 LOCO (selected)
Horace 28.04% vs maj 91.6% (−63.6 pp); tmmc 76.82% vs maj 98.7% (−21.9 pp); mean 54.21%.

## Deliverables
1. Consistency checklist: any number/claim that looks wrong vs locked facts (or “none”).
2. 5–10 drop-in sentence replacements for Methods/Results (cluster I2; fusion honesty; majority baselines; LOCO wording).
3. Referee-trap sentences to avoid (overclaiming AUROC; calling fusion a matched gain; treating same-date as instantaneous).
4. Do-not-touch number list.
