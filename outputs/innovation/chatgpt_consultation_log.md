# ChatGPT consultation log (SurfHazard / VWBT)

No secrets. Text-only pastes to ChatGPT Pro in the user's browser.

## 2026-08-16 — fusion LOCO publishability / next steps

- **URL:** https://chatgpt.com/c/6a809cf8-c3dc-83ea-b4c1-298465accea6
- **Role:** senior advisor only; local executor verified against code before adopting.
- **Pasted (summary):** locked CRNN/WebCOOS/RipVIS/BHI numbers; I1–I4 + physics-only LOCO; Horace 5ep fusion 86.8% vs video 30.2% vs majority 91.6%; open full-7 LOCO; suspected global z-score leak; asked for week priorities, publishability, CORE narrative risks, fusion bugs, 5 vs 20 epoch.

### ChatGPT advice (compressed)

1. **P0 fix evaluation leakage** before stacking epochs; mark 86.8% exploratory/leaky.
2. Horace 86.8%: **pilot/diagnostic only**, not formal generalization claim; still −4.8 pp vs majority; need balanced acc / macro-F1; full 7-cam required to claim fusion improves cross-camera generalization.
3. **Do not elevate fusion to paper CORE**; keep I2 scale-mismatch as CORE; fusion = secondary domain-shift ablation.
4. Extra bugs: inner-val leakage, target-domain norm, imputation leak, BHI≠independent physics, ROI/calibration, physics shuffle control, clip pseudoreplication; cheap ablations.
5. **ADOPT 5-epoch × 7 cameras first**; REJECT jump to 20-epoch × 7; later source-inner val + early stopping.

### Local adopt / reject

| Advice | Decision |
|--------|----------|
| Train-fold-only z-score + impute | **ADOPTED** in `scripts/models/train_crnn_physics_loco.py` |
| Majority + balanced_acc + macro_f1 logging | **ADOPTED** |
| Keep I2 CORE; fusion supporting | **ADOPTED** |
| Tag `physics_loco_horace.json` as exploratory (global z-score) | **ADOPTED** |
| 5-epoch full-7 fusion run (seed 42) | **STARTED** PID python=33192; log `physics_loco_7cam_5ep.log` → writes `physics_loco_metrics.json` on completion |
| 3 seeds immediately | **DEFERRED** (cost); one seed first |
| Full feature ablation suite this week | **DEFERRED** |
| Physics shuffle control | **NOTED**; not coded yet |
| Refresh report.html | **PENDING** (report.md updated; HTML regen later) |
| Elevate fusion / claim 86.8% as publishable primary | **REJECTED** |
| Jump to 20-epoch × 7 now | **REJECTED** |
| China tides this week | **REJECTED** (per advisor + local priority) |
