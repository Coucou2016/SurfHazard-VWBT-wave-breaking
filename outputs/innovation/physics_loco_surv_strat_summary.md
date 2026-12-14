# Physics LOCO survivor (stratified) — `surv_strat`

- Collected: 2026-12-14T15:49:47+08:00
- Budget: epochs=3, max_train=2048, max_valid=256, batch_size=8, seed=42, run_tag=**surv_strat**
- Cameras: **7/7** (currituck → xishawan); records=14 (VO+fusion × 7)
- Wall: ~15:13–15:50 local; **no mid-fold kill / relaunch** (1 attempt each)
- Python: `D:\miniforge3\envs\force-prompting\python.exe` (CUDA). `vwbt-case` is CPU-only and hits `blocked_no_cuda`.
- Cap fix: stratified `cap_fold_lists()` (smoke: `scripts/models/test_cap_fold_lists.py` **ALL PASS**)

## Why this replaces `surv`

| Run | Cap method | Valid maj=1.0 folds | Citation |
|-----|------------|--------------------:|----------|
| **surv** (old) | class-sorted CSV `[:max_n]` | 4/7 | **unsafe** — see `physics_loco_survivor_integrity.md` |
| **surv_strat** (this) | stratified subsample | **0/7** (only tmmc maj≈0.99 = real near-mono) | Prefer means **without tmmc** |

## Per-camera (valid_acc)

| Camera | video_only | fusion | Δ fu−VO (pp) | maj_acc | maj class | valid P/Sp/Su | train P/Sp/Su | fusion ≥ maj? |
|--------|-----------:|-------:|-------------:|--------:|-----------|---------------|---------------|:-------------:|
| currituck | 0.5742 | 0.6367 | +6.25 | 0.4531 | Spilling | 84/116/56 | 684/642/722 | **yes** |
| horace | 0.1016 | 0.8789 | +77.73 | 0.9141 | Spilling | 17/234/5 | 725/591/732 | no (−3.5 pp) |
| huangcuo | 0.5000 | 0.5156 | +1.56 | 0.4062 | Plunging | 104/79/73 | 670/687/691 | **yes** |
| jennette | 0.5000 | 0.4609 | −3.91 | 0.5039 | Spilling | 68/129/59 | 694/653/701 | no (−4.3 pp) |
| oakisland | 0.5273 | 0.6406 | +11.33 | 0.4453 | Plunging | 114/53/89 | 591/786/671 | **yes** |
| tmmc | 0.2539 | 0.3398 | +8.59 | 0.9883 | Surging | **0/3/253** | 720/719/609 | no (−64.8 pp) |
| xishawan | 0.6836 | 0.6758 | −0.78 | 0.3789 | Surging | 89/70/97 | 670/733/645 | **yes** |

Integrity check: six cameras have **3-class** capped valids with maj ∈ [0.38, 0.91]. **tmmc** remains near-monoclass Surging (must-exclude / special-case). Train caps are multi-class (not oakisland-prefix-only).

## Means (recomputed; not locked)

| Pool | n | mean VO | mean fusion | Δ fu−VO (pp) | mean maj |
|------|--:|--------:|------------:|-------------:|---------:|
| Raw 7-cam | 7 | 0.4487 | 0.5926 | +14.40 | 0.5843 |
| **Without tmmc (citation-preferred)** | **6** | **0.4811** | **0.6348** | **+15.36** | **0.5169** |
| maj &lt; 0.95 (= same as no-tmmc here) | 6 | 0.4811 | 0.6348 | +15.36 | 0.5169 |

Old unsafe `surv` raw means (do not cite): VO 0.4475 / fusion 0.5692. Post-integrity “safe” subset then was only horace+jennette (n=2).

## Citation recommendation

1. **Cite `surv_strat`, not `surv`.** Prefix-cap survivor is diagnostic-only.
2. **Primary mean:** 6-cam excl. tmmc → VO **0.4811** / fusion **0.6348** (Δ **+15.4** pp), with per-cam majority baselines.
3. **tmmc:** exclude from means; discuss as Surging-site / near-mono transfer failure (valid 0/3/253).
4. Still a **budgeted** run (3 epochs, n_train≤2048, n_valid≤256). Do **not** claim parity with uncapped 5-ep locked LOCO without a matching protocol.
5. Caveats worth one sentence: horace VO collapse vs Spilling-heavy valid; jennette fusion slightly under VO/maj; fusion ≥ maj on 4/6 non-tmmc cams.

## Key paths

| Artifact | Path |
|----------|------|
| This summary | `outputs/innovation/physics_loco_surv_strat_summary.md` |
| Incremental JSON | `outputs/innovation/physics_loco_surv_strat_incremental.json` |
| NDJSON | `outputs/innovation/physics_loco_surv_strat.ndjson` |
| Per-cam JSON | `outputs/innovation/physics_loco_surv_strat_<cam>.json` |
| Driver log | `outputs/innovation/physics_loco_surv_strat_driver.log` |
| Old surv (unsafe) | `outputs/innovation/physics_loco_survivor_summary.md` + `physics_loco_survivor_integrity.md` |
| Train + cap fix | `scripts/models/train_crnn_physics_loco.py` (`cap_fold_lists`) |
| Cap smoke test | `scripts/models/test_cap_fold_lists.py` |
| Driver | `scripts/models/_run_compare_survivor.ps1` (run-tag `surv_strat`) |
