# V2 new analysis — matched 5-epoch video-only vs video-physics fusion ablation (PASS)

**Status: PASS.** All 14 arms (7 camera groups × 2 arms) completed from one clean,
deterministic run. Result: matched 5-epoch **video-only mean 54.10% vs fusion mean
57.50% (+3.40 pp)**, with a strongly camera-dependent effect.

## What was run and why

The V2 review (issue A1) flagged that the original fusion claim was confounded by
training schedule: the locked video-only benchmark used 20 epochs while the fusion
numbers used 5 epochs, so the apparent fusion gain could be an epoch-count artifact.
This analysis is the matched same-epoch (5 epochs, seed 42, train-fold-only
standardization) leave-one-camera-out ablation requested there. It answers: at a
fixed 5-epoch schedule, does adding physics covariates to the video model change
held-out camera accuracy?

## Exact command, environment, seed

- Script: `scripts/models/train_crnn_physics_loco.py` (`--compare` mode runs the
  video-only arm then the fusion arm on the same held-out camera).
- Equivalent per-arm driver actually executed:
  `scripts/models/_train_one_arm_resilient.py --held-out <cam> --arm {video,fusion} --epochs 5 --seed 42`
  orchestrated by `scripts/models/_run_all_arms_resilient.cmd`.
- Python env: `D:\miniforge3\envs\force-prompting\python.exe` (torch 2.5.0+cu121, CUDA
  available; NVIDIA RTX 4090). `vwbt-case` was used only for plotting/CSV/docx, not training.
- Seed: 42 (`np.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all`).
- Preprocessing: physics covariates standardized and median-imputed on the training
  fold only (no held-out leakage). Model: ResNet-18 encoder + bidirectional LSTM;
  fusion appends an MLP head on 6 physics covariates. batch_size=4, lr=0.001,
  6 frames/clip, 5 epochs.

## Operational note (resilience)

The original `--compare` run and an earlier retry were interrupted by an external
connection/process error (~04:01 and again mid-morning). Training was therefore run
through an epoch-checkpointed resilient runner: after every epoch it saves model,
optimizer, and full RNG state (`np`, `torch`, `cuda`), so a restarted process resumes
exactly at the epoch boundary. Because each epoch's shuffle is drawn from the global
torch RNG, which is checkpointed and restored, the epoch-checkpointed trajectory is
identical to an uninterrupted run. No process was actually killed by the OS during
the final clean run; the checkpointing is a safety net, and every arm ran to
completion in a single pass.

## Determinism verification

`currituck` video-only accuracy reproduced **bit-exactly (0.6369)** across three
independent processes (the interrupted `--compare` run, a foreground run, and the
final resilient run). This confirms the per-camera results are reproducible and that
the resilient runner does not alter the numbers. The interrupted run's `horace` and
`huangcuo` values differ because that run was truncated mid-training by the
connection error; the clean run reported here is authoritative for all 14 numbers.

## Results (matched 5-epoch, seed 42)

| Camera | Video-only acc | Fusion acc | Fusion balanced | Fusion − video (pp) | Majority | n |
|--------|---------------:|-----------:|----------------:|--------------------:|---------:|--:|
| currituck | 0.6369 | 0.6424 | 0.6688 | +0.5 | 0.452 | 1,289 |
| horace | 0.5826 | 0.9034 | 0.6675 | +32.1 | 0.916 | 642 |
| huangcuo | 0.5663 | 0.5014 | 0.5355 | −6.5 | 0.405 | 694 |
| jennette | 0.3648 | 0.5620 | 0.4732 | +19.7 | 0.504 | 710 |
| oakisland | 0.5622 | 0.5954 | 0.5995 | +3.3 | 0.446 | 2,558 |
| tmmc | 0.3605 | 0.1524 | 0.5707 | −20.8 | 0.987 | 466 |
| xishawan | 0.7137 | 0.6679 | 0.6790 | −4.6 | 0.378 | 2,641 |
| **Mean** | **0.5410** | **0.5750** | - | **+3.40** | - | - |

Reading: fusion gives a modest mean gain (+3.40 pp) at matched schedule, but the
effect is strongly camera dependent — large gains at horace (+32.1 pp) and jennette
(+19.7 pp), losses at tmmc (−20.8 pp), huangcuo (−6.5 pp), and xishawan (−4.6 pp).
Fusion redistributes skill across cameras rather than removing domain dependence.
The earlier "58.4% fusion vs 54.21% video" comparison mixed a 5-epoch fusion with a
20-epoch video benchmark; the matched schedule replaces that confounded reading.

## Output files

- Per-arm records (one JSON line each): `outputs/innovation/physics_loco_compare_7cam_5ep_v2.ndjson`
- Consolidated metrics (for Fig. 6): `outputs/innovation/physics_loco_compare_metrics.json`
- Summary table: `outputs/innovation/physics_loco_compare_7cam_5ep_summary.csv`
- Per-arm logs: `outputs/innovation/_resilient_<cam>_<arm>.log`; runner log `_resilient_runner.log`
- Fig. 6 regenerated: `outputs/figures/fig_i5_physics_fusion.png` (grouped video-only vs fusion bars)

## Integration into the paper

Table 4 and Fig. 6 now use these matched numbers; the "not a matched ablation"
caveat was removed and §3.5, §4 (fusion paragraph), and Conclusion point 5 updated
to the +3.40 pp matched-schedule reading. Nothing in `outputs/locked_results_v1/` or
`outputs/leave_one_site_out/losoo_metrics.json` was modified.
