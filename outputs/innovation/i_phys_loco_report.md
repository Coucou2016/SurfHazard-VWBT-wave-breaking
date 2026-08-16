# Physics-only LOCO (innovation)

Physics-only multinomial logistic LOCO on clip covariates. Does not overwrite locked video CRNN 54.21%.

**Best feature set: `bhi_phys`** (mean accuracy 0.556).

Locked video CRNN LOCO mean remains **54.21%**.

| Feature set | Subset | n | Mean acc | Mean bal.acc | Mean Δ vs majority |
|---|---|---:|---:|---:|---:|
| waves | all_clips | 9000 | 0.343 | 0.478 | -0.241 |
| waves_dir | all_clips | 9000 | 0.418 | 0.441 | -0.166 |
| waves_xi | all_clips | 9000 | 0.466 | 0.492 | -0.118 |
| waves_tide | us_tide | 5652 | 0.399 | 0.457 | -0.262 |
| full_phys | us_tide | 5652 | 0.493 | 0.516 | -0.168 |
| bhi_only | all_clips | 9000 | 0.403 | 0.484 | -0.181 |
| bhi_phys | us_tide | 5652 | 0.556 | 0.490 | -0.105 |

## Interpretation

- waves: mean LOCO acc=0.343 (Δ vs majority -0.241; locked video CRNN=0.542).
- waves_xi: mean LOCO acc=0.466 (Δ vs majority -0.118; locked video CRNN=0.542).
- waves_tide: mean LOCO acc=0.399 (Δ vs majority -0.262; locked video CRNN=0.542).
- full_phys: mean LOCO acc=0.493 (Δ vs majority -0.168; locked video CRNN=0.542).
- bhi_only: mean LOCO acc=0.403 (Δ vs majority -0.181; locked video CRNN=0.542).
- bhi_phys: mean LOCO acc=0.556 (Δ vs majority -0.105; locked video CRNN=0.542).
- full_phys beats waves-only by +0.150 mean LOCO accuracy.
- If physics-only LOCO is near the video CRNN mean, domain shift is partly environmental prior shift; if it is near majority baselines only, video geometry still dominates.

## Best set by camera (`bhi_phys`)

| Held out | n | Acc | Majority | Δ | Bal.acc |
|---|---:|---:|---:|---:|---:|
| currituck | 1289 | 0.545 | 0.452 | +0.094 | 0.517 |
| horace | 642 | 0.773 | 0.916 | -0.143 | 0.606 |
| jennette | 710 | 0.537 | 0.504 | +0.032 | 0.410 |
| oakisland | 2545 | 0.505 | 0.444 | +0.061 | 0.537 |
| tmmc | 466 | 0.418 | 0.987 | -0.569 | 0.376 |

## Files

- `outputs/innovation/i_phys_loco_summary.json`
- `outputs/innovation/i_phys_loco_by_camera.csv`
