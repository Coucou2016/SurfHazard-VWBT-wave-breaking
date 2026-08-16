# BHI D_type revision

## Why the old D_type was identically zero

The original formula treated `D_type` as Shannon entropy of VWBT breaking-type
fractions. Each clip has **one** class label (Spilling / Plunging / Surging), so
`scripts/features/bhi.py` set `d_type = 0` whenever `breaking_type` was known.
That zeroed the λ3 term for all 9,000 BHI rows. Locked BHI mean **1.1401** is
therefore `cv_y + 0.3·g_gap + 0.25·o_offshore`.

## New definition (foam-pattern diversity)

Computed inside `compute_bhi_from_frames` from the foam masks already built for
CV_y / G_gap / O_offshore:

1. **Alongshore entropy** — bin the time-mean mask into 20 alongshore columns;
   Shannon entropy of foam-fraction mass, normalized by `log(20)`.
2. **Temporal entropy** — histogram of per-frame foam coverage (8 bins on [0,1]);
   Shannon entropy normalized by `log(8)`.

`D_type = 0.5 · (alongshore + temporal)`, range [0, 1].
A single VWBT class label is **not** used to zero this term.

## Sample sensitivity (not a 9,000-clip recompute)

- Sample size: **210** clips (target 30 per camera group).
- Locked 9,000-clip BHI mean (unchanged): **1.1401**.
- Sample mean D_type (new): **0.5077**
- Sample mean ΔBHI = λ3·D_type (λ3=0.2): **0.1015**
- Sample mean BHI old → new: **1.0595 → 1.1611**

| Camera group | n | mean D_type | mean ΔBHI | BHI old | BHI new |
|--------------|---|-------------|-----------|---------|---------|
| currituck | 30 | 0.5037 | 0.1007 | 1.2482 | 1.3490 |
| jennette | 30 | 0.5848 | 0.1170 | 0.6045 | 0.7214 |
| oakisland | 30 | 0.5235 | 0.1047 | 1.2388 | 1.3435 |
| horace | 30 | 0.5289 | 0.1058 | 0.8563 | 0.9621 |
| tmmc | 30 | 0.4839 | 0.0968 | 0.6078 | 0.7045 |
| huangcuo | 30 | 0.4809 | 0.0962 | 1.7313 | 1.8275 |
| xishawan | 30 | 0.4484 | 0.0897 | 1.1298 | 1.2195 |

A full 9,000-clip recompute is **blocked** (GPU/time). Do not replace locked BHI 1.1401
until that run is done. JSON details: `outputs/analysis/bhi_dtype_sensitivity.json`.
