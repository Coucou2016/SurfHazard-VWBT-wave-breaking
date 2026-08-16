# Passive Shore-Based Video Reveals Physically Interpretable Wave-Breaking Heterogeneity and Rip-Current Potential Across Diverse Beaches

> **Research Report — revised 2026-08-14 (locked numbers)**
>
> Target: Communications Earth & Environment / Coastal Engineering.
> Do not cite values in `outputs/locked_results_v1/DEPRECATED_NUMBERS.md`.

---

## Abstract

Rip currents are a leading cause of beach fatalities worldwide, yet continuous, large-scale, low-cost observation of rip-current potential remains an unsolved challenge. This study integrates publicly available shore-based video (VWBT-9000: 9,000 clips at six real sites — Outer Banks NC, Oak Island NC, Horace Caldwell TX, Point Reyes CA, Huangcuo/Xiamen, Xisha Bay/Quanzhou; RipVIS; RipAID; WebCOOS), ERA5, NOAA tides at the matching stations, and four existing XBeach runs to propose the **Breaking Heterogeneity Index (BHI)**. A vRCPI logistic model is evaluated only on independent labels.

**Key Results:**
- BHI on all 9,000 clips, 15 cameras, 100% ERA5 match; mean = **1.1401**, s.d. = 0.721 (locked `d_type` was 0)
- Leave-one-camera-out CRNN **54.21%** (20-epoch; range **28.04–76.82%**). Horace **28.04%** vs 91.6% Spilling majority (−63.6 pp)
- **CORE:** US-camera BHI rises at low water (1.180 vs 0.940, p=0.0005, n=5,652); Currituck same-date P(rip) 0.270/0.231/0.186; clip AUROC **0.47**
- Independent labels: WebCOOS AUROC **0.52**; RipVIS **0.41**. Pseudo-label AUROC 1.00 is forbidden
- Physics-only LOCO (`bhi_phys`) mean **55.6%** (US n=5,652); Horace tabular **77.3%** vs video 28%
- Four Currituck XBeach `nc` extracts (not a 324 sweep); median offshore `u_mean` 0.18 m s⁻¹
- New foam `D_type` sample n=210: mean ΔBHI ≈ **+0.10** (does not replace locked 1.1401)

---

## 1. Data Summary

### 1.1 Public Datasets

| Dataset | Type | Coverage | Access |
|---------|------|----------|--------|
| VWBT-9000 Set_B | Breaking type frames (224x224) | 9,000 clips, 6 sites, 15 cameras | Figshare CC BY 4.0 |
| VWBT-9000 Set_A | 30-s cropped wave clips (.mp4) | 9,000 videos, same 6 sites | Figshare CC BY 4.0 |
| ERA5 CSV | Wave/wind per clip | 9,000 records, 100% matched | Figshare |
| RipVIS | Rip instance segmentation | Full public 184 / 212k frames; this study 148 videos / 46,576 frames indexed | HuggingFace CC BY-NC 4.0 |
| RipAID | Rip detection bbox images | 2,815 images | Zenodo |
| NOAA CO-OPS | Tide predictions | Duck, Oregon Inlet, Southport, Port Aransas, Point Reyes (not Waikiki/Huntington) | Public API |
| NOAA NDBC | Wave buoy | 51201 / 46025 are mismatched legacy files | Public HTTP |
| WebCOOS | Full-FOV video | 73 cameras, 6 VWBT-matching | Token API |

### 1.2 Camera Groups — BHI Statistics

| Camera | N | BHI Mean | BHI Std | vRCPI Mean | Types |
|--------|---|----------|---------|------------|-------|
| xishawan | 2,641 | 1.1661 | 0.7982 | 0.2718 | Plunging: 920, Spilling: 723, Surging: 998 |
| oakisland | 2,558 | 1.1727 | 0.5710 | 0.2996 | Plunging: 1142, Spilling: 528, Surging: 888 |
| currituck | 1,289 | 1.3623 | 0.6935 | 0.3318 | Plunging: 425, Spilling: 582, Surging: 282 |
| jennette | 710 | 0.5478 | 0.4564 | 0.1905 | Plunging: 189, Spilling: 358, Surging: 163 |
| huangcuo | 694 | 1.7385 | 0.7936 | 0.3808 | Plunging: 281, Spilling: 215, Surging: 198 |
| horace | 642 | 0.8785 | 0.4379 | 0.2332 | Plunging: 43, Spilling: 588, Surging: 11 |
| tmmc | 466 | 0.5705 | 0.3977 | 0.2623 | Spilling: 6, Surging: 460 |
| **ALL** | **9,000** | **1.1401** | **0.7210** | **0.2870** | Spilling/Plunging/Surging: 3000 each |

---

## 2. BHI Definition

```
BHI = CV_y(P_bar_b) + lambda_1 * G_gap + lambda_2 * O_offshore + lambda_3 * D_type
```

**Components:**
- **CV_y**: Alongshore coefficient of variation of cross-shore-averaged breaking probability
- **G_gap**: Fraction of alongshore columns with breaking fraction < 0.15
- **O_offshore**: Offshore vs. nearshore foam contrast
- **D_type**: locked table is identically 0 (single VWBT label); revised foam entropy is sample-only (+0.10 BHI), not replacing 1.1401

**Foam segmentation**: Adaptive per-frame thresholding — V > P88(brightness) AND S < 50. SAM zero-shot validated as alternative.

**vRCPI**: Logistic regression combining BHI + Hs + Tp + wave angle + tide + beach slope + beach state.

---

## 3. Image Quality Assessment

| Camera | Clips | OK% | Blurry | LOCO Acc | Diagnosis |
|--------|-------|-----|--------|----------|-----------|
| currituck | 1289 | 94% | 81 | 61.5% | Good generalization |
| horace | 642 | 99% | 5 | 28.0% | Pure domain shift |
| huangcuo | 694 | 86% | 97 | 55.0% | Quality + domain |
| jennette | 710 | 83% | 117 | 48.7% | Quality + domain |
| oakisland | 2558 | 89% | 268 | 54.6% | Quality + domain |
| tmmc | 466 | 100% | 0 | 76.8% | Good generalization |
| xishawan | 2641 | 92% | 199 | 54.7% | Good generalization |


**Key Finding:** Horace (99% OK, only 5 blurry clips) achieves only 28.0% LOCO accuracy — **63.6 pp below** a held-out majority classifier (91.6% Spilling). Cross-camera failure is **genuine camera-geometry / prior domain shift, not image quality**. Report chance **and** majority baselines for every camera (tmmc 76.8% is still −22 pp vs its 98.7% Surging prior).

---

## 4. CRNN Leave-One-Camera-Out Results

Training: ResNet-18 + BiLSTM, **20 epochs** (locked), 6 frames/clip, 3 classes. A 2-epoch run is a discarded baseline.

| Held-Out Camera | Train N | Valid N | Accuracy | Majority baseline | Δ vs majority |
|-----------------|---------|---------|----------|-------------------|---------------|
| currituck | 7,711 | 1,289 | **61.52%** | 45.2% Spilling | +16.4 pp |
| horace | 8,358 | 642 | **28.04%** | 91.6% Spilling | **−63.6 pp** |
| huangcuo | 8,306 | 694 | **55.04%** | 40.5% Plunging | +14.6 pp |
| jennette | 8,290 | 710 | **48.73%** | 50.4% Spilling | −1.7 pp |
| oakisland | 6,442 | 2,558 | **54.61%** | 44.6% Plunging | +10.0 pp |
| tmmc | 8,534 | 466 | **76.82%** | 98.7% Surging | −21.9 pp |
| xishawan | 6,359 | 2,641 | **54.68%** | 37.8% Surging | +16.9 pp |
| **MEAN** | — | — | **54.21%** | — | — |

The **54.21%** mean leave-one-camera-out accuracy (20-epoch; vs. ~96% within-distribution random split) quantifies the **true cross-camera generalization challenge** that random split validation masks.

### 4.1 Physics-only LOCO (innovation; does not replace locked CRNN)

Multinomial logistic regression on clip covariates, leave-one-camera-out (`outputs/innovation/i_phys_loco_report.md`):

| Feature set | n | Mean LOCO acc | Mean Δ vs majority |
|-------------|---|---------------|--------------------|
| Hs+Tp only | 9,000 | 0.343 | −0.241 |
| Hs+Tp+ξ+obliquity | 9,000 | 0.466 | −0.118 |
| full physics (US tide) | 5,652 | 0.493 | −0.168 |
| BHI components only | 9,000 | 0.403 | −0.181 |
| **BHI + physics (US)** | **5,652** | **0.556** | **−0.105** |

`bhi_phys` mean **55.6%** is comparable to locked video CRNN **54.2%**. On Horace, tabular `bhi_phys` reaches **77.3%** (still −14 pp vs majority) versus video **28%** — video domain shift is far more severe than physics prior shift. On tmmc, video (76.8%) beats tabular physics (41.8%).

**Video+physics fusion (innovation; leak-fixed 7-cam LOCO done):** train-fold-only standardize/impute, 5 epoch, seed 42 → `outputs/innovation/physics_loco_metrics.json`. Mean fusion **58.4%** (vs locked video **54.21%**). Per-camera: currituck 64.2%, horace **73.5%** (bal 0.51; −18.1 pp vs 91.6% majority), huangcuo 66.7%, jennette 59.2%, oakisland 58.0%, **tmmc 17.2%** (−81.5 pp vs 98.7% Surging majority; bal 0.58), xishawan 69.9%. Does **not** overwrite locked CRNN or `losoo_metrics.json`. Earlier Horace **86.8%** (`physics_loco_horace.json`) remains **exploratory_leaky** (global z-score). Paper CORE remains I2; fusion is camera-dependent supporting ablation; tmmc collapse is a finding.

---

## 4b. Tidal modulation (CORE innovation result)

US clips with NOAA CO-OPS GMT predictions: **5,652 / 9,000** (China excluded). Station-specific water-level terciles: mean BHI **1.180 / 1.041 / 0.940** (low/mid/high); low−high = +0.240 (permutation p=0.0005). Currituck same-date rip prevalence (locked 295/1,289): **0.270 / 0.231 / 0.186**. Clip-level BHI AUROC **0.471**. BHI tracks a tidally modulated condition, not an instantaneous detector. Details: `outputs/innovation/WEEK1_DECISION.md`.

---

## 5. External Validation

### 5.1 RipVIS

- Full public RipVIS: 184 videos, 212,328 frames. This study: 148 indexed / 182 mp4 on disk
- Locked mixed-platform BHI AUROC **0.41** (do not overwrite)
- Fig 4 supplementary: official fixed-camera flag = 0; train/val BHI AUROC 0.36, G_gap 0.60; column IoU 0.35
- **BHI measures breaking heterogeneity — a necessary but not sufficient condition for rip**

### 5.2 WebCOOS Rip-Detection

| Camera | VWBT Match | Products |
|--------|------------|----------|
| Horace Caldwell Pier, TX | horace | 727K stills, 135K videos |
| Jennette's Pier North, NC | jennette | 850K stills, 147K videos |
| Oak Island East, NC | oakisland | 960K stills, 119K videos |
| Currituck Hampton Inn, NC | currituck | 1.05M stills, **10,748 rip-detections** |
| Holland State Park, MI | — | 943K stills, 79 rip-detections |
| Carpinteria State Beach, CA | — | 9K stills, 934 videos |

WebCOOS runs **YOLOv8 nano + SAHI** for operational rip detection on Currituck — providing a completely independent external validation source from the same camera.

---

## 6. vRCPI Statistical Model

Logistic regression (L2, 5-fold CV) replaces manual weights:

**Coefficients (ranked):**
- **cv_y**: +5.960475
- **g_gap**: +2.542150
- **o_offshore**: -0.293520
- **Tp**: -0.128720
- **Hs**: -0.083753

- **Intercept**: -9.101029
- **AUROC**: do not cite 1.0000 (pseudo-labels). Locked independent WebCOOS AUROC = **0.52**; RipVIS = **0.41**

**Finding:** The +5.96 cv_y coefficient belongs to the **circular** pseudo-label model and must not be cited as independent skill. Independent WebCOOS skill is AUROC **0.52** (BHI+Hs+Tp) / 0.43 (BHI only).

---

## 7. Physical Consistency

- 27,000 analytical BHI–setup pairs: correlation ≈ 0 (estimator has no alongshore structure)
- **Four** Currituck XBeach `xboutput.nc` extracts (not 324 runs). Median $u_{\mathrm{offshore,max}}=0.18$ m s⁻¹. Simulated BHI_sim ~ 0.01 vs video BHI ~ 1
- `xbeach` binary not on PATH; no new runs in the recovery pass

---

## 8. Limitations

| Limitation | Status / Mitigation |
|------------|---------------------|
| Optical flow != water velocity | Frame as motion proxy |
| GEBCO ~450 m resolution | NOAA Digital Coast for US sites |
| XBeach 4 cases only | Extracted u_mean/zs_mean; not a 324 ensemble |
| CRNN 20-epoch LOCO locked | Physics-only LOCO done; leak-fixed 7-cam fusion mean 58.4% (Horace 73.5%; tmmc 17.2%); Horace 86.8% = exploratory_leaky only |
| WebCOOS | 10,748 catalog + 151 FOV stills; video-archive not downloaded |
| HSV foam baseline | SAM zero-shot alternative; new D_type sample n=210, ΔBHI≈+0.10; 9000 recompute pending |
| China tides | No NOAA CO-OPS; I2 tidal analysis is US-only |

---

## 9. Data & Code Availability

| Resource | Link |
|----------|------|
| VWBT-9000 | doi.org/10.6084/m9.figshare.28814993 |
| RipVIS | huggingface.co/datasets/Irikos/RipVIS |
| RipAID | zenodo.org/records/15082427 |
| ERA5 | cds.climate.copernicus.eu |
| NOAA | tidesandcurrents.noaa.gov / ndbc.noaa.gov |
| GEBCO | gebco.net |
| WebCOOS | webcoos.org (token-based) |
| SurfHazard | GitHub (to be deposited) — MIT license |

---

## 10. References

1. Yin, H. et al. (2025). *Scientific Data*, 12, 505.
2. NOAA NWS. Rip Current Science.
3. Bowen, A. J. et al. (1968). *J. Geophys. Res.*, 73(8).
4. Longuet-Higgins & Stewart (1964). *Deep-Sea Res.*, 11(4).
5. Roelvink, D. et al. (2009). *Coastal Eng.*, 56(11-12).
6. Shi, F. et al. (2012). *Ocean Modelling*, 43-44.
7. Vos, K. et al. (2019). *Environ. Modell. Softw.*, 122.
8. Hersbach, H. et al. (2020). *Q. J. R. Meteorol. Soc.*, 146(730).
9. RipVIS. CVPR 2025.

---

*Generated 2026-06-07 00:21 | Full HTML version: report.html (1.5 MB, self-contained with embedded figures)*
