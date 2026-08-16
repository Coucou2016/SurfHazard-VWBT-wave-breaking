# When wave-breaking classifiers leave the camera: domain shift, physical label mismatch, and scale limits for rip-current inference

**Target journal (preferred):** *Environmental Modelling & Software* (methods / evaluation-led) or *Coastal Engineering* (I2 process-led).  
**Genre:** diagnostic / deployment-validity benchmark (not a SOTA rip detector).  
**Authors:** [TBD]  
**Status:** Full coherent draft aligned with `outputs/innovation/paper_framework.md` (2026-08-16). Primary numbers from `outputs/locked_results_v1/` and innovation CORE/fusion reports. Forbidden numbers: `outputs/locked_results_v1/DEPRECATED_NUMBERS.md`.

**One-sentence argument.** In shore-video nearshore monitoring, we show that breaking heterogeneity is tidally organized yet camera-dependent visual breaker classification and physics fusion do not yield uniform cross-camera or event-scale rip inference, using VWBT leave-one-camera-out (LOCO), NOAA-tide joins, Iribarren audits, and independent WebCOOS/RipVIS tests — with boundaries set by China-tide absence, a 7-camera analysis subset of VWBT’s 15 cameras / 6 sites, and leak-safe evaluation only.

**Terminology ledger (canonical).** VWBT; BHI (locked mean **1.1401**); CRNN LOCO mean **54.21%**; Horace **28.04%**; WebCOOS AUROC **0.52**; RipVIS AUROC **0.41**; I2 CORE (BHI low/high **1.180/0.940**; Currituck P(rip) **0.270/0.231/0.186**; clip AUROC **0.471**); ξ₀ / Iribarren audit; leak-fixed fusion mean **~58.4%** (Horace clean **73.5%**; tmmc **17.2%**); Horace leaky **86.8%** = exploratory only.

---

## Abstract

Shore-based video is a continuous coastal observation resource, but computer-vision skill on breaker labels does not by itself establish transferable process inference for rip-current potential. We treat validation as three distinct questions — camera transfer (domain), visual versus hydraulic breaker taxonomies (construct), and condition-scale heterogeneity versus instantaneous rip discrimination (scale) — on the public VWBT collection (9,000 clips; 15 cameras at six sites) with a 7-camera-group LOCO analysis subset, NOAA CO-OPS tide joins for United States cameras, and independent WebCOOS / RipVIS labels. Locked Breaking Heterogeneity Index (BHI) mean is **1.1401**. A ResNet-18 + BiLSTM CRNN reaches leave-one-camera-out mean accuracy **54.21%** (Horace **28.04%** versus a **91.6%** held-out Spilling prevalence benchmark). On 5,652 US clips, pooled BHI is higher at low than high water-level terciles (**1.180** vs **0.940**, Δ **+0.240**); a camera-day cluster bootstrap (5,000 resamples of 262 camera-days) yields 95% CI **[0.105, 0.369]** for that Δ (two-sided *p* ≈ 0.0004), while a naïve clip-level permutation (*p* = 0.0005) is retained only as a sensitivity. At Currituck, the fraction of clips carrying a positive same-date rip-catalog label decreases across low/mid/high terciles (**0.270 / 0.231 / 0.186**); that date-level indicator is not an instantaneous rip observation. Clip-level BHI AUROC remains **0.471**; locked external rip discrimination stays near chance (WebCOOS **~0.52**; RipVIS **~0.41**). An Iribarren audit finds **zero** clips with ξ₀ ≥ 2 (max ξ₀ = 1.07). A leak-fixed 5-epoch video+physics fusion run attains an unweighted seven-group mean of **~58.4%** (Horace **73.5%**; tmmc **17.2%**); because the locked video benchmark used 20 epochs, the **58.4%** versus **54.21%** contrast is descriptive rather than a matched ablation. The contribution is a validity envelope for shore-video ML, not a detector claim: tide-associated BHI structure does not license event-scale rip inference, and physics fusion is not a camera-invariant remedy for domain shift.

---

## 1. Introduction

Shore-mounted cameras already watch many recreational beaches. The frames encode wave breaking, foam structure, and, indirectly, setup patterns that matter for rip-current circulation (Pitman et al., 2016; Castelle et al., 2016). Agencies and researchers therefore treat continuous video as a candidate observation system for nearshore hazard context, complementary to coarse forecasts and sparse in-situ sensors (Dusek and Seim, 2013; Casper et al., 2024; Dusek et al., 2019; Sun et al., 2025).

Computer vision has made rapid progress on related tasks. Region-based and flow-based rip detectors, mobile real-time systems, and instance-segmentation benchmarks report strong within-source skill (de Silva et al., 2021; Mori et al., 2022; McGill and Ellis, 2022; Zhu et al., 2022; Khan et al., 2025; Dumitriu et al., 2025; Rampal et al., 2022). Parallel work classifies breaker morphology from video or infrared imagery and, more recently, adapts wave-by-wave breaking identification across sites with transfer learning and human-in-the-loop correction (Buscombe and Carini, 2019; Sáez et al., 2021, 2026; Yin et al., 2025; Robertson et al., 2026). Controlled flume studies further show that breaker-type classifiers can be highly accurate when domain shift is limited (Robertson et al., 2026). Honest coastal video–ML evaluations also document failure on unseen conditions as a scientific result rather than a footnote (van der Grinten et al., 2025).

These advances leave three validation questions open, and they are not the same question. First, does a visual breaker classifier trained on other cameras transfer when an entire camera is held out (domain mismatch)? Second, do public visual Spilling / Plunging / Surging labels coincide with hydraulic Iribarren regimes (construct mismatch)? Third, does a video index of alongshore breaking heterogeneity that tracks tidal condition also discriminate instantaneous rip presence at clip or video scale (scale mismatch)? Tide-dependent foam and breaking distributions are already documented on individual beaches (Yin et al., 2024; Bruneau et al., 2009, 2014). The outstanding claim is therefore not that tides affect breaking, but whether condition-scale structure licenses event-scale rip inference from the same optical cue.

Here we assemble a diagnostic multi-test on VWBT and independent rip sets. We report leave-one-camera-out CRNN accuracy against chance and majority baselines; tide-conditioned BHI and same-date Currituck rip prevalence; locked WebCOOS and RipVIS AUROCs; an Iribarren label audit; and leak-safe physics-informed fusion under the same camera-held-out protocol. The contribution is a deployment-validity benchmark organized around the three mismatches above, in the spirit of site-extrapolation evaluation in environmental modelling (Shi and Cai, 2025). We do not claim a state-of-the-art rip detector.

---

## 2. Data and evaluation design

### 2.1 VWBT and the 7-camera analysis subset

VWBT provides 9,000 thirty-second clips (Set_B: 60 frames at 224×224) with visual Spilling / Plunging / Surging labels, balanced 3,000 / 3,000 / 3,000 by construction, from **15 cameras at six sites** (Yin et al., 2025). Bundled ERA5 Hs and Tp match every clip. Figshare packs A–F map to Outer Banks and Oak Island (North Carolina), Horace Caldwell Pier (Texas), Point Reyes (California), Huangcuo (Xiamen), and Xisha Bay (Quanzhou); they are not Bondi / Manly / Waikiki / Huntington / Norderney geographies.

**Table 1.** Camera groups used in this study (n = clips).

| Pack | Place | Camera group(s) | n |
|------|-------|-----------------|--:|
| A | Outer Banks, NC, USA | currituck; jennette | 1,289; 710 |
| B | Oak Island, NC, USA | oakisland | 2,558 |
| C | Port Aransas, TX, USA | horace | 642 |
| D | Point Reyes, CA, USA | tmmc | 466 |
| E | Huangcuo, Xiamen, China | huangcuo | 694 |
| F | Xisha Bay, Quanzhou, China | xishawan | 2,641 |
| **Total** | | **15 cameras → 7 LOCO groups** | **9,000** |

Leave-one-camera-out experiments collapse multiple physical cameras that share a site label into seven held-out **groups** (Table 1). Methods wording is intentional: VWBT’s published corpus is 15 cameras / 6 sites; our LOCO panel is a **7-group analysis subset**. Image QA flags blur and exposure; 8,205 / 9,000 clips (91.2%) pass.

### 2.2 Independent rip sets

WebCOOS / WebCAT provides operational shore cameras and, at Currituck, detection products used to build same-date rip presence on 1,289 VWBT Currituck clips (**295** positives; locked construction) (Dusek et al., 2019). RipVIS supplies mixed-platform instance masks; locked video-level evaluation uses the public corpus under the study’s indexing (Dumitriu et al., 2025). These sources are not interchangeable with cropped VWBT breaker clips (cropped clip ≠ full FOV ≠ drone nadir).

### 2.3 Validation hierarchy and majority baselines

We distinguish four levels: (L1) within-source / random-split classification (reported only as context; not the claim); (L2) camera-held-out visual CRNN LOCO; (L3) physics-only and video+physics LOCO with train-fold standardization; (L4) external rip falsification on independent labels. For every LOCO camera we report **chance (33%)** and an **oracle held-out prevalence** benchmark (majority class of the held-out labels themselves — a diagnostic prior, not a deployable baseline known before seeing target labels). Absolute accuracy without that benchmark is not interpreted as success when class priors are extreme (e.g., Horace Spilling **91.6%**; tmmc Surging **98.7%**). Balanced accuracy is reported alongside raw accuracy for fusion cameras with skewed priors.

### 2.4 Breaking Heterogeneity Index and tides

Foam is segmented with adaptive HSV (value above the 88th percentile and low saturation). Locked BHI is

\[
\mathrm{BHI} = CV_y(\bar{P}_b) + \lambda_1 G_{\mathrm{gap}} + \lambda_2 O_{\mathrm{offshore}} + \lambda_3 D_{\mathrm{type}},
\]

with λ₁ = 0.3, λ₂ = 0.25, λ₃ = 0.2. In the locked 9,000-clip table, *D*_type = 0 for every row (entropy was zeroed when a single VWBT class label was present). Locked mean BHI **1.1401** (s.d. 0.721) is therefore *CV*_y + 0.3 *G*_gap + 0.25 *O*_offshore. A revised foam-pattern entropy on a sample does not replace the locked table (mean ΔBHI ≈ +0.10 on n = 210; Paper 2).

United States clips are joined to station-specific NOAA CO-OPS **predicted** water levels (MLLW, hourly, GMT; Duck 8651370, Oregon Inlet 8652587, Southport 8659084, Port Aransas 8775237, Point Reyes 9415020). **n = 5,652** US clips enter I2; China cameras (**3,335** clips) have no CO-OPS station and are excluded from tide analyses (5,652 + 3,335 = 8,987; **13** US clips lack a successful tide join). Tides are predictions, not verified water-level observations. The Currituck **same-date** variable is a UTC-date-level catalog indicator copied to all Currituck clips on dates with ≥1 WebCOOS rip detection; it is used only as a coarse condition-scale concordance check, **not** as instantaneous rip presence. Cluster-aware I2 inference uses camera-day resampling and MixedLM with camera random intercepts (`scripts/analysis/i2_cluster_significance.py`); clip-level Mann–Whitney / permutation *p*-values are archived sensitivities.

### 2.5 Iribarren audit

Offshore Iribarren number ξ₀ = tanβ / √(*H*₀/*L*₀) uses ERA5 Hs as *H*₀. Per-camera foreshore slope tanβ\* is inverted on a grid (0.01–0.20) by maximizing 3-class Cohen’s κ against VWBT labels. We treat the exercise as a **construct audit**, not as a skill claim for ξ₀ as a classifier.

### 2.6 Fusion arms

Physics covariates include Hs, Tp, η, tide phase, camera-specific ξ₀, and obliquity. Arms: (i) locked video CRNN (ResNet-18 + BiLSTM, 20 epochs); (ii) multinomial logistic physics-only LOCO on US clips; (iii) video+physics fusion with a physics MLP head, **train-fold-only** standardize and median impute, 5 epochs, seed 42, all seven cameras. An earlier Horace-only fusion run that used **global** physics z-scores (held-out leakage) is retained only as an exploratory sensitivity (**86.8%**) and is excluded from primary tables.

**Figure 1** (`outputs/figures/fig1_study_framework.png`) summarizes the three-mismatch spine and workflow. Supporting methods panels (`fig2_breaking_phase_space.png`, `fig3_bhi_extraction.png`) show ERA5 Hs/Tp phase space and the foam-mask / alongshore profile underlying *CV*_y and *G*_gap; they are embedded in the HTML companion as Methods Figures M1–M2 and do not renumber Results Figures 2–6.

---

## 3. Results

### 3.1 Overview: BHI varies across cameras

Locked camera-group mean BHI (n in parentheses): huangcuo 1.74 (694), currituck 1.36 (1,289), oakisland 1.17 (2,558), xishawan 1.17 (2,641), horace 0.88 (642), tmmc 0.57 (466), jennette 0.55 (710). Breaker-type counts are balanced by construction; BHI is not a type classifier. Subsequent subsections test transfer, tidal organization, external rip ranking, construct equivalence, and physics fusion.

### 3.2 I1 — Camera-held-out domain dependence

**Table 2.** Leave-one-camera-out CRNN (20 epochs, locked) versus held-out majority baseline (`outputs/innovation/i1_camera_panel.csv`).

| Held out | n | LOCO acc. | Majority type (share) | Majority baseline | Δ vs majority |
|----------|--:|----------:|------------------------|------------------:|--------------:|
| tmmc | 466 | 76.82% | Surging (98.7%) | 98.7% | −21.9 pp |
| currituck | 1,289 | 61.52% | Spilling (45.2%) | 45.2% | +16.4 pp |
| huangcuo | 694 | 55.04% | Plunging (40.5%) | 40.5% | +14.6 pp |
| xishawan | 2,641 | 54.68% | Surging (37.8%) | 37.8% | +16.9 pp |
| oakisland | 2,558 | 54.61% | Plunging (44.6%) | 44.6% | +10.0 pp |
| jennette | 710 | 48.73% | Spilling (50.4%) | 50.4% | −1.7 pp |
| horace | 642 | **28.04%** | Spilling (91.6%) | 91.6% | **−63.6 pp** |
| **Mean** | — | **54.21%** | — | — | — |

Horace is 99.2% QA-OK yet **28.04%** accurate — 63.6 pp below a majority classifier and below 33% chance. tmmc’s **76.82%** exceeds chance but remains 21.9 pp below its Surging prior; it is not a success under the majority baseline. Camera-mean brightness, value, and sky fraction track LOCO better than QA pass rate across n = 7 groups (descriptive only; Horace vs rest sky-fraction AUROC 0.87). **Figure 2** (`fig_i1_domain_shift.png`) shows per-camera LOCO versus majority and view covariates.

### 3.3 I2a CORE — Tide-conditioned BHI

On US clips with CO-OPS predictions (**n = 5,652**), station-specific water-level terciles yield mean BHI **1.180** (low) / **1.041** (mid) / **0.940** (high). Low−high = **+0.240** (*n*_low = 1,888, *n*_high = 1,869). Because clips recur within cameras and days, we treat camera-day as the primary resampling unit: cluster bootstrap of the low−high Δ over **262** camera-days (*n*_boot = 5,000) gives mean Δ **0.239** with 95% CI **[0.105, 0.369]** (two-sided *p* ≈ 0.0004). MixedLM with camera random intercepts recovers a low-versus-high fixed effect of **+0.229** (*p* ≪ 10⁻³⁰); Group Var collapsed near zero under this specification, so the camera-day bootstrap is the preferred uncertainty statement. A day-aggregated Spearman of mean BHI versus mean η (*n* = 351 camera-days) is weak and non-significant (ρ = **−0.042**, *p* = 0.43), underscoring that the claim is a **tercile contrast**, not a continuous monotonic association at the day scale. Naïve clip-level permutation (*p* = 0.0005, *n*_perm = 2,000) and Mann–Whitney remain archived sensitivities only. Phase bins show the same sign (low water **1.286** vs high water **0.938**). Per-camera low−high ΔBHI is positive at most US cameras (largest at oakisland_east **+0.452**; smallest at currituck_hampton_inn **+0.038**).

On Currituck, the fraction of clips carrying a positive same-date rip-catalog label (locked construction **295 / 1,289**) is **0.270 / 0.231 / 0.186** in low / mid / high terciles — a date-level concordance pattern, not instantaneous prevalence. **Figure 3** (`fig_i2_tidal_modulation.png`) summarizes BHI and that date-level fraction against tide.

### 3.4 I2b CORE — Scale-mismatch falsification

Clip-level BHI AUROC on Currituck same-date labels is **0.471** (0.552 inside the low-tide tercile). Locked independent protocols remain near chance: WebCOOS BHI+Hs+Tp AUROC **0.52** (BHI alone 0.43); RipVIS mixed-platform video-level BHI AUROC **0.41** (do not replace with supplementary FOV-still or *G*_gap figures). ±30 min matching is not monotonic (mid prevalence 0.172 > low 0.088). The operational detection catalog versus Duck background hours is slightly ebb-heavy (0.279 vs 0.242), not low-water-heavy, and is **not** the CORE claim.

**Table 3.** External / clip-scale rip discrimination (primary locked + I2 clip AUROC).

| Protocol | Metric | Value | Role |
|----------|--------|------:|------|
| Currituck same-date, BHI | AUROC | **0.471** | I2 scale mismatch |
| WebCOOS Currituck, BHI+Hs+Tp | AUROC | **0.52** | Locked L4 |
| RipVIS video-level BHI | AUROC | **0.41** | Locked L4 |
| RipVIS foam-gap vs mask (supp.) | IoU / prec / rec | 0.35 / 0.43 / 0.74 | Geometry audit |

Interpretation in Results language: BHI and the date-level Currituck catalog indicator share a tidal-tercile pattern, but BHI does not rank which clip is the rip. **Figure 4** (`fig4_bhi_ripvis_spatial.png`) shows the RipVIS spatial gap-versus-mask audit (mean IoU **0.35**; precision-at-gap **~0.43**; recall-at-gap **0.74**). Precision is flat (~0.42–0.44) across thresholds 0.05–0.30 while recall rises 0.37 → 0.93: over-call is structural (`fig_i4_geometry_audit.png`, supplement).

### 3.5 I3 — Construct mismatch (Iribarren audit)

Camera-inverted tanβ\* lies in **0.055–0.080**. Pooled 3-class accuracy is **0.498** (κ = 0.246). **No clip** is assigned Iribarren Surging: max ξ₀ = **1.07**, and **zero** clips reach ξ₀ ≥ 2. Point Reyes is 460/466 VWBT-Surging regardless. Wave steepness versus ordinal type remains physically signed (Spearman ρ = −0.32). Visual VWBT Surging and Battjes surging are therefore not interchangeable labels (**Figure 5**, `fig_i3_iribarren.png`).

### 3.6 Fusion — Camera-dependent, not uniform

Physics-only multinomial logistic LOCO on US covariates (*n* = 5,652) reaches mean accuracy **55.6%**, comparable to locked video **54.21%**. Horace tabular accuracy is **77.3%** versus video **28.04%** (still below the 91.6% Spilling majority). tmmc remains video-led (0.768 vs 0.418). Waves-only LOCO is near chance (0.343).

Leak-fixed video+physics fusion (7 cameras × 5 epochs, seed 42; train-fold standardize/impute) yields mean accuracy **~58.4%** (**Table 4**; **Figure 6**, `fig_i5_physics_fusion.png`). Horace clean fusion is **73.5%** (balanced accuracy 0.51; **−18.1 pp** vs majority). tmmc collapses to **17.2%** (**−81.5 pp** vs majority; balanced 0.58). Fusion does **not** overwrite locked video means. The exploratory Horace fusion **86.8%** (global z-score leakage) is appendix-only.

**Table 4.** Leak-fixed fusion LOCO (5 epochs, seed 42).

| Camera | Fusion acc. | Balanced | Majority | Δ vs maj. (pp) | n |
|--------|------------:|---------:|---------:|---------------:|--:|
| currituck | 0.642 | 0.669 | 0.452 | +19.1 | 1,289 |
| horace | **0.735** | 0.510 | 0.916 | **−18.1** | 642 |
| huangcuo | 0.667 | 0.675 | 0.405 | +26.2 | 694 |
| jennette | 0.592 | 0.492 | 0.504 | +8.7 | 710 |
| oakisland | 0.580 | 0.595 | 0.446 | +13.4 | 2,558 |
| tmmc | **0.172** | 0.580 | 0.987 | **−81.5** | 466 |
| xishawan | 0.699 | 0.701 | 0.378 | +32.1 | 2,641 |
| **Mean** | **0.584** | — | — | — | — |

Approved framing: under the leak-fixed 5-epoch protocol, video–physics fusion attained an unweighted seven-group mean of **~58.4%**, but performance was strongly domain dependent (Horace **73.5%**, balanced accuracy **0.51**, still **−18.1 pp** vs its **91.6%** held-out Spilling prevalence; tmmc **17.2%**, balanced **0.58**, **−81.5 pp** vs majority). Because the locked video benchmark used a different 20-epoch schedule, the **58.4%** versus **54.21%** contrast is descriptive and is not interpreted as a controlled estimate of fusion benefit. Matched same-epoch video-only versus fusion ablations across all seven groups remain **待补充**. Added physical variables therefore cannot be read as a camera-invariant remedy for visual domain shift.

---

## 4. Discussion

### 4.1 Three mismatches as one validity envelope

The results cohere if read as three mismatches rather than as four unrelated negatives. **Domain mismatch:** zero-shot camera transfer on VWBT is far harder than within-source classification; majority baselines reverse the naive ranking of Horace versus tmmc. Sáez et al. (2026) show that *target-domain* transfer learning with human-in-the-loop correction can restore breaking-identification skill; our protocol asks the complementary *zero-shot LOCO* question and finds that appearance/prior shift dominates blur QA. **Construct mismatch:** VWBT Surging never enters the Iribarren surging regime under camera-inverted slopes inside a Duck foreshore band (Battjes, 1974). Calling visual labels “wrong” is unnecessary; they are **not equivalent** to ξ₀ classes. **Scale mismatch:** Yin et al. (2024) already occupy the claim that tidal cycle modulates breaking distributions; Sun et al. (2025) further document nonlinear environmental controls (including water level) on low-energy rip currents in a southern China headland setting — process context, not validation of BHI. Our I2 CORE result is the falsification that the same optical heterogeneity, while showing a robust low-versus-high water BHI contrast under camera-day clustering, does not yield reliable clip- or video-scale rip *ranking* (AUROC 0.41–0.52). The same-date Currituck pattern is date-level concordance only.

### 4.2 Fusion as conditional complementary information

Physics-only LOCO matching video mean accuracy, and Horace’s partial tabular rescue, are consistent with view geometry and class prior mattering for zero-shot transfer — but the present arms do not identify a unique causal failure hierarchy. Fusion then supplies a descriptive mean under leak-safe LOCO while redistributing errors (tmmc collapse). Reporting the full seven-camera panel, balanced accuracy, and oracle held-out prevalence deltas is required; cherry-picking Horace, or the leaky **86.8%** pilot, would mis-state the envelope.

### 4.3 Implications for coastal-video ML evaluation

For *Environmental Modelling & Software*-style contributions, the reusable product is an evaluation checklist: (i) publish chance and majority baselines for every held-out site/camera; (ii) separate domain, construct, and scale tests; (iii) standardize covariates on the train fold only; (iv) keep independent AUROC protocols frozen when supplementary FOV or geometry audits look more optimistic; (v) treat ML failure on unseen cameras as a primary result when that is the operational question (van der Grinten et al., 2025; Shi and Cai, 2025). Agencies can monitor heterogeneity cheaply; they should not replace lifeguard or forecast products with BHI until same-camera, full-FOV, velocity-referenced tests clear a pre-registered skill bar.

### 4.4 Limitations

- Optical foam is not water velocity; cropped VWBT clips remove alongshore context that defines many rip cells.
- I2 uses US NOAA predictions only; China cameras are out. Clip-level permutation / Mann–Whitney overstate independence; camera-day cluster bootstrap and MixedLM are reported in §3.3 (`i2_cluster_significance.*`). Day-aggregated continuous Spearman is non-significant — the claim is a tercile contrast.
- Same-date Currituck labels are date-level catalog indicators, not instantaneous rip presence.
- Locked *D*_type = 0; operational locked BHI is therefore a three-component optical index; full BHI recompute is deferred.
- LOCO uses seven camera **groups**, not fifteen individually held-out sensors.
- Fusion used 5 epochs (seed 42) vs locked video 20 epochs; matched same-epoch ablations are 待补充.
- XBeach four-case extracts (BHI_sim ≪ video BHI) illustrate process scale mismatch but are not a calibrated ensemble; “324 cases” were never executed as a sweep.
- WebCOOS video-archive time series and China tides (e.g., FES2014) are Paper 2.
- Missing figure panels noted by external review (cluster-aware I2 forest plot; matched video↔fusion paired bars) remain 待补充.

---

## 5. Conclusions

Camera extrapolation is a stricter test than within-domain breaker classification: locked CRNN LOCO mean **54.21%**, with Horace **28.04%** against a **91.6%** oracle held-out Spilling prevalence. BHI shows a reproducible low-versus-high water contrast on US cameras (**1.180** vs **0.940**; camera-day bootstrap 95% CI **[0.105, 0.369]**), and Currituck same-date catalog-label fractions follow **0.270 / 0.231 / 0.186**. That structure does not yield reliable instantaneous rip discrimination (clip AUROC **0.471**; WebCOOS **~0.52**; RipVIS **~0.41**). Leak-fixed physics fusion is domain-dependent (**~58.4%** mean under a 5-epoch schedule; Horace **73.5%**; tmmc **17.2%**), and visual VWBT labels are not interchangeable with Iribarren regimes without audit. **Boundary:** US-tide subset; 7-camera-group LOCO panel; leak-safe metrics only; no SOTA detector claim.

---

## 6. Data availability

- VWBT-9000: https://doi.org/10.6084/m9.figshare.28814993 (Yin et al., 2025; *Scientific Data* descriptor DOI 10.1038/s41597-025-06005-5)
- RipVIS: https://huggingface.co/datasets/Irikos/RipVIS
- WebCOOS: https://webcoos.org/ (registration)
- ERA5: https://cds.climate.copernicus.eu/
- NOAA CO-OPS: public APIs

## 7. Code availability

Analysis scripts live in this repository (`scripts/`, `outputs/innovation/`). Public snapshot: https://github.com/Coucou2016/SurfHazard-VWBT-wave-breaking (no raw data or secrets). Do not commit `accounts/.env`.

---

## References

Battjes, J. A. (1974). Surf Similarity. *Coastal Engineering Proceedings*, 1(14), 26. https://doi.org/10.9753/icce.v14.26

Bruneau, N., Castelle, B., Bonneton, P., Pedreros, R., Almar, R., Bonneton, N., … Capo, S. (2009). Field observations of an evolving rip current on a meso-macrotidal well-developed inner bar and rip morphology. *Continental Shelf Research*, 29, 1650–1662. https://doi.org/10.1016/j.csr.2009.05.005

Bruneau, N., Bertin, X., Castelle, B., & Bonneton, P. (2014). Tide-induced flow signature in rip currents on a meso-macrotidal beach. *Ocean Modelling*, 74, 53–59. https://doi.org/10.1016/j.ocemod.2013.12.002

Buscombe, D., & Carini, R. J. (2019). A data-driven approach to classifying wave breaking in infrared imagery. *Remote Sensing*, 11(7), 859. https://doi.org/10.3390/rs11070859

Casper, A., Nuss, E. S., Baker, C. M., Moulton, M., & Dusek, G. (2024). Assessing NOAA rip-current hazard likelihood predictions: Comparison with lifeguard observations and parameterizations of bathymetric and transient rip-current types. *Weather and Forecasting*, 39(7), 1045–1063. https://doi.org/10.1175/WAF-D-23-0181.1

Castelle, B., Scott, T., Brander, R. W., & McCarroll, R. J. (2016). Rip current types, circulation and hazard. *Earth-Science Reviews*, 163, 1–21. https://doi.org/10.1016/j.earscirev.2016.09.008

de Silva, A., Mori, I., Dusek, G., Davis, J., & Pang, A. (2021). Automated rip current detection with region based convolutional neural networks. *Coastal Engineering*, 166, 103859. https://doi.org/10.1016/j.coastaleng.2021.103859

Dumitriu, A., Tatui, F., Miron, A., Ralhan, A., Ionescu, R. T., & Timofte, R. (2025). RipVIS: Rip currents video instance segmentation benchmark for beach monitoring and safety. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 3427–3437). https://doi.org/10.1109/cvpr52734.2025.00325

Dusek, G., & Seim, H. (2013). A probabilistic rip current forecast model. *Journal of Coastal Research*, 29(4), 909–925. https://doi.org/10.2112/JCOASTRES-D-12-00118.1

Dusek, G., et al. (2019). WebCAT: Piloting the development of a web camera coastal observing network for diverse applications. *Frontiers in Marine Science*, 6, 353. https://doi.org/10.3389/fmars.2019.00353

Khan, A. H., de Silva, A., Palinkas, J., Dusek, G., Davis, J., & Pang, A. (2025). RipFinder: real-time rip current detection on mobile devices. *Frontiers in Marine Science*, 12, 1549513. https://doi.org/10.3389/fmars.2025.1549513

McGill, S. P., & Ellis, J. T. (2022). Rip current and channel detection using surfcams and optical flow. *Shore & Beach*, 90(1), 50–58. https://doi.org/10.34237/1009015

Mori, I., de Silva, A., Dusek, G., Davis, J., & Pang, A. (2022). Flow-based rip current detection and visualization. *IEEE Access*, 10, 6483–6495. https://doi.org/10.1109/ACCESS.2022.3140340

Pitman, S., Gallop, S. L., Haigh, I. D., Masselink, G., & Ranasinghe, R. (2016). Wave breaking patterns control rip current flow regimes and surfzone retention. *Marine Geology*, 382, 176–190. https://doi.org/10.1016/j.margeo.2016.10.016

Rampal, N., Shand, T., Wooler, A., & Rautenbach, C. (2022). Interpretable deep learning applied to rip current detection and localization. *Remote Sensing*, 14(23), 6048. https://doi.org/10.3390/rs14236048

Robertson, I., Alvaro, A., Verma, S., Jones, B., Levy, J., Gokdepe, M., & Huang, Z. (2026). Autonomous classification of wave breaker type in a large wave flume. *Coastal Engineering*, 204, 104902. https://doi.org/10.1016/j.coastaleng.2025.104902

Sáez, F. J., Catalán, P. A., & Valle, C. (2021). Wave-by-wave nearshore wave breaking identification using U-Net. *Coastal Engineering*, 170, 104021. https://doi.org/10.1016/j.coastaleng.2021.104021

Sáez, F. J., Catalán, P. A., Valle, C., Bak, A. S., Flores, R. P., Fournier, J., & Veliz, K. (2026). A generalized method based on transfer learning and human-in-the-loop for wave-by-wave identification of nearshore wave breaking patterns. *Coastal Engineering*, 206, 104954. https://doi.org/10.1016/j.coastaleng.2026.104954

Shi, H., & Cai, X. (2025). Extrapolability improvement of machine learning-based evapotranspiration models via domain-adversarial neural networks. *Environmental Modelling & Software*, 187, 106383. https://doi.org/10.1016/j.envsoft.2025.106383

Sun, Y., Bian, X., Liu, L., Zhu, D., & Li, Z. (2025). Comprehensive assessment of the effects of environmental factors on low-energy rip currents. *Journal of Geophysical Research: Oceans*, 130(4), e2024JC022214. https://doi.org/10.1029/2024JC022214

van der Grinten, R. M., Christiaanse, J. C., Reniers, A. J. H. M., Taal, M. D., Figlus, J., & Antolínez, J. A. Á. (2025). Wave runup extraction on dissipative beaches: New video-based methods. *Coastal Engineering*, 200, 104757. https://doi.org/10.1016/j.coastaleng.2025.104757

Yin, H., Cai, F., Qi, H., Jiang, C., Liu, J., Cao, H., Sun, Q., & Xiao, J. (2024). Analysis of tidal cycle wave breaking distribution characteristics on a low-tide terrace beach using video imagery segmentation. *Remote Sensing*, 16(24), 4616. https://doi.org/10.3390/rs16244616

Yin, H., Cai, F., Qi, H., Zheng, J., Hui, Z., Wu, C., Liu, G., & Chen, S. (2025). A video dataset for nearshore wave breaking type classification. *Scientific Data*, 12, 1722. https://doi.org/10.1038/s41597-025-06005-5

Zhu, D., et al. (2022). YOLO-Rip: A modified lightweight network for rip currents detection. *Frontiers in Marine Science*, 9, 930478. https://doi.org/10.3389/fmars.2022.930478

---

## Number freeze (claim → evidence)

| Claim | Number | Evidence | Status |
|-------|--------|----------|--------|
| BHI mean | 1.1401 | locked | supported |
| CRNN LOCO mean | 54.21% | locked | supported |
| Horace LOCO | 28.04% vs maj. 91.6% | locked + I1 panel | supported |
| WebCOOS AUROC | 0.52 | locked | supported |
| RipVIS AUROC | 0.41 | locked | supported |
| I2 BHI low/high | 1.180 / 0.940 | i2_tidal_summary | supported |
| Currituck P(rip) | 0.270 / 0.231 / 0.186 | i2_tidal_summary | supported |
| Clip BHI AUROC | 0.471 | i2_tidal_summary | supported |
| ξ₀ audit | 0 clips ≥ 2; max 1.07; acc ~0.50 | I3 | supported |
| Physics-only LOCO | 55.6% | i_phys | supported |
| Fusion mean / Horace / tmmc | 58.4% / 73.5% / 17.2% | physics_loco_metrics | supported (descriptive vs 20-ep video) |
| Horace leaky fusion | 86.8% | appendix only | exploratory |
| I2 cluster Δ CI | [0.105, 0.369] | i2_cluster_significance | supported |
| Sun 2025 JGR Oceans | process context | doi:10.1029/2024JC022214 | verified; cited |
