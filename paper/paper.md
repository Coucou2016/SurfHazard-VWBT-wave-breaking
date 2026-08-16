# When wave-breaking classifiers leave the camera: domain shift, physical label mismatch, and scale limits for rip-current inference

**Authors:** [TBD]

---

## Abstract

Shore-based video provides continuous observations of nearshore wave breaking, but predictive skill for visual breaker labels does not by itself establish transferable inference of rip-current conditions. We evaluate this distinction through three forms of mismatch: camera-to-camera transfer (domain), correspondence between visual and hydraulic breaker classifications (construct), and the relation between condition-scale breaking heterogeneity and event-scale rip occurrence (scale). The analysis uses the public VWBT collection (9,000 clips from 15 cameras at six sites), a seven-camera-group leave-one-camera-out subset, NOAA CO-OPS water levels for United States cameras, and independent WebCOOS and RipVIS labels. Mean Breaking Heterogeneity Index (BHI) is **1.1401**.

A ResNet-18–BiLSTM CRNN achieves a mean leave-one-camera-out accuracy of **54.21%**, with **28.04%** at Horace compared with a **91.6%** held-out Spilling-prevalence benchmark. Across **5,652** United States clips, BHI is higher in the low than the high water-level tercile (**1.180** versus **0.940**; ΔBHI **+0.240**). A camera-day cluster bootstrap using 5,000 resamples of 262 camera-days gives a 95% confidence interval of **[0.111, 0.369]** for this contrast.

At Currituck, the fraction of clips assigned a positive same-date rip-catalog indicator decreases across low, middle, and high water-level terciles (**0.270 / 0.231 / 0.186**), but this date-level label is not an instantaneous rip observation. Clip-level BHI discrimination is weak (AUROC **0.471**), and independent rip discrimination remains near chance for WebCOOS (**~0.52**) and below chance for RipVIS (**~0.41**). An Iribarren-number audit identifies **zero** clips with ξ₀ ≥ 2, with a maximum ξ₀ of **1.07**.

A leak-safe 5-epoch video–physics fusion run yields an unweighted seven-group mean accuracy of **~58.4%**, with substantial camera dependence (**73.5%** at Horace; **17.2%** at tmmc). Because the primary video-only benchmark used 20 epochs, the **58.4%** versus **54.21%** comparison is descriptive rather than a matched ablation. These results define a deployment-validity envelope rather than a state-of-the-art detector claim: tide-associated structure in breaking heterogeneity does not support event-scale rip inference on its own, and physics fusion does not provide a camera-invariant solution to domain shift.

---

## 1. Introduction

Shore-based video provides persistent observations of nearshore conditions at many recreational beaches. Breaking patterns, foam distributions, and related optical structures contain information about surf-zone processes that contribute to rip-current circulation and coastal hazard context (Pitman et al., 2016; Castelle et al., 2016). Continuous imagery can therefore complement forecast products and spatially or temporally sparse in-situ observations (Dusek and Seim, 2013; Dusek et al., 2019; Casper et al., 2024; Sun et al., 2025). The practical value of such observations, however, depends not only on whether a computer-vision model performs well on labelled imagery, but also on whether the learned relationship remains valid when the camera, physical interpretation, or prediction scale changes.

Computer-vision methods have been developed for rip-current detection using region-, flow-, mobile-, and segmentation-based approaches (de Silva et al., 2021; Mori et al., 2022; McGill and Ellis, 2022; Zhu et al., 2022; Khan et al., 2025; Dumitriu et al., 2025; Rampal et al., 2022). Related work has classified breaker morphology from visible and infrared imagery and has increasingly examined transfer learning and human-in-the-loop correction across observational settings (Buscombe and Carini, 2019; Sáez et al., 2021, 2026; Yin et al., 2025; Robertson et al., 2026). High classification skill under controlled or within-source conditions nevertheless does not establish performance on an unseen site or camera. Cross-condition coastal-video evaluations have shown that machine-learning methods that perform well in their development setting can remain sensitive to previously unseen data (van der Grinten et al., 2025), consistent with the broader environmental-modelling problem of geographical extrapolation (Shi and Cai, 2025).

For shore-video inference, this distinction gives rise to three separate validation problems. The first is domain mismatch: whether a breaker classifier trained on other cameras retains skill when an entire camera is withheld. The second is construct mismatch: whether public visual labels such as Spilling, Plunging, and Surging correspond to hydraulic breaker regimes defined from physical parameters. The third is scale mismatch: whether an optical index describing alongshore heterogeneity in breaking under different environmental conditions can also discriminate instantaneous rip occurrence. Tide-dependent changes in breaking and foam distributions are physically plausible and have been documented at individual beaches (Bruneau et al., 2009, 2014; Yin et al., 2024), but an association at the condition scale should not be assumed to imply event-scale diagnostic skill.

Here we evaluate these three mismatches using the VWBT breaker-video collection together with independent rip-current datasets. Camera transfer is assessed using leave-one-camera-out CRNN evaluation; condition dependence is examined using the Breaking Heterogeneity Index and water level; external event discrimination is evaluated with WebCOOS and RipVIS labels; visual breaker classes are audited against Iribarren regimes; and video–physics fusion is examined under the same camera-held-out perspective. The purpose is not to propose a state-of-the-art rip-current detector. Rather, the study tests which inferences remain supported as evaluation moves from within-domain breaker classification toward unseen cameras, physical breaker constructs, and independent rip labels, thereby defining a deployment-validity envelope for shore-video machine learning.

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

WebCOOS / WebCAT provides operational shore cameras and, at Currituck, detection products used to build same-date rip presence on 1,289 VWBT Currituck clips (**295** positives; fixed protocol) (Dusek et al., 2019). RipVIS supplies mixed-platform instance masks; the primary video-level evaluation uses the public corpus under the study’s indexing (Dumitriu et al., 2025). These sources are not interchangeable with cropped VWBT breaker clips (cropped clip ≠ full FOV ≠ drone nadir).

### 2.3 Validation hierarchy and majority baselines

We distinguish four levels: (L1) within-source / random-split classification (reported only as context; not the claim); (L2) camera-held-out visual CRNN LOCO; (L3) physics-only and video+physics LOCO with train-fold standardization; (L4) external rip falsification on independent labels. For every LOCO camera we report **chance (33%)** and an **oracle held-out prevalence** benchmark (majority class of the held-out labels themselves — a diagnostic prior, not a deployable baseline known before seeing target labels). Absolute accuracy without that benchmark is not interpreted as success when class priors are extreme (e.g., Horace Spilling **91.6%**; tmmc Surging **98.7%**). Balanced accuracy is reported alongside raw accuracy for fusion cameras with skewed priors.

### 2.4 Breaking Heterogeneity Index and tides

Foam is segmented with adaptive HSV (value above the 88th percentile and low saturation). Primary BHI is

\[
\mathrm{BHI} = CV_y(\bar{P}_b) + \lambda_1 G_{\mathrm{gap}} + \lambda_2 O_{\mathrm{offshore}} + \lambda_3 D_{\mathrm{type}},
\]

with λ₁ = 0.3, λ₂ = 0.25, λ₃ = 0.2. In the primary 9,000-clip table, *D*_type = 0 for every row (entropy was zeroed when a single VWBT class label was present). Mean BHI **1.1401** (s.d. 0.721) is therefore *CV*_y + 0.3 *G*_gap + 0.25 *O*_offshore. A revised foam-pattern entropy on a sample (mean ΔBHI ≈ +0.10 on n = 210) does not replace this primary table and is deferred to follow-on work.

United States clips are joined to station-specific NOAA CO-OPS **predicted** water levels (MLLW, hourly, GMT; Duck 8651370, Oregon Inlet 8652587, Southport 8659084, Port Aransas 8775237, Point Reyes 9415020). **n = 5,652** US clips enter I2; China cameras (**3,335** clips) have no CO-OPS station and are excluded from tide analyses (5,652 + 3,335 = 8,987; **13** US clips lack a successful tide join). Tides are predictions, not verified water-level observations. The Currituck **same-date** variable is a UTC-date-level catalog indicator copied to all Currituck clips on dates with ≥1 WebCOOS rip detection; it is used only as a coarse condition-scale concordance check, **not** as instantaneous rip presence. To account for dependence among clips, inference for the tide-conditioned BHI contrast used camera-day cluster resampling and a linear mixed-effects model with camera-specific random intercepts. Clip-level Mann–Whitney and permutation tests were retained only as sensitivity analyses.

### 2.5 Iribarren audit

Offshore Iribarren number ξ₀ = tanβ / √(*H*₀/*L*₀) uses ERA5 Hs as *H*₀. Per-camera foreshore slope tanβ\* is inverted on a grid (0.01–0.20) by maximizing 3-class Cohen’s κ against VWBT labels. We treat the exercise as a **construct audit**, not as a skill claim for ξ₀ as a classifier.

### 2.6 Fusion arms

Physics covariates include Hs, Tp, η, tide phase, camera-specific ξ₀, and obliquity. Arms: (i) primary video CRNN (ResNet-18 + BiLSTM, 20 epochs); (ii) multinomial logistic physics-only LOCO on US clips; (iii) video+physics fusion with a physics MLP head, **train-fold-only** standardize and median impute, 5 epochs, seed 42, all seven cameras. An earlier Horace-only fusion run that used **global** physics z-scores (held-out leakage) is retained only as an exploratory sensitivity (**86.8%**) and is excluded from primary tables.

Figure 1 summarizes the three-mismatch framework and the overall evaluation workflow. Supplementary Methods Figures M1–M2 show the ERA5 Hs–Tp phase space and the foam-mask and alongshore-profile construction underlying *CV*_y and *G*_gap.

---

## 3. Results

### 3.1 Overview: BHI varies across cameras

Camera-group mean BHI (n in parentheses): huangcuo 1.74 (694), currituck 1.36 (1,289), oakisland 1.17 (2,558), xishawan 1.17 (2,641), horace 0.88 (642), tmmc 0.57 (466), jennette 0.55 (710). Breaker-type counts are balanced by construction; BHI is not a type classifier. Subsequent subsections test transfer, tidal organization, external rip ranking, construct equivalence, and physics fusion.

### 3.2 I1 — Camera-held-out domain dependence

**Table 2.** Leave-one-camera-out CRNN performance under the 20-epoch protocol compared with the held-out majority-class diagnostic baseline.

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

Horace is 99.2% QA-OK yet **28.04%** accurate — 63.6 pp below a majority classifier and below 33% chance. tmmc’s **76.82%** exceeds chance but remains 21.9 pp below its Surging prior; it is not a success under the majority baseline. Camera-mean brightness, value, and sky fraction track LOCO better than QA pass rate across n = 7 groups (descriptive only; Horace vs rest sky-fraction AUROC 0.87). Figure 2 shows camera-specific LOCO performance relative to the majority-class baseline together with the corresponding view covariates.

### 3.3 I2a — Tide-conditioned BHI

On US clips with CO-OPS predictions (**n = 5,652**), station-specific water-level terciles yield mean BHI **1.180** (low) / **1.041** (mid) / **0.940** (high). Low−high = **+0.240** (*n*_low = 1,888, *n*_high = 1,869). Because clips recur within cameras and days, we treat camera-day as the primary resampling unit: cluster bootstrap of the low−high Δ over **262** camera-days (*n*_boot = 5,000) gives mean Δ **0.240** with 95% CI **[0.111, 0.369]** (bootstrap excludes 0). MixedLM with camera random intercepts recovers a low-versus-high fixed effect of **+0.229** (*p* ≪ 10⁻³⁰) as a corroborating sensitivity; Group Var collapsed near zero under this specification, so the camera-day bootstrap remains the preferred uncertainty statement. A separate day-aggregated Spearman of mean BHI versus mean η (*n* = 351 camera-days) is weak and non-significant (ρ = **−0.042**, *p* = 0.43), underscoring that the claim is a **tercile contrast**, not a continuous monotonic association at the day scale. Naïve clip-level permutation (*p* = 0.0005, *n*_perm = 2,000) and Mann–Whitney remain archived sensitivities only. Phase bins show the same sign (low water **1.286** vs high water **0.938**). Per-camera low−high ΔBHI is positive at most US cameras (largest at oakisland_east **+0.452**; smallest at currituck_hampton_inn **+0.038**).

On Currituck, the fraction of clips carrying a positive same-date rip-catalog label (fixed protocol **295 / 1,289**) is **0.270 / 0.231 / 0.186** in low / mid / high terciles — a date-level concordance pattern, not instantaneous prevalence. Figure 3 summarizes BHI and that date-level fraction against tide.

### 3.4 I2b — Scale-mismatch falsification

Clip-level BHI AUROC on Currituck same-date labels is **0.471** (0.552 inside the low-tide tercile). Independent external protocols remain near chance: WebCOOS BHI+Hs+Tp AUROC **0.52** (BHI alone 0.43); RipVIS mixed-platform video-level BHI AUROC **0.41** (do not replace with supplementary FOV-still or *G*_gap figures). ±30 min matching is not monotonic (mid prevalence 0.172 > low 0.088). The operational detection catalog versus Duck background hours is slightly ebb-heavy (0.279 vs 0.242), not low-water-heavy, and is **not** the primary claim.

**Table 3.** External / clip-scale rip discrimination (primary protocols + I2 clip AUROC).

| Protocol | Metric | Value | Role |
|----------|--------|------:|------|
| Currituck same-date, BHI | AUROC | **0.471** | I2 scale mismatch |
| WebCOOS Currituck, BHI+Hs+Tp | AUROC | **0.52** | External L4 |
| RipVIS video-level BHI | AUROC | **0.41** | External L4 |
| RipVIS foam-gap vs mask (supp.) | IoU / prec / rec | 0.35 / 0.43 / 0.74 | Geometry audit |

Interpretation in Results language: BHI and the date-level Currituck catalog indicator share a tidal-tercile pattern, but BHI does not rank which clip is the rip. Figure 4 shows the RipVIS spatial gap-versus-mask audit (mean IoU **0.35**; precision-at-gap **~0.43**; recall-at-gap **0.74**). Precision is flat (~0.42–0.44) across thresholds 0.05–0.30 while recall rises 0.37 → 0.93: over-call is structural (Supplementary Figure S1).

### 3.5 I3 — Construct mismatch (Iribarren audit)

Camera-inverted tanβ\* lies in **0.055–0.080**. Pooled 3-class accuracy is **0.498** (κ = 0.246). **No clip** is assigned Iribarren Surging: max ξ₀ = **1.07**, and **zero** clips reach ξ₀ ≥ 2. Point Reyes is 460/466 VWBT-Surging regardless. Wave steepness versus ordinal type remains physically signed (Spearman ρ = −0.32). Visual VWBT Surging and Battjes surging are therefore not interchangeable labels (Figure 5).

### 3.6 Fusion — Camera-dependent, not uniform

Physics-only multinomial logistic LOCO on US covariates (*n* = 5,652) reaches mean accuracy **55.6%**, comparable to primary video **54.21%**. Horace tabular accuracy is **77.3%** versus video **28.04%** (still below the 91.6% Spilling majority). tmmc remains video-led (0.768 vs 0.418). Waves-only LOCO is near chance (0.343).

Leak-safe video+physics fusion (7 cameras × 5 epochs, seed 42; train-fold standardize/impute) yields mean accuracy **~58.4%** (Table 4; Figure 6). Horace fusion is **73.5%** (balanced accuracy 0.51; **−18.1 pp** vs majority). tmmc collapses to **17.2%** (**−81.5 pp** vs majority; balanced 0.58). Fusion does **not** replace the primary video-only leave-one-camera-out means. An exploratory Horace fusion run that reached **86.8%** under global z-score leakage is appendix-only.

**Table 4.** Leak-safe fusion LOCO (5 epochs, seed 42).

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

Under the leak-safe 5-epoch protocol, video–physics fusion attained an unweighted seven-group mean of **~58.4%**, but performance was strongly domain dependent (Horace **73.5%**, balanced accuracy **0.51**, still **−18.1 pp** vs its **91.6%** held-out Spilling prevalence; tmmc **17.2%**, balanced **0.58**, **−81.5 pp** vs majority). Because the video-only and video–physics models were evaluated under different training schedules, their aggregate performance is compared descriptively rather than interpreted as a controlled estimate of fusion benefit. A matched same-epoch video-only versus fusion comparison across all seven camera groups is not reported here. Added physical variables therefore cannot be read as a camera-invariant remedy for visual domain shift.

---

## 4. Discussion

### 4.1 Three mismatches define the validity envelope

The results are most consistently interpreted through three distinct validation mismatches. **Domain mismatch** concerns transfer across cameras. Camera-held-out performance is strongly heterogeneous, and comparison with held-out majority-class baselines changes the interpretation of apparently high or low raw accuracies. This result does not establish a unique cause of transfer failure: image appearance, field of view, and class-prior differences may all contribute. The relevant comparison with prior transfer-learning studies is therefore one of evaluation setting. Target-domain adaptation can exploit information from the deployment domain (Sáez et al., 2026), whereas the present LOCO analysis asks whether transfer is retained when the held-out camera contributes no training examples.

**Construct mismatch** concerns whether visually assigned breaker categories and hydraulic breaker regimes represent the same variable. The Iribarren audit shows that they should not be treated as interchangeable taxonomies (Battjes, 1974). This does not imply that the visual VWBT labels are erroneous; rather, visual morphology and ξ₀-based hydraulic classification encode different constructs. Consequently, agreement with a visual breaker label cannot by itself be interpreted as validation of the corresponding hydraulic regime.

**Scale mismatch** provides the clearest boundary on process inference. Previous studies document that tidal state and environmental forcing can organize breaking or rip-current conditions (Yin et al., 2024; Sun et al., 2025; Bruneau et al., 2009, 2014); they do not validate BHI as an event detector. In the present analysis, BHI exhibits a low-versus-high water-level contrast after dependence-aware inference, but this condition-scale organization does not translate into reliable clip- or video-scale rip ranking. The Currituck same-date indicator provides only date-level concordance, while the event-oriented tests remain non-successful: clip-level AUROC is **0.471**, WebCOOS AUROC is **~0.52**, and RipVIS AUROC is **~0.41**. Near-chance values in that range indicate absence of usable ranking skill, not weak but still operational detection.

Taken together, these results define a validity envelope rather than a detector claim. A visual feature may contain environmentally organized information while failing at camera transfer, physical-label equivalence, or event-scale discrimination. The reusable contribution is therefore the separation of these validation questions and the requirement that each be tested at the scale and domain of the intended inference, in the spirit of cross-site evaluation in coastal video–ML and environmental modelling (van der Grinten et al., 2025; Shi and Cai, 2025).

### 4.2 Fusion as conditional complementary information

Physics-only LOCO matching video mean accuracy, and Horace’s partial tabular rescue, are consistent with view geometry and class prior mattering for zero-shot transfer — but the present arms do not identify a unique causal failure hierarchy. Fusion then supplies a descriptive mean under leak-safe LOCO while redistributing errors (tmmc collapse). Reporting the full seven-camera panel, balanced accuracy, and oracle held-out prevalence deltas is required; cherry-picking Horace, or the leaky **86.8%** pilot, would mis-state the envelope. In particular, the **~58.4%** versus **54.21%** means arise from 5- and 20-epoch schedules and must not be read as a controlled estimate of fusion benefit.

### 4.3 Implications for coastal-video ML evaluation

For *Environmental Modelling & Software*-style contributions, the reusable product is an evaluation checklist: (i) publish chance and majority baselines for every held-out site/camera; (ii) separate domain, construct, and scale tests; (iii) standardize covariates on the train fold only; (iv) keep independent AUROC protocols frozen when supplementary FOV or geometry audits look more optimistic; (v) treat ML failure on unseen cameras as a primary result when that is the operational question (van der Grinten et al., 2025; Shi and Cai, 2025). Agencies can monitor heterogeneity cheaply; they should not replace lifeguard or forecast products with BHI until same-camera, full-FOV, velocity-referenced tests clear a pre-registered skill bar.

### 4.4 Limitations

- Optical foam is not water velocity; cropped VWBT clips remove alongshore context that defines many rip cells. The results evaluate an optical heterogeneity proxy, not a direct measurement of rip circulation.
- I2 uses United States NOAA **predicted** water levels only; China cameras are excluded. Clip-level tests overstate independence; camera-day cluster bootstrap is preferred, with MixedLM as corroborating sensitivity. Day-aggregated continuous Spearman is non-significant — the claim is a tercile contrast, not a monotonic water-level law.
- Same-date Currituck labels are date-level catalog indicators, not instantaneous rip presence.
- Operational BHI sets *D*_type = 0 when a single VWBT class label is present; the reported index is therefore a three-component optical quantity, and a full entropy-component recompute is deferred.
- LOCO uses seven camera **groups**, not fifteen individually held-out sensors, and should not be read as unrestricted geographical generalization.
- Several held-out groups have strongly skewed breaker-type prevalence; raw accuracy alone is insufficient without held-out majority prevalence and, where reported, balanced accuracy.
- Fusion used 5 epochs versus the primary video-only 20-epoch schedule; a matched same-epoch ablation is not reported here.
- VWBT crops, operational shore-camera products, and RipVIS imagery differ in FOV and observational context; external tests expose that mismatch but do not uniquely attribute weak AUROC to representation versus domain versus labels.
- XBeach four-case extracts illustrate process-scale mismatch but are not a calibrated ensemble; a large multi-case sweep was not executed.
- WebCOOS video-archive time series and China tides (e.g., FES2014) are deferred to follow-on work.

## 5. Conclusions

This study evaluates shore-video inference through three separate validity questions: transfer across cameras, equivalence between visual and hydraulic breaker constructs, and transfer from condition-scale breaking heterogeneity to event-scale rip discrimination. Across the seven-group camera-held-out panel, CRNN accuracy averaged **54.21%**, with Horace at **28.04%** against a **91.6%** held-out Spilling-prevalence benchmark. On the United States tide subset, BHI was higher in the low than high water-level tercile (**1.180** versus **0.940**; camera-day bootstrap 95% CI **[0.111, 0.369]**), and Currituck same-date catalog fractions followed **0.270 / 0.231 / 0.186** across low/mid/high terciles. This condition-scale structure did not translate into successful rip ranking: clip-level BHI AUROC was **0.471**, WebCOOS was **~0.52**, and RipVIS was **~0.41**. Leak-safe video–physics fusion remained strongly camera dependent (**~58.4%** mean under the 5-epoch protocol; Horace **73.5%**; tmmc **17.2%**) and cannot be compared causally with the 20-epoch video benchmark. Visual VWBT breaker labels likewise should not be treated as interchangeable with Iribarren regimes. The resulting contribution is a validity envelope and evaluation checklist for shore-video machine learning, not a state-of-the-art rip-current detector: environmental organization of an optical cue is insufficient evidence of transferable event-scale hazard discrimination.

## 6. Data availability

- VWBT-9000: https://doi.org/10.6084/m9.figshare.28814993 (Yin et al., 2025; *Scientific Data* descriptor DOI 10.1038/s41597-025-06005-5)
- RipVIS: https://huggingface.co/datasets/Irikos/RipVIS
- WebCOOS: https://webcoos.org/ (registration)
- ERA5: https://cds.climate.copernicus.eu/
- NOAA CO-OPS: public APIs

## 7. Code availability

Analysis code and processed result summaries supporting this study are publicly available at https://github.com/Coucou2016/SurfHazard-VWBT-wave-breaking. Access to the underlying source datasets is described in the Data availability section.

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
