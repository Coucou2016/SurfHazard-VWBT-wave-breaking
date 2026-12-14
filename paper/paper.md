# A deployment validity envelope for shore-video wave-breaking inference in rip-current assessment

**Authors:** Anonymous for peer review  
**Target venues:** *Environmental Modelling & Software*; *Coastal Engineering*  
**Manuscript type:** Original research

---

## Abstract

Shore-based video provides continuous observations of wave breaking at beaches where rip currents are a leading hazard. Whether a model trained on such video remains valid at a new camera, under a physical interpretation of its labels, or as a rip-current indicator is rarely tested directly. This study evaluates these three validity questions on a public collection of 9,000 labelled breaking-wave clips from 15 cameras at six sites. A convolutional-recurrent classifier is tested with a leave-one-camera-out design, an optical breaking-heterogeneity index is compared with predicted tidal water levels and with independent rip-current labels, and the visual labels are checked against the offshore Iribarren number. Classification skill does not transfer reliably across cameras: mean held-out accuracy is 54.2%, and one camera falls 63.6 percentage points below its own majority-class baseline. The optical index is higher at low than at high water levels, with a camera-day bootstrap difference of 0.240 (95% confidence interval 0.111 to 0.369), yet it ranks independent rip events no better than chance. The visual Surging class also does not correspond to the Iribarren surging regime, since no clip reaches the surging threshold. Adding physical covariates to the video model does not remove the camera dependence. These results define a validity envelope that should be checked before shore-video products are used for rip-current assessment.

**Keywords:** shore-based video; wave breaking; rip current; cross-camera generalization; Iribarren number; validation

---

## 1. Introduction

### 1.1 Background and research problem

Shore-based cameras record breaking waves, foam, and related optical structure over long periods at many beaches. These optical cues are linked to surf-zone circulation and to the environmental setting of rip currents (Pitman et al., 2016; Castelle et al., 2016). Forecast systems and in-situ sensors remain sparse in space and time, so continuous imagery is an attractive complement for hazard assessment (Dusek and Seim, 2013; Dusek et al., 2019; Casper et al., 2024; Sun et al., 2025). Practical use, however, depends on three questions that are easy to conflate. A model must remain valid when the camera changes, its visual labels must mean something under a physical definition of breaker regime, and a feature that describes breaking conditions must also say something about rip-current occurrence. Each question can fail independently of the others.

### 1.2 Previous research and knowledge gap

Computer-vision methods have made rip-current detection from beach imagery an active field. Region-based, flow-based, mobile, and segmentation detectors report strong within-dataset performance (de Silva et al., 2021; Mori et al., 2022; McGill and Ellis, 2022; Zhu et al., 2022; Rampal et al., 2022; Dumitriu et al., 2025; Khan et al., 2025), and recent work has moved toward fixed-camera operational systems and platform-agnostic oriented detection (Ishikawa et al., 2025; Català-Gonell et al., 2026). A parallel line of work classifies breaker morphology from visible and infrared imagery, including transfer learning with human correction across sites (Buscombe and Carini, 2019; Sáez et al., 2021, 2026; Robertson et al., 2026), and a public video dataset of 9,000 labelled clips now supports this task (Yin et al., 2025). The latest models on that dataset report high accuracy under standard random splits, including lightweight architectures intended for deployment (Yin et al., 2025) and a hybrid framework that fuses video with ERA5 wave parameters (Ullah et al., 2026).

High scores under random splits do not show what happens when an entire camera is withheld. Coastal video evaluations that do hold out data report clear performance drops on unseen material (van der Grinten et al., 2025), and controlled flume experiments show that classification reliability is sensitive to image quality and viewing geometry (Yun et al., 2026). Environmental modelling more broadly treats geographical extrapolation as a distinct failure mode (Shi and Cai, 2025). Two further issues receive less attention. First, construct alignment: visual classes such as Spilling, Plunging, and Surging need not match the hydraulic regimes defined through the Iribarren number (Battjes, 1974). Second, scale: tide organizes breaking and rip activity at many beaches (Bruneau et al., 2009, 2014; Yin et al., 2024), and lifeguard-perceived rip hazard is strongest at lower tidal elevations on meso-macrotidal shores (Castelle et al., 2025). An optical index that tracks tidal stage may still fail as an event-scale rip detector, because published detectors answer a different question when labels, fields of view, and decision scales differ from cropped breaker clips. What is missing is a single evaluation that separates camera transfer, physical-label equivalence, and condition-to-event scale transfer on one labelled collection, with baselines that make raw accuracy interpretable.

### 1.3 Objectives and contributions

This study evaluates shore-video wave-breaking inference under three validity tests on the VWBT collection. Domain validity asks whether a convolutional-recurrent breaker classifier retains skill when one camera group is held out entirely. Construct validity asks whether the visual classes align with offshore Iribarren regimes built from ERA5 wave parameters and inverted foreshore slopes. Scale validity asks whether an optical breaking-heterogeneity index, tested against predicted water levels with dependence-aware inference, also ranks independent rip labels. Video-physics fusion is examined under the same camera-held-out design, with a matched training schedule, to test whether added covariates remove domain dependence. The analysis examines camera-level accuracy relative to chance and majority baselines, the tidal structure of the optical index, external ranking on WebCOOS and RipVIS labels, and the per-camera effect of fusion.

The contribution is a deployment validity envelope rather than a new detector. The paper separates the three tests, reports majority-class baselines beside raw accuracy for every held-out camera, uses train-fold-only preprocessing to avoid leakage, and states the boundaries within which optical scores should and should not be read as hazard information. Section 2 describes the data and methods, Section 3 reports the results, Section 4 discusses interpretation and limits, and Section 5 concludes.

---

## 2. Methods

### 2.1 Data and camera groups

VWBT provides 9,000 thirty-second clips with visual Spilling, Plunging, and Surging labels balanced at 3,000 clips each (Yin et al., 2025). Each clip is represented as 60 frames at 224 by 224 pixels. Bundled ERA5 significant wave height and peak period accompany every clip. The six packs correspond to Outer Banks and Oak Island in North Carolina, Horace Caldwell Pier in Texas, Point Reyes in California, Huangcuo in Xiamen, and Xisha Bay in Quanzhou. Physical cameras that share a site label form seven held-out groups (Table 1). Image quality filters mark blur and exposure; of 9,000 clips, 8,205 (91.2%) pass those filters.

**Table 1.** Camera groups used in leave-one-camera-out analyses.

| Pack | Place | Camera group(s) | n |
|------|-------|-----------------|--:|
| A | Outer Banks, NC, USA | currituck; jennette | 1,289; 710 |
| B | Oak Island, NC, USA | oakisland | 2,558 |
| C | Port Aransas, TX, USA | horace | 642 |
| D | Point Reyes, CA, USA | tmmc | 466 |
| E | Huangcuo, Xiamen, China | huangcuo | 694 |
| F | Xisha Bay, Quanzhou, China | xishawan | 2,641 |
| **Total** | | **15 cameras into 7 groups** | **9,000** |

WebCOOS and WebCAT shore-camera products supply a same-date rip catalog indicator for 1,289 Currituck clips, with 295 positives under a fixed protocol (Dusek et al., 2019). RipVIS supplies mixed-platform instance masks for video-level evaluation (Dumitriu et al., 2025). These sources differ in field of view and platform from the cropped VWBT clips, which is precisely why they serve as external tests rather than training targets.

### 2.2 Validation hierarchy

Four evaluation levels are distinguished. Level L1 is within-source random-split classification and is reported only as context. Level L2 is camera-held-out visual classification. Level L3 is physics-only and video-physics leave-one-camera-out modelling with train-fold standardization. Level L4 is external rip discrimination on independent labels. For each held-out camera, chance accuracy is one third and the majority-class share of the held-out labels is reported as a diagnostic prior. Extreme priors such as 91.6% Spilling at Horace and 98.7% Surging at tmmc make raw accuracy incomplete without that prior and, where reported, balanced accuracy.

### 2.3 Breaking Heterogeneity Index and water level

Foam is segmented with adaptive HSV thresholds that retain high value and low saturation. The primary Breaking Heterogeneity Index (BHI) is

\begin{equation}
\mathrm{BHI} = CV_y(\bar{P}_b) + \lambda_1 G_{\mathrm{gap}} + \lambda_2 O_{\mathrm{offshore}} + \lambda_3 D_{\mathrm{type}},
\label{eq:bhi}
\end{equation}

with $\lambda_1 = 0.3$, $\lambda_2 = 0.25$, and $\lambda_3 = 0.2$. Here $CV_y(\bar{P}_b)$ is the alongshore coefficient of variation of mean breaking probability, $G_{\mathrm{gap}}$ measures foam-gap structure, $O_{\mathrm{offshore}}$ measures offshore foam extent, and $D_{\mathrm{type}}$ is a foam-pattern diversity term. In the primary 9,000-clip table, $D_{\mathrm{type}} = 0$ for every row because entropy was zeroed when a single VWBT class label was present. The reported mean BHI of 1.1401 (standard deviation 0.721) therefore equals $CV_y + 0.3 G_{\mathrm{gap}} + 0.25 O_{\mathrm{offshore}}$. A revised foam-pattern entropy estimated on a 210-clip sample raises BHI by about 0.10 on average and is not used to replace the primary table.

United States clips are joined to station-specific NOAA CO-OPS predicted water levels relative to mean lower low water at hourly resolution. Stations are Duck, Oregon Inlet, Southport, Port Aransas, and Point Reyes. The tide analysis uses 5,652 United States clips; the 3,335 China clips have no CO-OPS station and are excluded, and 13 United States clips lack a successful tide join. Predictions are used in place of verified water-level observations. The Currituck same-date variable copies a date-level catalog indicator to all Currituck clips on dates with at least one WebCOOS rip detection; it supports a coarse condition-scale check and is not treated as instantaneous rip presence. Dependence among clips is handled by camera-day cluster resampling and by a linear mixed-effects model with camera-specific random intercepts; clip-level tests are retained only as sensitivity analyses.

### 2.4 Iribarren construct check

The offshore Iribarren number is

\begin{equation}
\xi_0 = \frac{\tan\beta}{\sqrt{H_0/L_0}},
\label{eq:iribarren}
\end{equation}

where ERA5 significant wave height supplies $H_0$ and $L_0$ is the deep-water wavelength implied by the peak period. Per-camera foreshore slope $\tan\beta^*$ is inverted on a grid from 0.01 to 0.20 by maximizing three-class Cohen's kappa against the VWBT labels. This is a construct check on label meaning, not a claim that $\xi_0$ is a good classifier.

### 2.5 Classification and fusion arms

The primary video model is a ResNet-18 encoder with a bidirectional long short-term memory head trained for 20 epochs under leave-one-camera-out. Physics covariates are significant wave height, peak period, water level, tidal phase, camera-specific $\xi_0$, and wave obliquity. Physics-only multinomial logistic regression is fit on United States clips under the same held-out design. Video-physics fusion appends a multilayer-perceptron head to the recurrent features, standardizes and median-imputes covariates on the training fold only, and runs for 5 epochs with a fixed random seed on all seven cameras. To separate the effect of fusion from the effect of training length, a matched video-only arm is run at the same 5-epoch schedule under identical preprocessing and seed. An earlier Horace-only fusion run that applied global physics standardization is kept only as an exploratory sensitivity because it leaks held-out information. Fig. 1 summarizes the three validity tests and the evaluation workflow.

---

## 3. Results

### 3.1 Camera-held-out domain dependence

Camera-group mean BHI values range from 0.55 at jennette to 1.74 at huangcuo, with currituck at 1.36 and oakisland and xishawan near 1.17. Breaker-type counts are balanced by construction, so BHI is not used as a type classifier; the camera groups instead provide the panel for the transfer test below.

**Table 2.** Leave-one-camera-out CRNN accuracy against the held-out majority baseline (20-epoch protocol).

| Held out | n | LOCO accuracy | Majority type (share) | Difference versus majority |
|----------|--:|--------------:|------------------------|---------------------------:|
| tmmc | 466 | 76.82% | Surging (98.7%) | −21.9 pp |
| currituck | 1,289 | 61.52% | Spilling (45.2%) | +16.4 pp |
| huangcuo | 694 | 55.04% | Plunging (40.5%) | +14.6 pp |
| xishawan | 2,641 | 54.68% | Surging (37.8%) | +16.9 pp |
| oakisland | 2,558 | 54.61% | Plunging (44.6%) | +10.0 pp |
| jennette | 710 | 48.73% | Spilling (50.4%) | −1.7 pp |
| horace | 642 | 28.04% | Spilling (91.6%) | −63.6 pp |
| **Mean** | - | **54.21%** | - | - |

Table 2 shows that camera-held-out performance is strongly heterogeneous. Horace retains a 99.2% quality-flag pass rate yet reaches only 28.04% accuracy, 63.6 percentage points below a majority classifier and below the one-third chance level. Accuracy at tmmc reaches 76.82% and still lies 21.9 percentage points below its Surging prior, so a number that looks strong against chance is weak against the class composition of the camera. Across the seven groups, camera-mean brightness, value, and sky fraction track held-out accuracy more closely than the quality pass rate; this association is descriptive with seven groups. Fig. 2 shows camera-specific accuracy relative to the majority baseline together with view covariates.

### 3.2 Tide-conditioned breaking heterogeneity

On United States clips with predicted water levels ($n=5{,}652$), station-specific water-level terciles give mean BHI of 1.180 in the low tercile, 1.041 in the middle, and 0.940 in the high tercile. The low-minus-high contrast is +0.240 ($n_{\mathrm{low}}=1{,}888$, $n_{\mathrm{high}}=1{,}869$). Because clips from the same camera-day are dependent, camera-day is the primary resampling unit: cluster bootstrap of the contrast over 262 camera-days with 5,000 resamples gives a mean difference of 0.240 with 95% confidence interval [0.111, 0.369]. A mixed-effects model with camera random intercepts recovers a consistent low-versus-high fixed effect of +0.229. Day-aggregated correlation between mean BHI and mean water level across 351 camera-days is weak ($\rho=-0.042$, $p=0.43$), so the supported claim is a tercile contrast rather than a continuous day-scale trend. Phase bins keep the same sign, with mean BHI 1.286 at low water and 0.938 at high water. Per-camera low-minus-high differences are positive at most United States cameras, largest at oakisland_east (+0.452) and smallest at currituck_hampton_inn (+0.038).

On Currituck, the fraction of clips carrying a positive same-date rip-catalog label is 0.270, 0.231, and 0.186 in the low, middle, and high terciles. This is date-level concordance, consistent with independent evidence that rip hazard is strongest at lower tidal elevations (Castelle et al., 2025). Fig. 3 summarizes BHI and the date-level fraction against tide.

### 3.3 Scale mismatch for rip ranking

The tidal organization does not translate into event-scale discrimination (Table 3). Clip-level BHI AUROC on Currituck same-date labels is 0.471 and rises only to 0.552 inside the low-tide tercile. External protocols stay near chance: WebCOOS BHI with significant wave height and peak period reaches AUROC 0.52, BHI alone 0.43, and RipVIS video-level BHI 0.41. Matching within 30 minutes is not monotonic across tide bins.

**Table 3.** External and clip-scale rip discrimination under primary protocols.

| Protocol | Metric | Value | Role |
|----------|--------|------:|------|
| Currituck same-date, BHI | AUROC | 0.471 | Scale mismatch |
| WebCOOS Currituck, BHI with Hs and Tp | AUROC | 0.52 | External L4 |
| RipVIS video-level BHI | AUROC | 0.41 | External L4 |
| RipVIS foam-gap versus mask | IoU / precision / recall | 0.35 / 0.43 / 0.74 | Geometry check |

The geometry check explains part of the failure (Fig. 4). Mean intersection over union between the foam-gap map and RipVIS instance masks is 0.35, precision at gap is 0.43, and recall at gap is 0.74. Precision stays flat near 0.42–0.44 across thresholds from 0.05 to 0.30 while recall rises from 0.37 to 0.93: the gap feature covers rip channels but also much of the surrounding surf, so over-calling is structural rather than a threshold choice.

### 3.4 Construct mismatch with the Iribarren number

Camera-inverted foreshore slopes lie between 0.055 and 0.080. Pooled three-class accuracy of Equation (2) regimes against VWBT labels is 0.498 with Cohen's kappa 0.246. No clip is assigned Iribarren Surging: the maximum $\xi_0$ is 1.07, and no clip reaches $\xi_0 \ge 2$. Point Reyes remains 460 of 466 VWBT-Surging regardless. Wave steepness versus ordinal type keeps a physically signed correlation of $-0.32$, with steeper waves associated with Spilling labels. Visual VWBT Surging and Battjes surging are therefore different constructs (Fig. 5), and agreement with a visual label does not validate the matching hydraulic regime.

### 3.5 Camera-dependent physics fusion

Physics-only leave-one-camera-out modelling on United States covariates ($n=5{,}652$) reaches mean accuracy 55.6%, close to the primary video mean of 54.21%. Horace tabular accuracy is 77.3% against video 28.04% and still below the 91.6% Spilling majority; at tmmc, video leads (0.768 versus 0.418). Waves-only accuracy is near chance (0.343).

The matched comparison holds the training schedule fixed at 5 epochs for both arms (Table 4; Fig. 6). Under this protocol the video-only mean is 54.1% and the fusion mean is 57.5%, a difference of +3.4 percentage points across the seven cameras. The gain is not uniform. Fusion raises accuracy sharply at Horace (58.3% to 90.3%, though still 1.3 percentage points below the 91.6% Spilling majority) and at jennette (36.5% to 56.2%), but lowers it at huangcuo (56.6% to 50.1%), tmmc (36.1% to 15.2%), and xishawan (71.4% to 66.8%). At tmmc the fusion head reallocates predictions away from the near-pure Surging prior, which is why balanced accuracy (0.57) sits far above raw accuracy and the two must be read together. Fusion therefore shifts skill between cameras rather than removing domain dependence. An exploratory Horace fusion accuracy of 86.8% under global standardization is not used, because that preprocessing leaks held-out information.

**Table 4.** Matched 5-epoch leave-one-camera-out results for video-only and video-physics fusion arms.

| Camera | Video-only acc | Fusion acc | Fusion balanced | Majority | n |
|--------|---------------:|-----------:|----------------:|---------:|--:|
| currituck | 0.637 | 0.642 | 0.669 | 0.452 | 1,289 |
| horace | 0.583 | 0.903 | 0.667 | 0.916 | 642 |
| huangcuo | 0.566 | 0.501 | 0.535 | 0.405 | 694 |
| jennette | 0.365 | 0.562 | 0.473 | 0.504 | 710 |
| oakisland | 0.562 | 0.595 | 0.600 | 0.446 | 2,558 |
| tmmc | 0.361 | 0.152 | 0.571 | 0.987 | 466 |
| xishawan | 0.714 | 0.668 | 0.679 | 0.378 | 2,641 |
| **Mean** | **0.541** | **0.575** | - | - | - |

---

## 4. Discussion

The three validity tests give a consistent picture. Camera-held-out classification is strongly heterogeneous, and comparison with held-out majority baselines changes the reading of both high and low raw accuracies: 76.8% at tmmc is below the camera's own prior, while 55% at a balanced camera is genuinely above it. The descriptive association of held-out accuracy with view covariates such as brightness and sky fraction, rather than with image-quality pass rates, points to viewing geometry and scene composition as the limiting factors for zero-shot transfer. This reading agrees with controlled flume evidence that classification reliability depends on viewing geometry (Yun et al., 2026) and with transfer-learning practice that succeeds only by adding labels from the target camera (Sáez et al., 2026). The present design asks the stricter question in which the held-out camera contributes no training examples at all.

The construct check shows that visual breaker categories and hydraulic regimes should not be treated as one taxonomy. The VWBT Surging label is assigned freely at cameras where no clip reaches even the lower surging threshold of the offshore Iribarren number, and the steepest waves map to Spilling labels. This does not make the visual labels wrong; it makes them a different measurement. Any downstream use that reads a visual Surging prediction as a surf-similarity regime, or uses breaker type as a proxy for dissipation regime, inherits this mismatch. The physically signed steepness correlation indicates that the visual classes retain some ordinal wave information, so the labels are informative without being equivalent to Equation (2) regimes.

Scale provides the clearest boundary for process inference. The optical heterogeneity index is higher at low water levels, the contrast survives camera-day resampling, and the Currituck catalog shows the same tercile ordering at date level, in line with lifeguard-perceived hazard that peaks at lower tidal elevations (Castelle et al., 2025) and with earlier video evidence of tidal organization of breaking (Yin et al., 2024). Yet the same index does not rank which clip or video contains a rip, on any of the three independent protocols. The geometry check shows why: the foam-gap feature covers rip channels with high recall but low precision, so it describes where rips can occur rather than where one is occurring. Condition-scale organization and event-scale discrimination are different claims, and the evidence here supports only the first.

Fusion with physical covariates does not change this conclusion. The matched-schedule comparison shows a modest mean gain of +3.4 percentage points (54.1% video to 57.5% fusion at 5 epochs), but the sign and size of the effect swing with the camera: fusion lifts Horace and jennette sharply while degrading huangcuo, tmmc, and xishawan, including the collapse at tmmc where the model abandons the near-pure Surging prior. The mean gain therefore reflects error redistribution across cameras, not a uniform improvement, and physics-only accuracy still sits close to the video mean. Fusion on the same task under standard random splits can look far more favourable (Ullah et al., 2026); the camera-held-out panel is what exposes the dependence. Reporting the full seven-camera panel, balanced accuracy, and majority deltas is therefore necessary: selecting Horace alone, or the leaky pilot, would misstate the envelope.

Taken together, the results define a validity envelope for shore-video machine learning in this application. A visual feature may carry environmentally organized information and still fail camera transfer, physical-label equivalence, or event-scale discrimination. The practical implications follow directly. Evaluations of coastal video models should publish chance and majority baselines for every held-out camera, separate domain, construct, and scale tests, standardize covariates on the training fold only, and keep external protocols frozen when supplementary geometry checks look more optimistic. Agencies can monitor optical heterogeneity at low cost as a condition indicator, but should not replace lifeguard or forecast products with such an index until same-camera, full-field, velocity-referenced tests clear a pre-registered skill bar.

Several limitations bound these conclusions. Optical foam is not water velocity, and the cropped clips remove the alongshore context that defines many rip cells. The tide analysis uses predicted water levels at United States stations only; China cameras are excluded. Same-date Currituck labels are date-level indicators, not instantaneous presence. The reported BHI is a three-component optical quantity because the diversity term is zeroed when a single class label is present. Leave-one-camera-out uses seven groups rather than fifteen individual sensors, and several held-out groups have strongly skewed breaker-type prevalence. The fusion and matched video-only arms use a 5-epoch schedule, so longer training could shift both arms. VWBT crops, WebCOOS products, and RipVIS imagery differ in field of view, which is part of what the external tests measure. China tidal products and long WebCOOS video archives are not covered here.

---

## 5. Conclusions

This study evaluated shore-video wave-breaking inference through three validity tests on a public collection of 9,000 labelled clips: camera-held-out transfer, visual-hydraulic construct alignment, and transfer from condition-scale breaking heterogeneity to event-scale rip discrimination. The tests were designed so that each could fail independently, and each was read against baselines that make the raw numbers interpretable. The principal conclusions are as follows.

1. Classification skill does not transfer reliably across cameras. Mean leave-one-camera-out accuracy was 54.21% across seven camera groups, and Horace fell to 28.04%, 63.6 percentage points below its own 91.6% majority-class baseline despite near-perfect image-quality pass rates. Majority baselines are required to interpret raw accuracy; a high score at a skewed camera can hide the absence of transferable skill.

2. Optical breaking heterogeneity is tidally organized at the condition scale. On the United States subset, mean BHI was higher in the low than the high water-level tercile (1.180 versus 0.940), with a camera-day bootstrap 95% confidence interval of [0.111, 0.369] for the contrast. Currituck same-date rip-catalog fractions followed the same ordering (0.270, 0.231, 0.186 across low, middle, and high terciles).

3. Condition-scale structure did not yield event-scale rip discrimination. Clip-level AUROC was 0.471 on Currituck same-date labels, WebCOOS ranking reached 0.52, and RipVIS video-level ranking was 0.41. A geometry check traced the failure to structural over-calling by the foam-gap feature (precision 0.43 at recall 0.74).

4. Visual breaker labels are not interchangeable with Iribarren regimes. Camera-inverted slopes placed every clip below the surging threshold (maximum $\xi_0$ 1.07, no clip at or above 2), while the Point Reyes camera is labelled 98.7% Surging. The two taxonomies answer different questions.

5. Video-physics fusion did not remove camera dependence. Under a matched 5-epoch schedule the fusion mean was 57.5% against a video-only mean of 54.1%, a +3.4 percentage point gain that was strongly camera dependent (rising to 90.3% at Horace, falling to 15.2% at tmmc). The apparent gain redistributes skill across cameras rather than improving them uniformly.

The resulting product is a validity envelope and an evaluation practice. Environmental organization of an optical cue is not evidence of transferable event-scale hazard discrimination, and fusion with physical covariates is not a remedy for visual domain shift, within the tested cameras, labels, and scales. Models and indices of this kind should be deployed for rip-current assessment only after the three tests used here are passed at the deployment site.

---

## 6. Data availability

VWBT-9000 is available at https://doi.org/10.6084/m9.figshare.28814993 (dataset descriptor: Yin et al., 2025, https://doi.org/10.1038/s41597-025-06005-5). RipVIS is available at https://huggingface.co/datasets/Irikos/RipVIS. WebCOOS products are available at https://webcoos.org/ under registration. ERA5 is available from the Copernicus Climate Data Store. NOAA CO-OPS water-level predictions are available through public APIs.

## 7. Code availability

Analysis code and processed result summaries supporting this study are available at https://github.com/Coucou2016/SurfHazard-VWBT-wave-breaking. Access to the underlying source datasets follows the Data availability section.

---

## Figure captions

**Fig. 1.** Study framework. Domain, construct, and scale validity tests applied to VWBT breaker clips, water-level joins, and independent rip labels.

**Fig. 2.** Leave-one-camera-out CRNN accuracy relative to held-out majority-class baselines, with camera-level view covariates.

**Fig. 3.** Tide-conditioned Breaking Heterogeneity Index and Currituck same-date rip-catalog fraction across water-level terciles.

**Fig. 4.** RipVIS foam-gap geometry check against instance masks: intersection over union, precision, and recall across thresholds.

**Fig. 5.** Iribarren construct check. Visual VWBT classes compared with regimes implied by the offshore Iribarren number in Eq. (2).

**Fig. 6.** Matched 5-epoch leave-one-camera-out accuracy by camera for video-only and video-physics fusion arms, with held-out majority baselines.

---

## References

Battjes, J. A. (1974). Surf similarity. *Coastal Engineering Proceedings*, 1(14), 26. https://doi.org/10.9753/icce.v14.26

Bruneau, N., Castelle, B., Bonneton, P., Pedreros, R., Almar, R., Bonneton, N., Bretel, P., Parisot, J.-P., & Sénéchal, N. (2009). Field observations of an evolving rip current on a meso-macrotidal well-developed inner bar and rip morphology. *Continental Shelf Research*, 29(14), 1650–1662. https://doi.org/10.1016/j.csr.2009.05.005

Bruneau, N., Bertin, X., Castelle, B., & Bonneton, P. (2014). Tide-induced flow signature in rip currents on a meso-macrotidal beach. *Ocean Modelling*, 74, 53–59. https://doi.org/10.1016/j.ocemod.2013.12.002

Buscombe, D., & Carini, R. J. (2019). A data-driven approach to classifying wave breaking in infrared imagery. *Remote Sensing*, 11(7), 859. https://doi.org/10.3390/rs11070859

Casper, A., Nuss, E. S., Baker, C. M., Moulton, M., & Dusek, G. (2024). Assessing NOAA rip-current hazard likelihood predictions: Comparison with lifeguard observations and parameterizations of bathymetric and transient rip-current types. *Weather and Forecasting*, 39(7), 1045–1063. https://doi.org/10.1175/WAF-D-23-0181.1

Castelle, B., Scott, T., Brander, R. W., & McCarroll, R. J. (2016). Rip current types, circulation and hazard. *Earth-Science Reviews*, 163, 1–21. https://doi.org/10.1016/j.earscirev.2016.09.008

Castelle, B., Dehez, J., Savy, J.-P., Liquet, S., & Carayon, D. (2025). Semi-empirical forecast modelling of rip-current and shore-break wave hazards. *Natural Hazards and Earth System Sciences*, 25(7), 2379–2397. https://doi.org/10.5194/nhess-25-2379-2025

Català-Gonell, A., Soriano-González, J., Sánchez-García, E., Criado-Sudau, F. F., Oliver-Sansó, J., Kozlov, V., Alibabaei, K., Lisani, J. L., & Fernández-Mora, À. (2026). Oriented object detection for complex hydrodynamic features: A multi-platform rip current identification system. *EGUsphere* (preprint). https://doi.org/10.5194/egusphere-2026-1138

de Silva, A., Mori, I., Dusek, G., Davis, J., & Pang, A. (2021). Automated rip current detection with region based convolutional neural networks. *Coastal Engineering*, 166, 103859. https://doi.org/10.1016/j.coastaleng.2021.103859

Dumitriu, A., Tatui, F., Miron, A., Ralhan, A., Ionescu, R. T., & Timofte, R. (2025). RipVIS: Rip currents video instance segmentation benchmark for beach monitoring and safety. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 3427–3437). https://doi.org/10.1109/cvpr52734.2025.00325

Dusek, G., & Seim, H. (2013). A probabilistic rip current forecast model. *Journal of Coastal Research*, 29(4), 909–925. https://doi.org/10.2112/JCOASTRES-D-12-00118.1

Dusek, G., Hernandez, D., Willis, M., Brown, J. A., Long, J. W., Porter, D. E., & Vance, T. C. (2019). WebCAT: Piloting the development of a web camera coastal observing network for diverse applications. *Frontiers in Marine Science*, 6, 353. https://doi.org/10.3389/fmars.2019.00353

Ishikawa, T., Shimada, R., & Komine, T. (2025). Analysis of rip current generation using AI-based detection data. *Coastal Engineering Proceedings*, 38, 35. https://doi.org/10.9753/icce.v38.papers.35

Khan, A. H., de Silva, A., Palinkas, J., Dusek, G., Davis, J., & Pang, A. (2025). RipFinder: Real-time rip current detection on mobile devices. *Frontiers in Marine Science*, 12, 1549513. https://doi.org/10.3389/fmars.2025.1549513

McGill, S. P., & Ellis, J. T. (2022). Rip current and channel detection using surfcams and optical flow. *Shore & Beach*, 90(1), 50–58. https://doi.org/10.34237/1009015

Mori, I., de Silva, A., Dusek, G., Davis, J., & Pang, A. (2022). Flow-based rip current detection and visualization. *IEEE Access*, 10, 6483–6495. https://doi.org/10.1109/ACCESS.2022.3140340

Pitman, S., Gallop, S. L., Haigh, I. D., Masselink, G., & Ranasinghe, R. (2016). Wave breaking patterns control rip current flow regimes and surfzone retention. *Marine Geology*, 382, 176–190. https://doi.org/10.1016/j.margeo.2016.10.016

Rampal, N., Shand, T., Wooler, A., & Rautenbach, C. (2022). Interpretable deep learning applied to rip current detection and localization. *Remote Sensing*, 14(23), 6048. https://doi.org/10.3390/rs14236048

Robertson, I., Alvaro, A., Verma, S., Jones, B., Levy, J., Gokdepe, M., & Huang, Z. (2026). Autonomous classification of wave breaker type in a large wave flume. *Coastal Engineering*, 204, 104902. https://doi.org/10.1016/j.coastaleng.2025.104902

Sáez, F. J., Catalán, P. A., & Valle, C. (2021). Wave-by-wave nearshore wave breaking identification using U-Net. *Coastal Engineering*, 170, 104021. https://doi.org/10.1016/j.coastaleng.2021.104021

Sáez, F. J., Catalán, P. A., Valle, C., Bak, A. S., Flores, R. P., Fournier, J., & Veliz, K. (2026). A generalized method based on transfer learning and human-in-the-loop for wave-by-wave identification of nearshore wave breaking patterns. *Coastal Engineering*, 206, 104954. https://doi.org/10.1016/j.coastaleng.2026.104954

Shi, H., & Cai, X. (2025). Extrapolability improvement of machine learning-based evapotranspiration models via domain-adversarial neural networks. *Environmental Modelling & Software*, 187, 106383. https://doi.org/10.1016/j.envsoft.2025.106383

Sun, Y., Bian, X., Liu, L., Zhu, D., & Li, Z. (2025). Comprehensive assessment of the effects of environmental factors on low-energy rip currents. *Journal of Geophysical Research: Oceans*, 130(4), e2024JC022214. https://doi.org/10.1029/2024JC022214

Ullah, I., Dong, C., Liu, Y., Iqbal, M., Meng, X., Ullah, M., Butt, M. K., Fiaz, J., & Guo, L. (2026). A hybrid visual-physical-environmental feature fusion framework for nearshore wave breaking classification using coastal video and ERA5 data. *Ocean Engineering*, 376, 129914. https://doi.org/10.1016/j.oceaneng.2026.129914

van der Grinten, R. M., Christiaanse, J. C., Reniers, A. J. H. M., Taal, M. D., Figlus, J., & Antolínez, J. A. Á. (2025). Wave runup extraction on dissipative beaches: New video-based methods. *Coastal Engineering*, 200, 104757. https://doi.org/10.1016/j.coastaleng.2025.104757

Yin, H., Cai, F., Qi, H., Jiang, C., Liu, J., Cao, H., Sun, Q., & Xiao, J. (2024). Analysis of tidal cycle wave breaking distribution characteristics on a low-tide terrace beach using video imagery segmentation. *Remote Sensing*, 16(24), 4616. https://doi.org/10.3390/rs16244616

Yin, H., Cai, F., Qi, H., Zheng, J., Hui, Z., Wu, C., Liu, G., & Chen, S. (2025). A video dataset for nearshore wave breaking type classification. *Scientific Data*, 12, 1722. https://doi.org/10.1038/s41597-025-06005-5

Yun, M., Kim, J., Shin, S., & Do, K. (2026). Objective wave breaker type classification from flume video using 3D CNNs across multiple plane slopes. *Applied Ocean Research*, 176, 105284. https://doi.org/10.1016/j.apor.2026.105284

Zhu, D., Qi, R., Hu, P., Su, Q., Qin, X., & Li, Z. (2022). YOLO-Rip: A modified lightweight network for rip currents detection. *Frontiers in Marine Science*, 9, 930478. https://doi.org/10.3389/fmars.2022.930478
