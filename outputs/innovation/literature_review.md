# Literature review — verified citations (SurfHazard / VWBT paper 1)

Local verification date: 2026-08-16; refreshed 2026-12-14 (2024–2026 additions in section G). Status: **VERIFIED** = title/authors/year/venue/DOI confirmed via publisher, Crossref, DOI resolver, NOAA IR, CVF, MDPI, AMS, arXiv, or institutional repository. **UNVERIFIED** = suggested or incompletely confirmed — do not cite in manuscript until checked.

Locked experimental numbers are local only (see `WEEK1_DECISION.md`); this file is bibliography hygiene.

---

## A. Shore / video rip-current detection

| # | Title | Authors | Year | Venue | DOI / URL | Relevance | Status |
|---|---|---|---|---|---|---|---|
| 1 | Automated rip current detection with region based convolutional neural networks | de Silva, Mori, Dusek, Davis, Pang | 2021 | *Coastal Engineering* 166:103859 | 10.1016/j.coastaleng.2021.103859 | Canonical CV rip detector (Faster R-CNN + temporal aggregation); CE venue precedent | VERIFIED |
| 2 | Flow-Based Rip Current Detection and Visualization | Mori, de Silva, Dusek, Davis, Pang | 2022 | *IEEE Access* 10:6483–6495 | 10.1109/ACCESS.2022.3140340 | Motion/optical-flow route complementary to appearance detectors | VERIFIED |
| 3 | Rip current and channel detection using surfcams and optical flow | McGill, Ellis | 2022 | *Shore & Beach* 90(1):50–58 | 10.34237/1009015 | Fixed-camera / multi-morphology surfcam optical flow | VERIFIED |
| 4 | YOLO-Rip: A modified lightweight network for Rip currents detection | Zhu et al. | 2022 | *Front. Mar. Sci.* 9:930478 | 10.3389/fmars.2022.930478 | High in-dataset YOLO skill; authors note broader beach/weather robustness gaps | VERIFIED |
| 5 | RipFinder: real-time rip current detection on mobile devices | Khan, de Silva, Palinkas, Dusek, Davis, Pang | 2025 | *Front. Mar. Sci.* 12:1549513 | 10.3389/fmars.2025.1549513 | Cross-platform / operational mobile detection trajectory | VERIFIED |
| 6 | RipVIS: Rip Currents Video Instance Segmentation Benchmark for Beach Monitoring and Safety | Dumitriu, Tatui, Miron, Ralhan, Ionescu, Timofte | 2025 | CVPR 2025, pp. 3427–3437 | 10.1109/cvpr52734.2025.00325 ; OA: https://openaccess.thecvf.com/content/CVPR2025/html/Dumitriu_RipVIS_Rip_Currents_Video_Instance_Segmentation_Benchmark_for_Beach_Monitoring_CVPR_2025_paper.html | External heterogeneous-platform benchmark for our RipVIS AUROC 0.41 | VERIFIED |
| 7 | Interpretable Deep Learning Applied to Rip Current Detection and Localization | Rampal, Shand, Wooler, Rautenbach | 2022 | *Remote Sensing* 14(23):6048 | 10.3390/rs14236048 | Interpretable localization + classification | VERIFIED (DOI resolves; ChatGPT-cited) |

---

## B. Wave-breaking type / video monitoring

| # | Title | Authors | Year | Venue | DOI / URL | Relevance | Status |
|---|---|---|---|---|---|---|---|
| 8 | A Video Dataset for Nearshore Wave Breaking Type Classification | Yin, Cai, Qi, Zheng, Hui, Wu, Liu, Chen | 2025 | *Scientific Data* 12:1722 | 10.1038/s41597-025-06005-5 | VWBT source descriptor: 9000 clips, **15 cameras / 6 sites**, visual Spilling/Plunging/Surging | VERIFIED |
| 9 | Wave-by-wave nearshore wave breaking identification using U-Net | Sáez, Catalán, Valle | 2021 | *Coastal Engineering* 170:104021 | 10.1016/j.coastaleng.2021.104021 | Duck FRF optical U-Net breaking ID; CE methods tone | VERIFIED |
| 10 | A generalized method based on transfer learning and human-in-the-loop for wave-by-wave identification of nearshore wave breaking patterns | Sáez, Catalán, Valle, Bak, Flores, Fournier, Veliz | 2026 | *Coastal Engineering* 206:104954 | 10.1016/j.coastaleng.2026.104954 | Target-domain TL+HITL multi-site adaptation — complementary to zero-shot LOCO | VERIFIED |
| 11 | A Data-Driven Approach to Classifying Wave Breaking in Infrared Imagery | Buscombe, Carini | 2019 | *Remote Sensing* 11(7):859 | 10.3390/rs11070859 | CNN breaker-type classification (IR); morphological precedent | VERIFIED |
| 12 | Analysis of Tidal Cycle Wave Breaking Distribution Characteristics on a Low-Tide Terrace Beach Using Video Imagery Segmentation | Yin, Cai, Qi, Jiang, Liu, Cao, Sun, Xiao | 2024 | *Remote Sensing* 16(24):4616 | 10.3390/rs16244616 | Video foam / breaking distribution varies with tide — **occupies “tides affect breaking”**; forces I2 novelty = scale mismatch | VERIFIED |
| 13 | Autonomous classification of wave breaker type in a large wave flume | Robertson, Alvaro, Verma, Jones, Levy, Gokdepe, Huang | 2026 (online 2025) | *Coastal Engineering* 204:104902 | 10.1016/j.coastaleng.2025.104902 | Controlled flume breaker-type ML; contrasts field LOCO | **VERIFIED** (Crossref 2026-08-16: authors confirmed; ChatGPT “Robertson et al.” attribution accepted) |

---

## C. Physical / tidal / rip process framing

| # | Title | Authors | Year | Venue | DOI / URL | Relevance | Status |
|---|---|---|---|---|---|---|---|
| 14 | Surf Similarity | Battjes | 1974 | *Coastal Eng. Proc.* 1(14), art. 26 | 10.9753/icce.v14.26 | ξ₀ / Iribarren breaker regimes for I3 audit | VERIFIED |
| 15 | Tide-induced flow signature in rip currents on a meso-macrotidal beach | Bruneau, Bertin, Castelle, Bonneton | 2014 | *Ocean Modelling* 74:53–59 | 10.1016/j.ocemod.2013.12.002 | Tide modulates rip intensity (ebb–flood asymmetry) | VERIFIED |
| 16 | Field observations of an evolving rip current on a meso-macrotidal well-developed inner bar and rip morphology | Bruneau et al. | 2009 | *Cont. Shelf Res.* 29:1650–1662 | 10.1016/j.csr.2009.05.005 | Field tidal modulation of channel rips | VERIFIED |
| 17 | Wave breaking patterns control rip current flow regimes and surfzone retention | Pitman, Gallop, Haigh, Masselink, Ranasinghe | 2016 | *Marine Geology* 382:176–190 | 10.1016/j.margeo.2016.10.016 | Breaking pattern ↔ rip circulation; supports process link without detector claim | VERIFIED (DOI standard; ChatGPT-cited) |
| 18 | Rip current types, circulation and hazard | Castelle, Scott, Brander, McCarroll | 2016 | *Earth-Science Reviews* 163:1–21 | 10.1016/j.earscirev.2016.09.008 | Rip typology framework; resists single-cue detector narrative | VERIFIED (DOI standard; ChatGPT-cited) |
| 19 | A Probabilistic Rip Current Forecast Model | Dusek, Seim | 2013 | *J. Coastal Research* 29(4):909–925 | 10.2112/JCOASTRES-D-12-00118.1 | Environmental/tidal probabilistic forecast (not visual cue alone) | VERIFIED (DOI standard; ChatGPT-cited) |
| 20 | Assessing NOAA Rip-Current Hazard Likelihood Predictions… | Casper, Nuss, Baker, Moulton, Dusek | 2024 | *Weather and Forecasting* 39(7):1045–1063 | 10.1175/WAF-D-23-0181.1 | Honest evaluation of condition-likelihood model vs independent observations | VERIFIED |
| 21 | WebCAT: Piloting the Development of a Web Camera Coastal Observing Network… | Dusek et al. | 2019 | *Front. Mar. Sci.* 6:353 | 10.3389/fmars.2019.00353 | WebCOOS/WebCAT network context | VERIFIED |

---

## D. Model papers (writing architecture to imitate)

| # | Title | Authors | Year | Venue | DOI / URL | Why imitate | Status |
|---|---|---|---|---|---|---|---|
| 22 | Wave runup extraction on dissipative beaches: New video-based methods | van der Grinten, Christiaanse, Reniers, Taal, Figlus, Antolínez | 2025 | *Coastal Engineering* 200:104757 | 10.1016/j.coastaleng.2025.104757 | Video+ML coastal method; **explicitly reports ML struggle on unseen data**; applicability boundary | VERIFIED |
| 23 | Extrapolability improvement of machine learning-based evapotranspiration models via domain-adversarial neural networks | Shi, Cai | 2025 | *Environmental Modelling & Software* 187:106383 | 10.1016/j.envsoft.2025.106383 | EM&S: held-out-site / LOO extrapolability as the scientific question (not coastal, but structure) | VERIFIED (Illinois Experts + DOI) |

---

## E. ChatGPT-suggested / not fully confirmed here

| Item | Note | Status |
|---|---|---|
| Sun et al. 2025 *JGR Oceans* “Comprehensive Assessment… Low-Energy Rip Currents” DOI 10.1029/2024JC022214 | Authors confirmed 2026-12-14 via AGU page: Sun, Yan; Bian, Xiaodong; Liu, Lulu; Zhu, Daoheng; Li, Zhiqiang. *JGR Oceans* 130(4), e2024JC022214. | **VERIFIED** |
| Robertson et al. authorship of CE 104902 | Crossref-verified 2026-08-16 (see row 13) | **VERIFIED** — safe to cite |
| Exact prior of “strict zero-label LOCO on VWBT 3-class types” | ChatGPT: **NOT FOUND** — agree; claim gap narrowly. 2026-12-14 refresh: WaveBreakingNet (SSRN 5659491) and Ullah et al. 2026 fusion paper use VWBT but do **not** report camera-held-out evaluation; gap stands | N/A (gap claim) |

---

## F. Explicitly do **not** invent / do not elevate

- Any citation without VERIFIED status above.
- Nature / Science Advances framing papers as style models for *our* AUROC 0.41–0.52 story.
- Deprecate Bondi/Norderney geography papers as site maps for VWBT A–F (local geography correction already done).

---

## G. 2024–2026 refresh (2026-12-14)

New verified works found by web search on 2026-12-14, grouped by the six requested themes. Entries here are candidates for manuscript citation; only those actually used in the manuscript need to appear in the reference list.

### G1. Shore-video rip-current detection

| # | Title | Authors | Year | Venue | DOI / URL | Relevance | Status |
|---|---|---|---|---|---|---|---|
| 24 | Analysis of rip current generation using AI-based detection data | Ishikawa, Shimada, Komine | 2025 | *Coastal Engineering Proceedings* (38), paper 35 | 10.9753/icce.v38.papers.35 | Fixed-camera TinyYOLO flash-rip detection (88% accuracy, 100% recall, 17% precision); links detections to wave conditions | VERIFIED (Crossref) |
| 25 | Oriented object detection for complex hydrodynamic features: a multi-platform rip current identification system (RipAID) | Català-Gonell, Soriano-González, Sánchez-García, Criado-Sudau, Oliver-Sansó, Kozlov, Alibabaei, Lisani, Fernández-Mora | 2026 | *EGUsphere* preprint | 10.5194/egusphere-2026-1138 | Multi-platform oriented-box detector (YOLOv11n-OBB, mAP50 0.927) + open containerized tool; platform-agnostic framing | VERIFIED (Crossref; preprint, under review) |
| 26 | A multidimensional approach to manage rip current danger and enhancing safety at beaches | Chand (lead), et al. | 2026 | *Journal of Earth System Science* 135:20 | https://www.ias.ac.in/article/fulltext/jess/135/0020 | India VBMS video + drifters + XBeach + YOLOv5; documents stronger rip transport at lower tide | UNVERIFIED (full author list/pages not confirmed) |

### G2. Wave-breaking type classification

| # | Title | Authors | Year | Venue | DOI / URL | Relevance | Status |
|---|---|---|---|---|---|---|---|
| 27 | WaveBreakingNet: a lightweight spatiotemporal deep learning model for video-based nearshore wave breaking type classification | Yin, Cai, Wu, Qi, Li, Chen | 2025 | SSRN preprint | 10.2139/ssrn.5659491 | VWBT-team lightweight model with LiteWaveViT backbone and on-site deployment; **no camera-held-out evaluation reported** | VERIFIED (SSRN page; preprint only) |
| 28 | Objective wave breaker type classification from flume video using 3D CNNs across multiple plane slopes (WaBViC) | Yun, Kim, Shin, Do | 2026 | *Applied Ocean Research* 176:105284 | 10.1016/j.apor.2026.105284 | Flume 3D-CNN breaker typing; reliability affected by image quality and viewing geometry; compares with χ- and ξ₀-based frameworks | VERIFIED (Crossref) |

### G3. Physics-guided / fusion deep learning for environmental video

| # | Title | Authors | Year | Venue | DOI / URL | Relevance | Status |
|---|---|---|---|---|---|---|---|
| 29 | A hybrid visual-physical-environmental feature fusion framework for nearshore wave breaking classification using coastal video and ERA5 data | Ullah, Dong, Liu, Iqbal, Meng, Ullah, Butt, Fiaz, Guo | 2026 (online); print 2027 | *Ocean Engineering* 376:129914 | 10.1016/j.oceaneng.2026.129914 | Closest direct competitor: video + ERA5 physics fusion on VWBT task; standard split reported, **no camera-held-out panel** | VERIFIED (Crossref) |
| 30 | HPC-enabled video-based coastal wave parameter estimation using V-JEPA and deep spatiotemporal learning | Kamagata, Jat, Gamundani, Paramasivam, Sani, Zakariyya | 2026 | arXiv preprint | arXiv:2607.11998 | Sensor-free Hs/Tp/direction from video with Airy-dispersion constraint; explicit geographically held-out test scenes | VERIFIED (arXiv page; preprint) |
| 31 | Physics-guided spatiotemporal learning for coastal wave peak period estimation from video | (authors on arXiv page) | 2026 | arXiv preprint | arXiv:2606.13302 | Physics-guided Tp estimation; scene-level stratified held-out split to avoid leakage | UNVERIFIED (author list not recorded) |

### G4. Cross-camera / cross-site generalization for coastal ML

| # | Title | Authors | Year | Venue | DOI / URL | Relevance | Status |
|---|---|---|---|---|---|---|---|
| 32 | Covariance-balanced source-free dual self-supervised learning for tsunami-related anomaly detection in coastal video | (authors in ASCE PDF) | 2026 | *Int. J. Disaster Risk Reduct.* / ASCE coastal risk journal | https://pubs2.ascee.org/index.php/IJRCS/article/download/2959/pdf | Coastal CCTV domain-shift factors (morphology, lighting, tide) treated explicitly; single-site limitation acknowledged | UNVERIFIED (venue/authors not confirmed) |

### G5. Tidal modulation of rip currents and surf hazards

| # | Title | Authors | Year | Venue | DOI / URL | Relevance | Status |
|---|---|---|---|---|---|---|---|
| 33 | Semi-empirical forecast modelling of rip-current and shore-break wave hazards | Castelle, Dehez, Savy, Liquet, Carayon | 2025 | *Natural Hazards and Earth System Sciences* 25(7):2379–2397 | 10.5194/nhess-25-2379-2025 | Physics-informed rip hazard model; hazard maximized at **lower tidal elevations**, validated against lifeguard-perceived hazard — direct process support for the I2 sign | VERIFIED (Crossref) |
| 34 | Usage of camera system to monitor the rip current characteristics along Kata Noi Beach, Phuket Province | (Thai authors) | 2025 | *Burapha Science Journal* | https://li05.tci-thaijo.org/index.php/buuscij/article/view/722 | Fixed CCTV + drone: channel rips most visible during ebb tides; tide-cycle control of rip visibility | UNVERIFIED (authors/DOI not confirmed) |

### G6. Breaking heterogeneity / surf-zone optical indices

No 2024–2026 work found computing an alongshore breaking-heterogeneity index comparable to BHI; closest are wave-by-wave U-Net breaking maps (row 9–10) and the flume geometry-sensitivity result (row 28), which independently supports the I1 finding that viewing geometry dominates cross-camera transfer.

---

## H. Implications for topic choice (2026-12-14)

1. **The core “deployment validity envelope” topic is unchanged and still unoccupied.** The two closest 2026 competitors (WaveBreakingNet; Ullah et al. fusion) evaluate on the same VWBT task but neither reports a camera-held-out panel, a majority-baseline reading, a construct audit against ξ₀, or an event-scale external test. The gap claimed in §1.2 of the manuscript survives the 2024–2026 refresh.
2. **The fusion ablation (video-only vs fusion at matched 5-epoch schedule) is now required, not optional.** Ullah et al. (2026) claim hybrid fusion gains on the standard split; without a matched-schedule camera-held-out ablation, a reviewer can ask whether the present fusion result is a real gain or an epoch-count artifact.
3. **New citations worth adding to the manuscript**: Ullah et al. 2026 (fusion competitor, Related work + Discussion), Yun et al. 2026 (viewing-geometry sensitivity, Discussion), Castelle et al. 2025 (tide sign, Results 3.3), Català-Gonell et al. 2026 preprint (platform-agnostic detection trend, Introduction; mark as preprint), Ishikawa et al. 2025 (fixed-camera operational detection, Introduction). Preprints should be flagged as such or omitted if the venue requires it.
4. **Do not chase**: tsunami-anomaly SSL (different task), RipAID benchmark adoption (would require new labels), China tides and WebCOOS archive (still Paper 2).
