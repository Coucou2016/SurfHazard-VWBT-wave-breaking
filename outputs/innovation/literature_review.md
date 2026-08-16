# Literature review — verified citations (SurfHazard / VWBT paper 1)

Local verification date: 2026-08-16. Status: **VERIFIED** = title/authors/year/venue/DOI confirmed via publisher, DOI resolver, NOAA IR, CVF, MDPI, AMS, or institutional repository. **UNVERIFIED** = ChatGPT-suggested or incomplete confirmation — do not cite in manuscript until checked.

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
| Sun et al. 2025 *JGR Oceans* “Comprehensive Assessment… Low-Energy Rip Currents” DOI 10.1029/2024JC022214 | Plausible; **confirm authors/pages before manuscript** | UNVERIFIED |
| Robertson et al. authorship of CE 104902 | Crossref-verified 2026-08-16 (see row 13) | **VERIFIED** — safe to cite |
| Exact prior of “strict zero-label LOCO on VWBT 3-class types” | ChatGPT: **NOT FOUND** — agree; claim gap narrowly | N/A (gap claim) |

---

## F. Explicitly do **not** invent / do not elevate

- Any citation without VERIFIED status above.
- Nature / Science Advances framing papers as style models for *our* AUROC 0.41–0.52 story.
- Deprecate Bondi/Norderney geography papers as site maps for VWBT A–F (local geography correction already done).
