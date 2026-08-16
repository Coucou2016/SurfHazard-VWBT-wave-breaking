# Round 2 — Style imitation (EM&S / Coastal Engineering register)

**Repo:** https://github.com/Coucou2016/SurfHazard-VWBT-wave-breaking  
**Raw brief:** https://raw.githubusercontent.com/Coucou2016/SurfHazard-VWBT-wave-breaking/main/outputs/innovation/chatgpt_rounds/r02_style_imitation.md  
**Chat (continue same isolated SurfHazard thread):** after reading this brief  
**Prior Round 1:** separation scrub already applied locally; Abstract/Intro below are the **post-R1** text.

---

## Goal

Diagnose Abstract + Introduction register against model papers and propose **rewritten Abstract and Introduction** in target journal tone. Local executor will **rewrite**, not paste wholesale.

---

## Model papers (please open / web-search)

1. van der Grinten et al. (2025), *Coastal Engineering*, 200, 104757. DOI: https://doi.org/10.1016/j.coastaleng.2025.104757  
2. Shi & Cai (2025), *Environmental Modelling & Software*, 187, 106383. DOI: https://doi.org/10.1016/j.envsoft.2025.106383  

Also useful: Elsevier EM&S / CE author guidelines (high-level tone only).

---

## Known facts (do not invent or change)

BHI mean **1.1401**; CRNN LOCO **54.21%**; Horace **28.04%**; WebCOOS **~0.52**; RipVIS **~0.41**; I2 ΔBHI ≈ **0.24**, CI **[0.105, 0.369]**; fusion **~58.4%** (Horace **73.5%**, tmmc **17.2%**); 5-ep vs 20-ep descriptive; three mismatches; diagnostic benchmark not SOTA detector.

---

## Constraints

- No local paths, tooling, agent notes, secret runbooks.
- Honest negative/mixed AUROC 0.41–0.52.
- Prefer EM&S evaluation-led clarity or CE process-led clarity; either is fine if consistent.
- Keep citations already present; do not invent new references without DOI.
- Deliver **style diagnosis** + **full rewritten Abstract** + **full rewritten Introduction** (same scientific claims).

---

## CURRENT Abstract (post-R1)

Shore-based video is a continuous coastal observation resource, but computer-vision skill on breaker labels does not by itself establish transferable process inference for rip-current potential. We treat validation as three distinct questions — camera transfer (domain), visual versus hydraulic breaker taxonomies (construct), and condition-scale heterogeneity versus instantaneous rip discrimination (scale) — on the public VWBT collection (9,000 clips; 15 cameras at six sites) with a 7-camera-group LOCO analysis subset, NOAA CO-OPS tide joins for United States cameras, and independent WebCOOS / RipVIS labels. The Breaking Heterogeneity Index (BHI) mean is **1.1401**. A ResNet-18 + BiLSTM CRNN reaches leave-one-camera-out mean accuracy **54.21%** (Horace **28.04%** versus a **91.6%** held-out Spilling prevalence benchmark). On 5,652 US clips, pooled BHI is higher at low than high water-level terciles (**1.180** vs **0.940**, Δ **+0.240**); a camera-day cluster bootstrap (5,000 resamples of 262 camera-days) yields 95% CI **[0.105, 0.369]** for that Δ (two-sided *p* ≈ 0.0004), while a naïve clip-level permutation (*p* = 0.0005) is retained only as a sensitivity. At Currituck, the fraction of clips carrying a positive same-date rip-catalog label decreases across low/mid/high terciles (**0.270 / 0.231 / 0.186**); that date-level indicator is not an instantaneous rip observation. Clip-level BHI AUROC remains **0.471**; external rip discrimination stays near chance (WebCOOS **~0.52**; RipVIS **~0.41**). An Iribarren audit finds **zero** clips with ξ₀ ≥ 2 (max ξ₀ = 1.07). A leak-safe 5-epoch video+physics fusion run attains an unweighted seven-group mean of **~58.4%** (Horace **73.5%**; tmmc **17.2%**); because the primary video benchmark used 20 epochs, the **58.4%** versus **54.21%** contrast is descriptive rather than a matched ablation. The contribution is a validity envelope for shore-video ML, not a detector claim: tide-associated BHI structure does not license event-scale rip inference, and physics fusion is not a camera-invariant remedy for domain shift.

---

## CURRENT Introduction (post-R1)

Shore-mounted cameras already watch many recreational beaches. The frames encode wave breaking, foam structure, and, indirectly, setup patterns that matter for rip-current circulation (Pitman et al., 2016; Castelle et al., 2016). Agencies and researchers therefore treat continuous video as a candidate observation system for nearshore hazard context, complementary to coarse forecasts and sparse in-situ sensors (Dusek and Seim, 2013; Casper et al., 2024; Dusek et al., 2019; Sun et al., 2025).

Computer vision has made rapid progress on related tasks. Region-based and flow-based rip detectors, mobile real-time systems, and instance-segmentation benchmarks report strong within-source skill (de Silva et al., 2021; Mori et al., 2022; McGill and Ellis, 2022; Zhu et al., 2022; Khan et al., 2025; Dumitriu et al., 2025; Rampal et al., 2022). Parallel work classifies breaker morphology from video or infrared imagery and, more recently, adapts wave-by-wave breaking identification across sites with transfer learning and human-in-the-loop correction (Buscombe and Carini, 2019; Sáez et al., 2021, 2026; Yin et al., 2025; Robertson et al., 2026). Controlled flume studies further show that breaker-type classifiers can be highly accurate when domain shift is limited (Robertson et al., 2026). Honest coastal video–ML evaluations also document failure on unseen conditions as a scientific result rather than a footnote (van der Grinten et al., 2025).

These advances leave three validation questions open, and they are not the same question. First, does a visual breaker classifier trained on other cameras transfer when an entire camera is held out (domain mismatch)? Second, do public visual Spilling / Plunging / Surging labels coincide with hydraulic Iribarren regimes (construct mismatch)? Third, does a video index of alongshore breaking heterogeneity that tracks tidal condition also discriminate instantaneous rip presence at clip or video scale (scale mismatch)? Tide-dependent foam and breaking distributions are already documented on individual beaches (Yin et al., 2024; Bruneau et al., 2009, 2014). The outstanding claim is therefore not that tides affect breaking, but whether condition-scale structure licenses event-scale rip inference from the same optical cue.

Here we assemble a diagnostic multi-test on VWBT and independent rip sets. We report leave-one-camera-out CRNN accuracy against chance and majority baselines; tide-conditioned BHI and same-date Currituck rip prevalence; primary WebCOOS and RipVIS AUROCs; an Iribarren label audit; and leak-safe physics-informed fusion under the same camera-held-out protocol. The contribution is a deployment-validity benchmark organized around the three mismatches above, in the spirit of site-extrapolation evaluation in environmental modelling (Shi and Cai, 2025). We do not claim a state-of-the-art rip detector.

---

## Explicit deliverables

1. **Style diagnosis** (≤12 bullets): what matches / mismatches van der Grinten 2025 and Shi & Cai 2025 (sentence rhythm, hedging, contribution placement, lit density, methods foreshadowing).
2. **Rewritten Abstract** (full text; keep all locked numbers; may compress sensitivity *p* detail).
3. **Rewritten Introduction** (full text; 3–5 paragraphs; keep three-mismatch spine; keep key citations).
4. **3–5 micro-edits** for Methods/Results tone only (not full rewrite).
5. **Do-not-touch list** for numbers/claims.
