# Paper framework (nature-skills compliant) — SurfHazard / VWBT paper 1

**Status:** framework only — full manuscript deferred until figures (parallel workstream).  
**Axes (nature-writing):** `task=manuscript`, `paper_type=research` (diagnostic / methods-heavy research), `journal=generic` → target **EM&S or Coastal Engineering**, `language=en`.  
**One-sentence argument:**

> In shore-video nearshore monitoring, we show that breaking heterogeneity is tidally organized yet camera-dependent visual breaker classification and physics fusion do not yield uniform cross-camera or event-scale rip inference, using VWBT LOCO, NOAA-tide joins, Iribarren audits, and independent WebCOOS/RipVIS tests — with boundaries set by China-tide absence, 7-camera analysis subset, and leak-safe evaluation only.

**Terminology ledger (canonical):** VWBT; BHI (locked mean **1.1401**); CRNN LOCO mean **54.21%**; Horace **28.04%**; WebCOOS AUROC **0.52**; RipVIS AUROC **0.41**; I2 CORE (BHI low/high **1.180/0.940**; Currituck P(rip) **0.270/0.231/0.186**; clip AUROC **0.471**); ξ₀ / Iribarren audit; leak-fixed fusion mean **58.4%** (Horace clean **73.5%**; tmmc **17.2%**); Horace leaky **86.8%** = exploratory only.

---

## 1. Target journal and genre

| Priority | Venue | When |
|---|---|---|
| **1 (preferred if methods-led)** | *Environmental Modelling & Software* | Lead with LOCO protocol, domain diagnostics, leakage control, construct audit, external falsification, conditional fusion |
| **1′ (co-equal if process-led)** | *Coastal Engineering* | Lead with I2 tidal scale-mismatch + breaking/rip process discussion; still report majority baselines |
| **Deferred** | *Communications Earth & Environment* | Only if I2 is broadened (cluster-aware stats, multi-site tide story, stronger mechanism) |
| **Out** | Nature / Nature Communications / Science Advances | Independent AUROC 0.41–0.52; not a discovery glamour claim |

**Genre:** diagnostic / deployment-validity **benchmark**, not SOTA detector.

---

## 2. Model papers to imitate (verified)

| Role | Paper | DOI | What to copy |
|---|---|---|---|
| **CE style model** | van der Grinten et al. (2025) *Coastal Engineering* — wave runup from video (CC + ML) | [10.1016/j.coastaleng.2025.104757](https://doi.org/10.1016/j.coastaleng.2025.104757) | Coastal problem first; independent/manual checks; **ML failure on unseen data as a result**; applicability envelope |
| **EM&S structure model** | Shi & Cai (2025) *Env. Modelling & Software* — DANN / leave-one-site extrapolability for ET | [10.1016/j.envsoft.2025.106383](https://doi.org/10.1016/j.envsoft.2025.106383) | Extrapolation as first-class question; heterogeneous site outcomes; evaluation protocol as contribution |
| **Adjacent contrast (cite, don’t imitate structure)** | Sáez et al. (2026) *Coastal Engineering* — TL + HITL multi-site breaking ID | [10.1016/j.coastaleng.2026.104954](https://doi.org/10.1016/j.coastaleng.2026.104954) | Shows *target-domain adaptation* restores skill; our paper asks the *zero-shot LOCO* question |

Full verified bibliography: `literature_review.md`.

---

## 3. Nature-skills structure map

Follow research hourglass + evidence ladder (`article-architecture.md`):

`field need → bottleneck → move → decisive evidence → implication → boundary`

| nature-writing section job | Our manuscript block |
|---|---|
| Intro funnel (stake → bottleneck → gap → study) | Three validation mismatches (domain / construct / scale) |
| Results ladder | Overview → LOCO credibility → I2 CORE → external falsification → I3 audit → fusion stress test |
| Discussion widen | Three mismatches → implications for coastal-video ML → limitations |
| Conclusion (4-part) | Contribution + decisive numbers + implication + boundary |
| Abstract last | Distill after Results fixed |

Drafting order later: Results → Intro/Conclusion → Title → Discussion → Methods → Abstract.

---

## 4. Section-by-section framework + result mapping

### Working titles

- *When wave-breaking classifiers leave the camera: domain shift, physical label mismatch, and scale limits for rip-current inference*
- Process-leaning CE alt.: *From tidal breaking heterogeneity to rip-current inference: scale, label, and camera-transfer limits in shore-video observations*

### Abstract (write last)

1. Shore video as coastal observation.  
2. CV progress ≠ validated transfer / event discrimination.  
3. Diagnostic multi-test on VWBT + independent rip sets.  
4. Quantitative CORE: I2 ΔBHI + near-chance AUROC; LOCO 54.21% with majority baselines; fusion 58.4% camera-dependent.  
5. Implication: validity envelope, not detector claim.  
6. Boundary: 7-cam subset; US tides; leak-safe fusion only.

### 1. Introduction

Do **not** open as “we detect rips.” Open as observation-system validity.

| ¶ | Job | Content |
|---|---|---|
| 1 | Context | Shore video encodes breaking / setup relevant to rips (Pitman; Castelle review) |
| 2 | Prior | CV rip & breaking progress (de Silva; Mori; McGill; YOLO-Rip; RipFinder; RipVIS; VWBT; Sáez 2021/2026) |
| 3 | Gap | Three distinct questions: camera transfer? visual≡hydraulic regimes? condition-scale BHI ≡ instantaneous rip? |
| 4 | Move | Five RQs (I1, I2a, I2b, I3, fusion); contribution = **diagnostic benchmark** |

### 2. Data and evaluation design

| Subsection | Maps to |
|---|---|
| 2.1 VWBT + **7-camera analysis subset** | Yin 2025: full set = **15 cameras / 6 sites**; Methods must state inclusion rule for 7 LOCO cameras |
| 2.2 Independent rip sets | WebCOOS (AUROC **0.52** locked protocol); RipVIS (**0.41**); Currituck same-date labels |
| 2.3 Validation hierarchy | L1 within-source → L2 LOCO → L3 physics/fusion LOCO → L4 external falsification; **majority baselines mandatory** |
| 2.4 BHI + tides | US n=5652; NOAA CO-OPS predictions; China excluded |
| 2.5 Iribarren audit | ξ₀ inputs + uncertainty before results |
| 2.6 Fusion arms | video / physics-only / video+physics; train-fold standardize only |

### 3. Results (evidence ladder)

| Subsection | Result IDs | Locked / agreed numbers |
|---|---|---|
| **3.1 I1** Camera-held-out domain dependence | I1 | CRNN LOCO mean **54.21%**; Horace **28.04%** vs majority **91.6%**; tmmc majority Surging **98.7%** |
| **3.2 I1 diagnosis** Prior + view, not blur QA | I1 | Sky/brightness associations; descriptive n=7 |
| **3.3 I2a CORE** Tide-conditioned BHI | I2 | US BHI low/high **1.180/0.940** (Δ**+0.240**, perm p=0.0005); Currituck P(rip) **0.270/0.231/0.186** |
| **3.4 I2b CORE** Scale-mismatch falsification | I2 + locked | Clip BHI AUROC **0.471**; WebCOOS **0.52**; RipVIS **0.41** — do **not** flip 0.41 |
| **3.5 I3** Construct mismatch | I3 | 0 clips ξ₀≥2; 3-class ξ₀ acc ~**0.50**; “not interchangeable” wording |
| **3.6 Fusion** Camera-dependent, not uniform | physics LOCO + fusion | Physics-only US **55.6%**; leak-fixed fusion mean **58.4%**; Horace clean **73.5%** (−18.1 pp vs majority); tmmc **17.2%** |
| Supplement / appendix | I4; leaky Horace | Foam-gap IoU **0.35** / recall **0.74** / precision ~**0.43**; **86.8%** leakage appendix only |

### 4. Discussion (three mismatches)

1. **Domain mismatch** — LOCO vs VWBT internal benchmark vs Sáez TL+HITL adaptation.  
2. **Construct mismatch** — visual VWBT labels vs Battjes ξ₀.  
3. **Scale mismatch** — tide→condition→BHI ≠ clip→rip detector.  
4. Fusion = conditional complementary info, not camera-invariant fix.  
5. Evaluation recommendations (EM&S-valuable checklist).  
6. Limitations: 7-cam subset; China tides; prediction tides; clip pseudoreplication; mixed breakers in clips.

### 5. Conclusions (four beats)

1. Camera extrapolation ≫ within-domain classification.  
2. BHI carries reproducible tidal-scale structure.  
3. That structure does not yield reliable instantaneous rip discrimination (0.41–0.52).  
4. Fusion is domain-dependent; visual≠hydraulic taxonomies without audit.  
   Boundary: US-tide subset; leak-safe metrics; no SOTA claim.

### Figures (owned by parallel workstream — do not regenerate here)

| Fig | Content |
|---|---|
| 1 | Conceptual: domain / construct / scale mismatches + workflow |
| 2 | Per-camera LOCO vs majority baselines |
| 3 | I2 BHI vs tide + Currituck P(rip) |
| 4 | External rip discrimination (three protocols) |
| 5 | ξ₀ vs VWBT class (empty Surging column) |
| 6 | Video / physics / fusion by held-out camera |
| S | I4 foam-gap; optional leakage sensitivity |

---

## 5. Fusion framing (approved sentence)

> Physics-informed fusion produced a modest increase in mean camera-held-out accuracy (**58.4%** vs locked video **54.21%**), but the effect was strongly domain dependent. Horace showed partial recovery to **73.5%**, yet remained below its **91.6%** majority baseline, while tmmc collapsed to **17.2%**. Added physical variables therefore cannot be interpreted as a camera-invariant remedy for visual domain shift. The exploratory Horace **86.8%** (global z-score) is excluded from primary tables.

---

## 6. Narrative risks (adopted)

| Risk | Mitigation |
|---|---|
| Four disconnected negatives | Three-mismatch spine |
| Overclaim I2 novelty | Cite Yin 2024; claim **scale mismatch** |
| Call VWBT labels “wrong” | “construct non-equivalence” |
| Clip-level p overstates independence | Pre-submission cluster-aware check (noted) |
| Fusion cherry-pick Horace | Always show full 7-cam + majority Δ |
| Leaky 86.8% contamination | Appendix only |
| Promise rip detection | Frame as falsification of detector inference |
| Flip RipVIS AUROC | Forbidden |
| 7 vs 15 cameras | Methods P0 wording |

---

## 7. Forbidden numbers / claims (unchanged)

See `outputs/locked_results_v1/DEPRECATED_NUMBERS.md`. Never: AUROC 1.00; Horace 13.7%; CRNN 52.9%; WebCOOS 0.59 as locked; Bondi/Norderney geography; “324 XBeach cases”; “BHI detects rips”; elevate fusion above I2 CORE.

---

## 8. Next (later synthesis step)

After figures ready: draft Results first per nature-writing workflow; then Intro/Discussion; polish with nature-polishing; do **not** write full manuscript in this step.
