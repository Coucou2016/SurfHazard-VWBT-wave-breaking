# V2 peer-review diagnosis — hard issues only (2026-12-14)

Scope: data, figures, logic, language. Principle per V2: fix only what is needed to solve the problem; deliver a complete self-contained manuscript each time. Issues are ordered by severity. Each fix is concrete and minimal.

---

## A. Data / numbers

**A1. [HARD, blocking] Fusion gain is confounded by training schedule.**
The manuscript reports a 20-epoch video-only mean (54.21%) and a 5-epoch fusion mean (about 58.4%), then states the comparison "is descriptive" and that a matched same-epoch comparison "is not reported". A reviewer will ask the obvious question: is the +4.2 pp fusion gain real, or does it disappear at matched schedule? This is the single largest scientific gap in the current draft.
Fix: run the matched 7-camera video-only versus fusion ablation at 5 epochs, seed 42, train-fold standardization (same script with `--compare`). Report per-camera accuracy and balanced accuracy for both arms, the means, and the per-camera difference. Update Table 4 (or add a matched table), Fig. 6, and the abstract/§3.6/§4.2 wording. If the run fails, keep the descriptive wording and do not upgrade any fusion claim. Status at time of writing: run in progress (`physics_loco_compare_7cam_5ep.log`).

**A2. [HARD] tmmc fusion collapse needs one honest sentence in Results.**
Fusion drops tmmc from 76.8% (video) to 17.2% (fusion). The current draft reports the number but does not say what the reader should take from it beyond "camera dependent". With balanced accuracy 0.58 the model is not simply broken; it is shifting predictions onto minority classes against a 98.7% Surging prior.
Fix: add one sentence in §3.6 noting that at tmmc the fusion head reallocates predictions away from the near-pure Surging prior, raising balanced accuracy relative to raw accuracy, so raw accuracy and majority delta must be read together.

**A3. [MEDIUM] "AUROC about 0.52" is imprecise in a results table.**
Table 3 lists "about 0.52". V2 requires numbers a reviewer can check.
Fix: check `outputs/innovation/i4_stratified_summary.json` and report the exact value to two decimals in the table, or keep "0.52" as the rounded value consistently in text and table.

**A4. [MEDIUM] n for US tide subset stated twice with slight framing differences.**
5,652 US clips and 13 failed joins are stated in Methods; Results restates n=5,652. Fine, but the 13 failed-join count should appear once, in Methods, not be implied in Results. Fix: keep as is; no change needed beyond wording consistency.

**A5. [OK] Locked numbers verified against sources.** CRNN LOCO per-camera values in Table 2 match `outputs/leave_one_site_out/`; fusion values match `physics_loco_metrics.json`; I2 values match `i2_cluster_significance.*`; I3 values match `i3_iribarren_summary.json`; I4 values match `i4_stratified_summary.json`. No number changes without recompute.

---

## B. Figures

**B1. [HARD] Fig. 1 is a framework cartoon but is cited only once and carries no numbers.** Acceptable, but V2 asks each figure to answer a question. Fig. 1's question (what are the three validity tests) is fine; keep.

**B2. [HARD] Fig. 6 currently shows fusion-only bars.** After the matched ablation, Fig. 6 must show video-only versus fusion per camera at the same 5-epoch schedule, otherwise it cannot support the fusion conclusion. Fix: regenerate `fig_i5_physics_fusion.png` as grouped bars (video-only, fusion) per camera with the majority baseline marked, once the ablation JSON exists.

**B3. [MEDIUM] Panel letters and titles.** Current SciencePlots figures mix in-axes titles and no letters. V2 rule: panel letters (a), (b) only if present in the figure; prefer no in-panel titles. Fix: check `fig_i1`, `fig_i2`, `fig_i3`, `fig_i4`, `fig_i5`. Where panels exist, ensure the caption names them in order and the letters match the artwork. Do not add letters that are not drawn.

**B4. [MEDIUM] Fig. 2 caption promises "view covariates".** Confirm the current PNG actually shows the covariate panels; if it shows only accuracy versus baseline, trim the caption. Fix: inspect figure and align caption.

**B5. [OK] Figure width/typography.** PNGs are SciencePlots-styled at ~10 pt Times New Roman equivalents; DOCX inserts at 5.8 in (14.7 cm), within the 15–16 cm A4 guidance. No change.

---

## C. Logic

**C1. [HARD] The abstract's last two sentences state the contribution but the title still leads with "Camera-held-out validity".** The title is accurate but front-loads a method term. V2 wants a plain, meaningful title that highlights the innovation (the validity envelope). Fix: see title candidates in `v2_paper_plan.md`; recommend "A deployment validity envelope for shore-video wave-breaking inference in rip-current assessment" or keep current if the envelope phrasing tests as too abstract.

**C2. [HARD] §3.6 ends by disavowing the descriptive comparison, which currently undercuts the fusion section's purpose.** After the matched ablation, this paragraph can state a controlled result instead. If the ablation shows fusion still helps on mean, the paragraph gains substance; if not, the honest result (fusion redistributes rather than improves) is itself the finding.

**C3. [MEDIUM] Discussion §4.1 line "Cross-site evaluation in coastal video machine learning and environmental modelling supports the same separation of questions" cites van der Grinten (runup) and Shi & Cai (evapotranspiration).** Defensible but indirect. With the 2026 refresh, Ullah et al. (2026) and Yun et al. (2026) are closer: the former does fusion on the same task without camera-held-out evaluation, the latter shows viewing geometry controls classification reliability. Add both; they sharpen the gap and the mechanism sentence.

**C4. [MEDIUM] I2 claim sign support.** Castelle et al. (2025, NHESS) show lifeguard-perceived rip hazard maximized at lower tidal elevations at a meso-macrotidal beach. Cite in §3.3 or §4.1 as independent process support for the low-tercile BHI elevation. This strengthens the tide paragraph without changing any number.

**C5. [LOW] Limitations list is long and slightly log-flavored.** Compress: keep the ten substantive limits, drop phrasing that reads like an audit trail ("lie outside the present evidence base" → "are not covered here"). Keep all factual content.

---

## D. Language / format (V2 §10 + style)

**D1. [HARD] Em dashes used as explanatory devices** in a few places (e.g., abstract has none; body has a handful). Fix: replace with colons or restructure; do not blanket-delete where a true break is needed. Target: fewer than five in the whole paper.

**D2. [HARD] A–B–C quote-list and "not X, rather Y" patterns.** Current draft is mostly clean; the sentence "The intended contribution is not a state-of-the-art rip detector" is a mild "not X" construction. Acceptable once; ensure it is the only one.

**D3. [HARD] Abstract must not stack terms/numbers.** Current abstract carries many numbers (54.21%, 28.04%, 91.6%, 1.1401, 1.180, 0.940, [0.111, 0.369], 0.471, 0.52, 0.41, 1.07, 58.4%, 73.5%, 17.2%). V2 asks for a plain 8-sentence abstract with minimal number stacking. Fix: rewrite to 8 sentences; keep only the three most load-bearing numbers (LOCO mean with Horace contrast; the tercile contrast with CI; the near-chance AUROC summary), and move the rest to Results.

**D4. [MEDIUM] Mechanical connectors.** Scan for paragraph-initial "Moreover/Furthermore/Therefore"; the draft is mostly clean. Keep.

**D5. [MEDIUM] Table titles.** Shorten: Table 2 title is currently a full sentence. Use "Leave-one-camera-out CRNN accuracy against the held-out majority baseline" and move protocol detail (20 epochs) into a note. Same for Table 4.

**D6. [MEDIUM] Eq. references.** Draft uses "Eq. (\ref{eq:bhi})" once in body ("in Eq. (\ref{eq:iribarren})") — good; ensure no sentence-initial "Eq. (2)"; use "Equation (2)" at sentence start. Only one instance to check.

**D7. [MEDIUM] Figure citation style.** Draft uses "Figure 2 shows..." in body. V2 wants "Fig. 2" in text and "Fig. 2." in caption lead. This is a global change in the manuscript body (Fig. 1–6), plus caption leads already use "Figure N." — change caption leads to "Fig. N.".

**D8. [MEDIUM] No process/audit jargon in body.** Scan found the draft is clean of paths, scripts, seeds-as-values (seed 42 is a value; V2 forbids seed values as audit details — but "seed 42" in Methods is a reproducibility parameter; move to a single Methods sentence or keep once; recommend one mention only, and none elsewhere), "logged", "audit" (used as a noun for the Iribarren and geometry checks — replace with "check" or "comparison" where it reads as audit jargon; keep "construct audit" only if recast as "construct check"). Decide: replace "audit" with "check" throughout body for plainness.

**D9. [LOW] References order.** References are alphabetical, cited as author–year. V2's "cited in order" applies to numbered styles; author–year is fine for EM&S/Coastal Engineering. Keep alphabetical.

---

## E. Fix plan (minimal, in order)

1. Wait for ablation; if PASS, update Table 4/Fig. 6/§3.6/§4.2/abstract with matched numbers; if FAIL, leave descriptive wording and mark 未运行 in `v2_new_analysis.md`.
2. Rewrite abstract to 8-sentence plain structure (D3).
3. Title: adopt envelope-forward title (C1) after checking with plan.
4. Add Castelle et al. 2025 to §3.3/§4.1; add Ullah et al. 2026 and Yun et al. 2026 to Introduction/Discussion (C3, C4).
5. Language pass: em dashes, "audit"→"check", Fig./Eq. style, table titles (D1–D7).
6. Rebuild DOCX with V2 formatting (first-line indent, justified, bold headings, double paragraph spacing, centered figures, no table shading) and HTML (self-contained, updated captions).
7. Verification greps + DOCX read-back; then commit paper/docs only.
