# I2 Tidal modulation and scale mismatch

**Decision: CORE.** BHI and independent same-date rip prevalence both rise at low water, while clip-level BHI AUROC stays near chance: treat I2 as the paper core (conditional probability / scale mismatch), not as a detector result.

- US clips with interpolated tide: **5652** / 9000 (China excluded: 3335).
- Timebase: GMT/UTC (CO-OPS time_zone=gmt; clip_id trailing Z).
- Currituck clips with same-date / ±30 min labels: **1289**.
- WebCOOS rip detections with tide: **10457** / 10748.

## BHI vs water-level tercile (US cameras, station-specific cuts)

| Tercile | Mean BHI |
|---|---:|
| low | 1.180 |
| mid | 1.041 |
| high | 0.940 |

Low − high mean BHI = **0.240** (permutation p=0.0005, n_perm=2000).
Mann–Whitney p=0.0000.
Spearman BHI vs η: ρ=-0.083, p=0.0000.

## Independent rip labels vs tide (Currituck)

Same-date prevalence (locked-style y):

| Tercile | n | pos | P(y=1) |
|---|---:|---:|---:|
| low | 430 | 116 | 0.270 |
| mid | 429 | 99 | 0.231 |
| high | 430 | 80 | 0.186 |

Clip-level BHI AUROC (same-date) = **0.471** (locked reference 0.52 is BHI+Hs+Tp logistic, different protocol).
±30 min AUROC = 0.486.

AUROC within tercile (same-date):
- low (n=430): 0.552
- mid (n=429): 0.466
- high (n=430): 0.363

## Rip detections vs background tidal phase (Duck)

Detections are case-only; background is hourly Duck predictions over the same date span.

| Phase bin | Detections | Background | Daylight detections |
|---|---:|---:|---:|
| low_water | 0.267 | 0.275 | 0.276 |
| ebb | 0.279 | 0.242 | 0.253 |
| flood | 0.220 | 0.242 | 0.252 |
| high_water | 0.233 | 0.242 | 0.219 |

## Caveats

- China cameras (huangcuo, xishawan) excluded: no NOAA CO-OPS station.
- WebCOOS catalog is detection products, not a complete hourly presence/absence series; case-vs-background tide uses Duck hourly predictions over the detection date span as the null.
- YOLO detections are likely daylight-biased; daylight-only phase fractions are reported.
- Clip-level same-date labels match the locked 295/1289 construction (116+99+80 = 295).
- Raw detection catalog vs Duck background hours is **not** low-water-heavy (slightly ebb-heavy); do not cite it as the CORE result.
- ±30 min prevalence is highest in the **mid** tercile (0.172 vs low 0.088): instantaneous matching is weaker than the daily envelope.

## Files

- `outputs/innovation/i2_clips_with_tide.csv`
- `outputs/innovation/i2_currituck_clips_labeled.csv`
- `outputs/innovation/i2_rip_detections_with_tide.csv`
- `outputs/innovation/i2_tidal_summary.json`
- `outputs/figures/fig_i2_tidal_modulation.png`
