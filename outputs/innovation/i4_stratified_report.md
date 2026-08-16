# I4 RipVIS geometric audit (stratified)

Supplementary. Locked mixed-platform AUROC **0.41** is unchanged. Official metadata has **0** fixed-camera flags.

- Labeled videos: **111** (pos=89, neg=22).
- Has-rip column IoU mean=0.355, precision-at-gap=0.433, recall-at-gap=0.740.

## Strata

| Stratum | n | pos | IoU | Prec | Rec | AUROC BHI | AUROC G_gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_labeled | 111 | 89 | 0.355 | 0.433 | 0.740 | 0.361 | 0.596 |
| drone_or_phone | 43 | 43 | 0.346 | 0.378 | 0.791 | NA | NA |
| unknown_platform | 68 | 46 | 0.363 | 0.489 | 0.692 | 0.319 | 0.519 |
| source_internet | 40 | 40 | 0.355 | 0.475 | 0.693 | NA | NA |
| source_unibuc | 43 | 43 | 0.346 | 0.378 | 0.791 | NA | NA |
| source_de_silva | 6 | 6 | 0.414 | 0.588 | 0.682 | NA | NA |
| landscape | 86 | 86 | 0.352 | 0.428 | 0.738 | NA | NA |
| portrait | 3 | 3 | 0.445 | 0.574 | 0.786 | NA | NA |
| low_motion_proxy | 37 | 37 | 0.367 | 0.448 | 0.762 | NA | NA |
| not_low_motion | 74 | 52 | 0.346 | 0.424 | 0.724 | 0.344 | 0.605 |
| has_rip_low_gap | 30 | 30 | 0.285 | 0.476 | 0.477 | NA | NA |
| has_rip_mid_gap | 29 | 29 | 0.385 | 0.419 | 0.805 | NA | NA |
| has_rip_high_gap | 30 | 30 | 0.396 | 0.408 | 0.940 | NA | NA |

## Threshold sweep (111 videos decoded; 89 has-rip)

Raising the foam-gap column threshold increases recall and IoU but **precision stays ~0.42–0.44**. Over-call is structural, not a bad default of 0.15.

| Gap thresh | IoU | Prec | Rec |
|---:|---:|---:|---:|
| 0.05 | 0.222 | 0.425 | 0.373 |
| 0.10 | 0.312 | 0.421 | 0.594 |
| 0.15 (paper default) | 0.355 | 0.433 | 0.740 |
| 0.20 | 0.384 | 0.437 | 0.834 |
| 0.30 | 0.412 | 0.442 | 0.931 |

## Design constraints

- Recall-at-gap ~0.74 with precision ~0.43: foam gaps cover most annotated channels but over-call.
- Official metadata has 0 fixed-camera flags; Unibuc = drone/phone only.
- Alongshore column overlap assumes a roughly shore-parallel FOV; bird's-eye drone views violate it.

## Files

- `outputs/innovation/i4_strata.csv`
- `outputs/innovation/i4_error_cases.csv`
- `outputs/figures/fig_i4_geometry_audit.png`
