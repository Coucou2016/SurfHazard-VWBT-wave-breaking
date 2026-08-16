# Deprecated vs locked numbers (v1, 2026-06)

Manuscript, `report.md`, `STATUS.md` (pre-recovery), and HTML drafts must **not** cite the left-hand values. Use only `outputs/locked_results_v1/` and this table.

| Forbidden / stale | Locked replacement | Why |
|-------------------|--------------------|-----|
| Horace CRNN **13.7%** (2-epoch) | **28.04%** (20-epoch LOCO) | Under-trained baseline, not the final run |
| CRNN mean **52.9%** (2-epoch) | **54.21%** (20-epoch mean) | Same; range [28.04, 76.82] |
| WebCOOS AUROC **0.59** | **0.52** | 0.59 was optimistic; locked 5-fold / conservative value |
| vRCPI AUROC **1.00** | **FORBIDDEN** | Circular: y = BHI percentiles, X = BHI components |
| vRCPI AUPRC **1.00** | **FORBIDDEN** | Same pseudo-label leak |
| BHI mean other than **1.1401** | **1.1401** (std 0.721) | Confirmed on 9000 clips; `d_type` was 0 for all rows |
| Bondi / Manly / Waikiki / Huntington / Norderney as packs A–F | Real cameras (Currituck+Jennette / Oak Island / Horace Caldwell / Point Reyes `tmmc_prls` / Huangcuo / Xisha Bay Quanzhou) | Figshare A–F IDs kept; geography in `configs/project.yaml` |
| Waikiki / Huntington tides as “VWBT US sites” | Duck 8651370, Oregon Inlet 8652587, Southport 8659084, Port Aransas 8775237, Point Reyes 9415020 | Old files remain in `data/tides/` but are mismatched |

Independent (non-circular) vRCPI ceilings already locked:

- WebCOOS Currituck BHI+Hs+Tp AUROC = **0.52**
- RipVIS BHI-only AUROC = **0.41**

Do not overwrite files in this directory. New independent-fit metrics go to `outputs/vrcpi_model/vrcpi_independent_*.md|json`.
