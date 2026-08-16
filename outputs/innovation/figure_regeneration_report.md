# Figure regeneration report (SciencePlots)

**Date:** 2026-08-16  
**Executor:** local `vwbt-case` plotting workstream  
**Scope:** innovation figures I1–I5 + paper figures 1–6 (existing data only; no metric recomputation / no training)

## Environment

| Item | Value |
|------|--------|
| Python | `D:\miniforge3\envs\vwbt-case\python.exe` |
| matplotlib | 3.10.9 |
| **SciencePlots** | **2.2.2** |
| Styles applied | `['science', 'no-latex']` |
| **text.usetex** | **False** (no LaTeX toolchain detected / not used) |
| Latin font | Times New Roman (`font.family=serif`) |
| **CJK font** | **Microsoft YaHei** (registered; auto-switched on CJK glyphs at save) |
| `axes.unicode_minus` | False |
| PNG DPI | 300 |
| PDF | yes (alongside PNG where scripts already wrote both) |

Style helper: `scripts/analysis/plot_style.py` → `use_science_style()`.

Smoke test: `outputs/figures/_style_smoke_test.png` — Times Latin + 测试中文 (YaHei), no tofu.

## Backups

- Pre-overwrite backup: `outputs/figures/backup_pre_scienceplots/` (**41** files copied)
- Locked inputs **not** modified:
  - `outputs/locked_results_v1/` (timestamps unchanged; June / prior)
  - `outputs/leave_one_site_out/losoo_metrics.json` (LastWriteTime 2026-06-03; SHA256 `29F512F95A…74125D`)

## Regeneration method

- Plot-only orchestrator: `scripts/analysis/regenerate_scienceplots_figures.py`  
  Reads existing innovation CSV/JSON (`i1_camera_panel.csv`, `i2_tidal_summary.json`, `i3_*`, `i4_*`, RipVIS video CSV) and calls each script’s `_plot` — **does not rewrite locked metrics**.
- New: `scripts/analysis/plot_fig_i5_physics_fusion.py` from `outputs/innovation/physics_loco_metrics.json` (numbers unchanged).
- `fig5_xbeach_optimized.py`: SciencePlots + Times; **xarray → netCDF4** loader only (same NetCDF fields / same printed BHI_sim values).

## Figure status

| Figure | Outputs | Status | Notes |
|--------|---------|--------|-------|
| fig_i1_domain_shift | png+pdf | **PASS** | Visual QA OK (serif, inward ticks, readable) |
| fig_i2_tidal_modulation | png+pdf | **PASS** | From existing tide summary / CSVs |
| fig_i3_iribarren | png+pdf | **PASS** | From existing sweep / clip CSVs |
| fig_i4_geometry_audit | png+pdf | **PASS** | From RipVIS spatial CSV + strata |
| fig_i5_physics_fusion | png+pdf | **PASS** | **New**; fusion vs majority + chance + locked video LOCO mean |
| fig1_study_framework | png+pdf | **PASS** | |
| fig2_breaking_phase_space | png+pdf | **PASS** | Site labels dense (pre-existing layout); fonts OK |
| fig3_bhi_extraction | png+pdf | **PASS** | Schematic placeholders unchanged |
| fig4_bhi_ripvis_spatial | png+pdf | **PASS** | Forced restyle; locked AUROC 0.41 not recomputed |
| fig5_xbeach_real_data | png+pdf | **PASS** | NetCDF via netCDF4; BHI_sim still ~0.009–0.020 |
| fig6_risk_screening | png+pdf | **PASS** | |

### Not in this batch (out of scoped scripts)

- Supplementary `fig_s1`–`fig_s13`, `fig5b_correlation`, `fig5_xbeach_physical_validation` — left as pre-SciencePlots backups; not listed in the requested script set. Can be restyled later via the same `plot_style` helper.

### Failures

- None for scoped figures.
- Transient: `pip install xarray` failed (network IncompleteRead). Mitigated by using already-installed `netCDF4` in fig5.

## Git

- Workspace has **no** `.git` directory (`git status` → not a git repository).
- **No commit / push / PR** performed (per hard rules).

## How to re-run

```text
D:\miniforge3\envs\vwbt-case\python.exe scripts\analysis\regenerate_scienceplots_figures.py
D:\miniforge3\envs\vwbt-case\python.exe scripts\analysis\fig5_xbeach_optimized.py
```
