# Research report build notes

- Built: 2026-08-16T19:07:22
- Builder: `scripts/analysis/build_research_report_html.py`
- Sources: `research_report.md` + SciencePlots PNGs under `outputs/figures/`
- Outputs: `report.html`, `research_report.md`, `report.pdf` (see PDF status)
- HTML size: **1,854,154 bytes** (~1.77 MB)
- PDF status: **PASS via chrome.exe (exit=0)**

## Figures embedded (JPEG, max width 1600)

| stem | orig PNG bytes | embedded bytes | WxH |
|---|---:|---:|---|
| `fig1_study_framework` | 369,782 | 107,941 | 1600×1058 |
| `fig2_breaking_phase_space` | 355,425 | 107,436 | 1600×508 |
| `fig3_bhi_extraction` | 156,111 | 69,821 | 1600×923 |
| `fig4_bhi_ripvis_spatial` | 151,413 | 74,246 | 1600×513 |
| `fig5_xbeach_real_data` | 798,421 | 214,105 | 1600×1369 |
| `fig6_risk_screening` | 357,102 | 98,643 | 1600×505 |
| `fig_i1_domain_shift` | 340,279 | 164,449 | 1600×1174 |
| `fig_i2_tidal_modulation` | 397,510 | 142,402 | 1600×1171 |
| `fig_i3_iribarren` | 301,375 | 141,830 | 1600×1171 |
| `fig_i4_geometry_audit` | 367,585 | 132,572 | 1600×1171 |
| `fig_i5_physics_fusion` | 127,845 | 98,394 | 1600×783 |

## Locked / innovation numbers used (not invented)

- CRNN LOCO mean **54.21%**; Horace **28.04%**
- WebCOOS AUROC **~0.52**; RipVIS **~0.41**
- BHI mean **1.1401**
- I2 CORE tidal (US BHI low/high 1.180/0.940; Currituck P(rip) 0.270/0.231/0.186; clip AUROC 0.471)
- Fusion 7-cam mean **~58.4%**; Horace clean **~73.5%**; tmmc **~17.2%**

## 待补充

- 中国站点潮位（huangcuo / xishawan）无 NOAA CO-OPS，I2 仅覆盖美国相机子集
- WebCOOS video-archive 未下载
- 9000 clip 新 D_type 全量重算未完成（锁定均值 1.1401 暂不替换）
- 220 张人工泡沫验证仍待
- CDS ERA5 网格 / Copernicus Marine 凭证配置仍开
- RipVIS sampled_images.zip（约 6.7 GB）未解压
- fusion 多 seed / 20-epoch 与 physics shuffle control 为可选项，未作为主结果

## Non-actions

- No git commit / push / PR
- Did not rewrite `paper/manuscript_draft.md`
- Did not restore figure backups
- No WebCOOS tokens / `.env` content embedded
