# SurfHazard 执行状态（2026-08-14 恢复）

项目已从 `D:\Projects\20260522-Video-dataset-wave-breaking` **迁移到**
`I:\Projects\20260522-Video-dataset-wave-breaking`。
YAML 中的 `project_root` 改为相对路径 `"."`；脚本通过 `scripts/project_paths.py`
（`Path(__file__)` 向上查找 `config.yaml`）解析根目录，不再写死盘符。

锁定数字只允许来自 `outputs/locked_results_v1/`。禁止引用见
`outputs/locked_results_v1/DEPRECATED_NUMBERS.md`。

## 已完成（Day 0 + Week 1 + Week 2 余项 + Week 3 抽流）

- [x] VWBT Set_A / Set_B 站点 A–F 已在 `data/vwbt/extracted/`（Set_A mp4 stem = **9000**）
- [x] ERA5 逐 clip CSV（9000 行，100% 匹配）
- [x] BHI 全量 9000 clips → `outputs/bhi/bhi_features.csv`（锁定均值 **1.1401**；当时 `d_type=0`）
- [x] CRNN leave-one-camera-out 20 epoch（锁定均值 **54.21%**，Horace **28.04%**）
- [x] WebCOOS 相机目录 + Currituck rip-detection 10748 条
- [x] RipVIS 索引 / 视频级 BHI 子集（未解压 6.7GB `sampled_images.zip`）
- [x] XBeach smoke12 输入（现有 `params.txt` 已含 `thetamin`/`thetamax`；生成模板已补上）
- [x] Currituck real 4 情景已跑出 `xboutput.nc`；已用 netCDF4 从 `u_mean`/`zs_mean` 抽流（历史 JSON 的瞬时 `u_max=NaN` 是因为当时没读 mean 变量）
- [x] **地理纠正**：Figshare 包 A–F ≠ Bondi/Manly/Waikiki/Huntington/Norderney  
      来源：Yin et al. 2025 *Scientific Data* Table 1–2 + WebCOOS 目录
  - A n=1999：Currituck Hampton Inn + Jennette N/S（Outer Banks, NC）
  - B n=2558：Oak Island E/W（NC）
  - C n=642：Horace Caldwell Pier（Port Aransas, TX）
  - D n=466：`tmmc_prls` = Point Reyes National Seashore, CA（WebCOOS 页面确认）
  - E n=694：Huangcuo / 黄厝, Xiamen
  - F n=2641：Xisha Bay / 西沙湾, Quanzhou（**不是** Norderney，也不是黄厝）
- [x] `vwbt_master_metadata.csv` 重建：`has_set_a=True` **9000/9000**，`site=?` **0**，lat/lon 全填
- [x] NOAA 潮位改为真实站点（2023–2025 逐时预测）：
  - Duck FRF `8651370`（Currituck）
  - Oregon Inlet `8652587`（Jennette）
  - Southport `8659084`（Oak Island）
  - Port Aransas `8775237`（Horace Caldwell）
  - Point Reyes `9415020`（tmmc_prls）
- [x] `D_type` 改为泡沫空间/时间熵（不再因单一 VWBT 类别而置零）；70 clip 敏感性已写
- [x] 独立标签 vRCPI（按日期/视频 GroupKFold）→ `outputs/vrcpi_model/vrcpi_independent_report.md`
- [x] **Week 2 WebCOOS**：token 已写入 gitignored `accounts/.env`（未入仓库）；API smoke test 通过（84 cameras）
- [x] 窗口 stills（非百万图归档）：**151** 张（Currituck 142 / Jennette 6 / Oak Island 3），**38** 个日期（19 overlap + 19 non-rip）
- [x] 全 FOV 空间 BHI → `outputs/validation/webcoos/webcoos_window_bhi.csv`；报告 `webcoos_fov_bhi_report.md`
      - 最近邻 ±30 min vs rip：AUROC **0.5875** / AUPRC 0.384（n=142，pos=43）
      - 同日历日：AUROC **0.5974** / AUPRC 0.482（pos=54）
      - 对照锁定 VWBT-clip BHI+Hs+Tp **0.52**（实验不同：stills + 仅空间 BHI，无 Hs/Tp）。**未覆盖** `outputs/locked_results_v1/`
- [x] **Week 2 RipVIS Fig 4（空间一致性，补充实验）**
  - 官方 `RipVISv1.8.4_dataset_info.pdf` Source：本机索引 148 条中 internet 56 / unibuc 54 / unknown 28 / de_silva 10
  - 平台（论文映射，不编造）：`drone_or_phone` 54（Unibuc），`unknown` 94，**官方 fixed_camera = 0**
  - 磁盘 mp4=182（train 111 / val 35 / test 36）；索引 148；COCO train+val 处理后 **111** 视频（test 无 mask，不进 AUROC）
  - 视频级（train/val）：BHI AUROC **0.36**；G_gap AUROC **0.60**。低运动 proxy n=37 全是 rip，**无法算 fixed-cam AUROC**
  - 空间：has_rip n=89，沿岸 column IoU 均值 **0.35** / 中位 0.34，precision-at-gap 0.43，recall-at-gap 0.74
  - 图：`outputs/figures/fig4_bhi_ripvis_spatial.png` (+pdf)。锁定混合平台 AUROC **0.41 未覆盖**
- [x] **RipAID 补充**（非主结果）：2815 图，COCO pos=1527 / neg=1288；分层抽样 n=800。BHI AUROC **0.43**（D_type 0.57，G_gap 0.49）
- [x] **Week 3 netCDF 抽流**（未新跑 xbeach；不是 324 情景）：`outputs/simulation/currituck_real_extracted_flow.csv`
  - 符号：x=0 离岸边界，x 向岸增大；u>0 向岸，u<0 离岸；`u_offshore_max=max(-u)`。无 `v`
  - u_offshore_max：low_swell 0.0027 / median **0.181** / high 0.017 / storm 0.016 m/s
  - setup_grad_max：low_swell 9.3e-4（最大）；其余 ~1.7–3.6e-5

## 旧文件保留但不要再用

- `data/tides/waikiki_1612340_tides.csv`、`huntington_9410680_tides.csv`  
  **相机对不上**：当时按错误的 Waikiki/Huntington 映射下载。说明见 `data/tides/README_STATION_MATCH.md`。
- NDBC 浮标 51201 / 46025 同理（夏威夷 / 南加州），不是 NC/TX/CA Point Reyes。
- `outputs/vrcpi_model/vrcpi_model_report.md` 中 AUROC=1.00 为伪标签循环，**禁止入文**。

## 进行中 / 仍阻塞

- [x] **物理量 LOCO（2026-08-15）**：`bhi_phys` 均值 **55.6%**（US n=5652）；Horace 表格 77.3% vs 视频 28%。见 `outputs/innovation/i_phys_loco_report.md`
- [x] **D_type 敏感性扩大到 n=210**：均值 ΔBHI≈+0.10；不替换锁定 1.1401。`outputs/innovation/bhi_dtype_revision_n210.md`
- [x] 视频+物理融合 CRNN：Horace 5-epoch compare **exploratory only**（全局 z-score；86.8%）→ `physics_loco_horace.json`
- [x] **全 7 相机 physics-fusion LOCO 5ep seed=42（train-fold standardize）完成**
  - mean fusion acc **58.4%**（vs locked video 54.2%；不覆盖 locked）
  - Horace clean **73.5%**（bal 0.51；−18.1 pp vs majority 91.6%）— 低于 leaky 86.8%
  - tmmc **17.2%**（−81.5 pp vs 98.7% Surging majority；bal 0.58）
  - 见 `outputs/innovation/physics_loco_metrics.json`
- [x] **创新点 I1–I4（2026-08-15）**：决策见 `outputs/innovation/WEEK1_DECISION.md`。I2=**CORE**
- [ ] WebCOOS **video-archive** 仍未下
- [ ] CDS `~/.cdsapirc` ERA5 网格；Copernicus Marine 凭证
- [ ] RipVIS `sampled_images.zip` 解压（~6.7 GB）
- [ ] **9000 clip BHI 重算**（新 `D_type`）；锁定均值 1.1401 暂不替换
- [ ] 220 张人工泡沫验证仍待
- [ ] China 站点无 NOAA CO-OPS
- [ ] `report.html` 重生成
- [ ] multi-seed / 20-epoch fusion；physics shuffle control（可选）
- [x] ChatGPT 咨询（2026-08-16）：`outputs/innovation/chatgpt_consultation_log.md`

## 凭证（需用户）

- WebCOOS API token：**已配置**（`accounts/.env`，gitignored）
- CDS ~/.cdsapirc
- Copernicus Marine（可选）

## 本次恢复计划对照

| 项 | 状态 |
|----|------|
| Day 0 路径 / 地理 / 元数据 / DEPRECATED / STATUS | 完成 |
| Week 1 D_type 定义 + 小样本敏感性 | 完成（未跑 9000） |
| Week 1 独立标签 vRCPI | 完成（未覆盖 locked JSON） |
| Week 1 真实站点潮位 | 完成 |
| Week 1 XBeach thetamin 模板 | 完成（现成 smoke12 已有；生成器已补） |
| Week 1 netCDF 抽流 | **完成**（netCDF4；`u_mean`；4 情景，非 324） |
| Week 2 WebCOOS token + 窗口 stills + FOV-BHI | 完成（151 stills；未下 video-archive） |
| Week 2 RipVIS Fig 4 空间一致性 | **完成（补充）**：官方 fixed_camera=0；BHI AUROC 0.36 / G_gap 0.60；IoU 0.35；锁定 0.41 未动 |
| Week 2 RipAID 补充 | **完成（非主结果）**：n=800，BHI AUROC 0.43 |
| Week 3 新 xbeach 跑 | 未做（`xbeach` 不在 PATH） |
| 论文改写（内审草稿） | **完成**（HTML 未重生成；9000 BHI / 220 foam / CDS / video-archive 仍开） |
| 9000 BHI 重算 / 220 foam / CDS / video-archive | **仍开** |
