# SurfHazard 执行状态（2026-12-14 surv_strat **7/7 完成**）

项目根目录：`I:\Projects\20260522-Video-dataset-wave-breaking`
（旧路径 `D:\Projects\...` 已不存在；脚本经 `scripts/project_paths.py` 解析相对根目录。）

锁定数字只允许来自 `outputs/locked_results_v1/`。禁止引用见
`outputs/locked_results_v1/DEPRECATED_NUMBERS.md`。

## 2026-12-14 (下午) V2 论文 — 匹配 5-epoch 消融 **完成 14/14**

**Matched video-only vs fusion ablation：PASS。** 单一次干净确定性运行（resilient epoch-checkpoint runner，seed 42，train-fold-only 标准化），7 相机 × 2 臂全部完成。

| 指标 | 值 |
|------|----|
| **video-only mean（5ep）** | **0.5410** |
| **fusion mean（5ep）** | **0.5750** |
| **fusion − video** | **+3.40 pp**（强相机依赖：horace +32.1 / jennette +19.7；tmmc −20.8 / huangcuo −6.5 / xishawan −4.6） |

- 数据：`outputs/innovation/physics_loco_compare_7cam_5ep_v2.ndjson`（14 行）→ `physics_loco_compare_metrics.json` + `physics_loco_compare_7cam_5ep_summary.csv`
- 运行说明/命令/环境/种子/确定性验证：`outputs/innovation/v2_new_analysis.md`
- 确定性：currituck video_only 三次独立进程均 = **0.6369**（bit-exact）
- 论文 Table 4 / Fig. 6 / §3.5 / §4 / Conclusion 5 已更新；移除“非匹配消融”保留措辞
- 关键操作事实：训练进程 RSS 恒定 ~1163MB，**无内存/时间系统杀**；早前“被杀”系 Cursor Shell ~480s 自动后台化阻断了我的前台调用。用后台进程跑即可，epoch-checkpoint 为安全网
- 历史 `surv_strat` capped 数字（VO 0.4811 / fu 0.6348）**勿**用于论文——论文用本干净匹配表

## 2026-12-14 本会话结论

| 任务 | 状态 |
|------|------|
| Core data 7/7 | **保持完成**（~55+ GB） |
| BHI D_type 全量重算 | **完成 9000/9000** → `outputs/bhi/bhi_features_dtype_rev.csv`（**未**覆盖锁定） |
| RipVIS `sampled_images.zip` | **已完成解压** + `sampled_images_index.csv`（18389） |
| CDS ERA5 月网格 | **E/2024-02 已落盘**（253785 B）；**E/2024-03 已提交** job `1a810631…` + waiter PID **42280**（一次一个） |
| Physics LOCO v2 | **mini 7/7**；**surv** 7/7（**unsafe**）；**surv_strat 7/7**（分层 cap 后可引 6-cam excl. tmmc） |
| Cross-dataset validation | **已刷新**（dtype_rev）→ `outputs/validation/dtype_rev/` |
| WebCOOS curated | **5/5 相机 ok**：18 clips / ~2.74 GB（含 oak_island + hampton_inn_vb 补窗） |
| Copernicus Marine | smoke OK + **扩窗** → `wave_subset_huangcuo_2024w1w2.nc`（124 KB，01–14） |

### BHI D_type 终值（2026-12-14 ~14:18）

- 输出：`outputs/bhi/bhi_features_dtype_rev.csv`（n=**9000**；MD5 ≠ locked）
- 锁定对照（勿替换）：locked mean **bhi=1.1401**, **d_type=0**
- 修订：mean **bhi=1.23913**, **d_type=0.49527**（std d_type≈0.125）
- 按 breaking_type（count / mean bhi / mean d_type）：
  - Plunging 3000 / 1.2011 / 0.5240
  - Spilling 3000 / 1.1531 / 0.5011
  - Surging 3000 / 1.3632 / 0.4606
- 进度文件终态：`outputs/bhi/bhi_dtype_rev_progress.json`

### RipVIS

- `train/sampled_images.zip` Expand-Archive **DONE**（`outputs/bhi/ripvis_extract_done.txt`）
- **18389** jpg；索引：`data/ripvis/sampled_images_index.csv` + 既有 `ripvis_index.csv` **46576** frames

### ERA5 / CDS

**库存（`data/era5/`，2026-12-14 ~15:11 CST）**

| 文件 | 字节 | 备注 |
|------|------:|------|
| `era5_smoke_huangcuo_20240101.nc` | 25705 | smoke |
| `era5_E_Huangcuo_2024_01.nc` | 261541 | 旧命名；磁盘为 ZIP（oper+wave） |
| `era5_E_Huangcuo_Xiamen_2024_02.nc` | **253785** | **已落盘**；ZIP（oper+wave），与 Jan 同形态 |
| `era5_E_Huangcuo_Xiamen_2024_03.nc` | — | **未到**；已排队 |

- **E/2024-02 完成**：job `1ece58ae-b57e-4cf7-8b6b-98811606620d` → `successful`（~07:02Z）；原 waiter PID 68924 在 results 解析处 bug（`asset.value` 当 URL）；已手动下载 ZIP 落盘后杀旧 waiter
- **E/2024-03 已提交（仅此一个）**：job `1a810631-488d-4b09-be7d-deb0860bb7b6`（created 07:11Z，`accepted`）
  - waiter：**PID 42280** → `wait_cds_job_download.py --job-id 1a810631… --out …_2024_03.nc`
  - 日志：`outputs/era5_E_2024_03_wait.log` / `.out`；job JSON：`outputs/era5_E_2024_03_job.json`
- waiter 脚本已修：递归找 `href`、保留 CDS ZIP 原样；支持 `--job-id/--out/--log`
- **下一步**：等 03 落盘且 size 正常后，再 **一次一个** 提下一月/下一站；勿并行 CDS
- 若 `accepted` 自 `updated` 起 >6h 无进展：记入本 STATUS 后停（勿 spam）

### Physics LOCO v2

- **诊断**：全折 `EXITCODE=-1` → `outputs/innovation/physics_loco_kill_diagnosis.md`
- **mini**：`--max-train 512 --epochs 2` → 7/7；mean≈**0.7623**（不可当论文数字）
- **survivor `surv`（历史；citation-unsafe）**：前缀 `[:max_n]` + CSV 按类排序 → 4 折 maj=1.0
  - raw mean VO **0.4475** / fusion **0.5692** — **勿引用**
  - 审计：`outputs/innovation/physics_loco_survivor_integrity.md` + `physics_loco_survivor_summary.md`
- **`surv_strat`（完成 7/7；post-fix）**：分层 `cap_fold_lists()` + `--run-tag surv_strat`
  - 预算同 survivor：`--epochs 3 --max-train 2048 --max-valid 256 --batch-size 8 --ckpt-every 64`
  - 墙钟：2026-12-14 **15:13–15:50**；**无需 relaunch**（每 cam ~5 min，1 attempt）
  - 环境：`force-prompting`（CUDA）；`vwbt-case` 为 CPU torch → `blocked_no_cuda`
  - 冒烟：`scripts/models/test_cap_fold_lists.py` **ALL PASS**；日志可见 valid 三类混入（非 256/0/0）
  - **citation-preferred mean（excl. tmmc，n=6）**：VO **0.4811** / fusion **0.6348**（Δ **+15.36** pp）；raw7=0.4487/0.5926
  - tmmc 仍近单类 valid 0/3/253（maj≈0.99）→ **必排除**
  - 汇总：`outputs/innovation/physics_loco_surv_strat_summary.md` + `physics_loco_surv_strat_incremental.json`
  - 勿覆盖 `outputs/locked_results_v1/`；仍为 capped 3ep，勿盲 vs locked 全折
- 未 capped 的 5ep 全折仍阻塞；`surv_strat` 为 citation-safer 的 capped 近全量路径

### Cross-dataset validation（dtype_rev）

- 输入：`outputs/bhi/bhi_features_dtype_rev.csv`（非 locked 零 d_type）
- 输出：`outputs/validation/dtype_rev/validation_metrics.json`
  - mean **bhi=1.23913**, **d_type=0.49527**（n=9000；d_type nonzero 8711）
- 副本：`outputs/validation/validation_metrics_dtype_rev.json` + `cross_dataset_report_dtype_rev.md`

### WebCOOS

- Token OK；策展：`scripts/webcoos/download_curated_video_archive.py`（已改空相机日期窗）
- 补空：`scripts/webcoos/retry_empty_cams.py` → `outputs/webcoos_empty_cams_retry.log`
- 索引重建：`data/webcoos/video_archive_curated/webcoos_video_archive_index.csv`
- **18 files / ~2.74 GB**（5 相机全 ok）：
  - hampton_inn_corolla 3 / 243 MB（2024-01-15）
  - jennette_north 6 / 880 MB
  - jennette_south 3 / 1005 MB
  - **oak_island 3 / 292 MB**（窗 `202411181200–1230`；旧 20240115 当日 0 clips）
  - **hampton_inn_vb 3 / 317 MB**（窗 `202605151200–1230`；inventory 仅自 **2026-02-03**）

### Copernicus Marine

- `copernicusmarine==2.5.2`；凭证 OK
- smoke：`wave_subset_huangcuo_2024w1.nc`（76010 B，01–07）
- 扩窗：`wave_subset_huangcuo_2024w1w2.nc`（124394 B，同 bbox，**01–14**）via `scripts/download/expand_cmems_subset.py`
- 报告：`data/copernicus/cmems_attempt_report.md`

## Core completeness：7/7（100%）

| 数据集 | 约 GB |
|--------|------:|
| RipVIS | 27+（含 sampled_images 解压） |
| VWBT | ~15.6 |
| RipAID | ~12 |
| Bathymetry | 0.25 |
| WebCOOS | 增长中（策展 clips） |
| **合计 data/** | **~55+** |

## 进行中（勿随意杀）

- [x] BHI D_type 9000（`bhi_features_dtype_rev.csv`）
- [x] WebCOOS curated **5/5**（含 oak_island / hampton_inn_vb 补窗）
- [x] CMEMS 扩窗 `2024w1w2`
- [x] ERA5 E/2024-02 落盘（253785 B）
- [ ] ERA5 waiter PID **42280**：E/2024-03 job `1a810631…`（**勿并行 submit**）
- [x] Physics LOCO **survivor surv 7/7**（unsafe；见 integrity）
- [x] Physics LOCO **surv_strat 7/7**（15:13–15:50；分层 cap；见 `physics_loco_surv_strat_summary.md`）

## 仍打开 / 阻塞

- [ ] ERA5 E/2024-03 排队中（job `1a810631…`）；落盘后再顺序下一月/站（一次一个）
- [ ] 未 capped 全折 Physics LOCO（EXITCODE=-1）；mini+surv+surv_strat capped 已完成；勿盲重启 5ep 全折
- [x] 分层 cap 重训 **surv_strat 7/7**（cite excl. tmmc：VO 0.4811 / fu 0.6348）；旧 **surv** raw mean 仍不可引用
- [ ] D_type 9000 vs locked 1.1401：**侧写已完成，不自动替换 locked**
- [ ] GEBCO 门户手动；220 张泡沫验证；China 潮位；XBeach PATH

## 凭证（勿提交）

| 服务 | 状态 |
|------|------|
| WebCOOS | 可用 |
| CDS ERA5 | `~/.cdsapirc`；E/02 已落盘；E/03 job `1a810631…` + waiter 42280 |
| Copernicus | 键在 `.env`；smoke + 2 周扩窗 OK |
| HuggingFace | RipVIS 已落盘 |

## 环境

- 特征/下载：`conda activate vwbt-case` / `D:\miniforge3\envs\vwbt-case\python.exe`
- GPU CRNN：`D:\miniforge3\envs\force-prompting\python.exe`
- Temp：`$env:TEMP=$env:TMP='C:\Users\Administrator\AppData\Local\Temp'`（或项目 `.tmp`）

## 监控命令

```powershell
cd I:\Projects\20260522-Video-dataset-wave-breaking
$env:TEMP=$env:TMP='C:\Users\Administrator\AppData\Local\Temp'
$py='D:\miniforge3\envs\vwbt-case\python.exe'

# BHI final
Get-Content outputs\bhi\bhi_dtype_rev_progress.json
& $py -c "import pandas as pd; df=pd.read_csv('outputs/bhi/bhi_features_dtype_rev.csv'); print(len(df), df[['d_type','bhi']].mean().to_dict())"

# ERA5 waiter (E/2024-03 only; do NOT parallel-submit)
Get-Content outputs\era5_E_2024_03_wait.log -Tail 20
Get-Process -Id 42280 -EA SilentlyContinue
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'wait_cds_job_download' }
Get-ChildItem data\era5
Test-Path data\era5\era5_E_Huangcuo_Xiamen_2024_03.nc

# WebCOOS / CMEMS
Import-Csv data\webcoos\video_archive_curated\webcoos_video_archive_index.csv | ft
Get-ChildItem data\copernicus\*.nc | ft Name,Length
Get-Content data\copernicus\cmems_attempt_report.md

# LOCO survivor (DONE 7/7; do not restart uncapped full LOCO)
Get-Content outputs\innovation\physics_loco_survivor_summary.md
Get-Content outputs\innovation\physics_loco_survivor_incremental.json -TotalCount 40
```
