# SurfHazard Video — 岸基视频碎波异质性 (BHI) 与离岸流潜势 (vRCPI) 研究框架

基于 VWBT-9000 数据集，整合 RipVIS、RipAID、WebCOOS 与环境数据，实现 **Breaking Heterogeneity Index (BHI)** 与 **video-based Rip Current Potential Index (vRCPI)** 的完整研究流水线。

## 论文与数据源

| 资源 | 链接 |
|------|------|
| VWBT 论文 | https://doi.org/10.1038/s41597-025-06005-5 |
| VWBT 数据 | https://doi.org/10.6084/m9.figshare.28814993 |
| VWBT 代码 | https://github.com/comyo/Nearshore-Wave-Breaking-Type-Classification |
| RipVIS | HuggingFace `Irikos/RipVIS` |
| RipAID | https://zenodo.org/records/15082427 |
| WebCOOS | https://webcoos.org/docs/doc/access/ |

## 目录结构

```
.
├── accounts/              # 凭证模板（registered_accounts.md 已 gitignore）
├── configs/               # bhi.yaml 等配置
├── data/
│   ├── vwbt/              # VWBT Set_A/B、ERA5、元数据
│   ├── ripvis/            # RipVIS 数据集
│   ├── ripaid/            # RipAID 数据集
│   ├── webcoos/           # WebCOOS 样例视频
│   ├── era5/              # ERA5 再分析
│   ├── tides/             # NOAA 潮位
│   ├── ndbc/              # NDBC 浮标
│   └── bathymetry/        # GEBCO/ETOPO
├── scripts/
│   ├── download/          # 各数据源下载脚本
│   ├── preprocess/        # 帧提取、timex、方差图
│   ├── features/          # BHI、vRCPI、碎波/离岸流分割
│   ├── models/            # CRNN leave-one-site-out
│   ├── simulation/        # XBeach 模板
│   └── analysis/          # 跨数据集验证
├── outputs/bhi/           # bhi_features.csv
├── paper/                 # 论文草稿目录
└── repos/                 # 官方代码克隆
```

## 环境安装

```powershell
cd I:\Projects\20260522-Video-dataset-wave-breaking

# 新建 surfhazard 环境（或复用 vwbt-case）
conda create -n surfhazard python=3.11 -y
conda activate surfhazard
pip install -r requirements-surfhazard.txt

# GPU 版 PyTorch: https://pytorch.org
```

配置中的路径均为相对仓库根目录；脚本用 `scripts/project_paths.py` 解析，不依赖 D: / I: 盘符。

## 流水线命令（按阶段）

### Phase 0 — 结构与环境
```powershell
conda activate surfhazard
pip install -r requirements-surfhazard.txt
```

### Phase 1 — VWBT 下载与元数据
```powershell
# 列出 Figshare 全部文件
python scripts/download/list_figshare_vwbt.py

# 下载全部 Set_B 站点 A–F（体积大，建议后台）
python scripts/download/download_vwbt.py --all-set-b

# 下载 Set_A 样例（优先小站点）
python scripts/download/download_vwbt.py --set-a-sites E F

# 下载 ERA5 CSV
python scripts/download/download_vwbt.py --era5

# 构建主元数据表
python scripts/download/build_vwbt_master_metadata.py
```

### Phase 2–3 — RipVIS / RipAID
```powershell
python scripts/download/download_ripvis.py
python scripts/download/build_ripvis_index.py

python scripts/download/download_ripaid.py          # ~6.4 GB
python scripts/download/build_ripaid_index.py
```

### Phase 4 — WebCOOS
```powershell
# 注册后设置 token
$env:WEBCOOS_API_TOKEN = "your_token"
python scripts/download/download_webcoos.py
```

### Phase 5 — 环境数据
```powershell
python scripts/download/download_noaa_tides.py
python scripts/download/download_ndbc.py
python scripts/download/download_era5.py              # 需 ~/.cdsapirc
python scripts/download/download_bathymetry.py --method etopo1
```

### Phase 6–7 — BHI / vRCPI（关键路径）
```powershell
python scripts/features/compute_bhi.py
# 输出: outputs/bhi/bhi_features.csv
```

### Phase 8 — XBeach 仿真模板
```powershell
python scripts/simulation/setup_xbeach.py --clone
```

### Phase 9 — 模型与验证
```powershell
python scripts/models/train_crnn_losoo.py --epochs 5
python scripts/analysis/cross_dataset_validation.py
```

## BHI 公式

```
BHI = CV_y(P̄_b) + λ₁·G_gap + λ₂·O_offshore + λ₃·D_type
```

| 分量 | 含义 |
|------|------|
| CV_y(P̄_b) | 跨岸碎波概率剖面变异系数 |
| G_gap | 沿岸碎波带间隙比例 |
| O_offshore | 离岸 vs 近岸碎波对比 |
| D_type | 碎波类型多样性（熵） |

权重见 `configs/bhi.yaml`。

## 凭证配置

见 `accounts/credentials.template.md`。需用户自行注册：
- WebCOOS（邮箱验证）
- CDS/ERA5（邮箱验证）
- Copernicus Marine（可选）
- HuggingFace（公开数据集可不填 token）

## 已有资产

- 站点 E Set_B 694 clips（`data/processed/WB_Set_B_jpg/`）
- 官方 CRNN 代码（`repos/Nearshore-Wave-Breaking-Type-Classification/`）
- conda 环境 `vwbt-case` 可复用

## 引用

VWBT: Yin Hang et al., Scientific Data (2025), DOI 10.1038/s41597-025-06005-5
