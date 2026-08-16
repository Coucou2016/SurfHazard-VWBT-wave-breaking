# VWBT-9000 近岸碎波类型分类 — 案例复现

本仓库为论文 **「A Video Dataset for Nearshore Wave Breaking Type Classification」**（Scientific Data, 2025）的本地可运行案例，包含数据子集、官方代码克隆、环境配置与 CRNN 演示训练/可视化。

## 论文与数据链接

| 资源 | 链接 |
|------|------|
| 论文 (Nature Scientific Data) | https://doi.org/10.1038/s41597-025-06005-5 |
| PMC 全文 | https://pmc.ncbi.nlm.nih.gov/articles/PMC12575733/ |
| 数据集 Figshare | https://doi.org/10.6084/m9.figshare.28814993 |
| Figshare 页面 | https://figshare.com/articles/dataset/VWBT_9000/28814993 |
| 官方代码 GitHub | https://github.com/comyo/Nearshore-Wave-Breaking-Type-Classification |

### 数据集结构（Figshare `VWBT_9000`）

- **Set_A**：约 9000 段 30 s MP4，命名 `{BreakingType}-{Index}-{CameraID}-{Timestamp}.mp4`
- **Set_B**：由 Set_A 以 2 Hz 抽帧得到的 224×224 JPG，每段 60 帧，文件夹名与 Set_A 对应
- **碎波类型**：Spilling（崩破波）、Plunging（卷破波）、Surging（激破波）

Figshare 上按站点/相机分多个大 ZIP（单包可达数十 GB）。完整 9000 段需浏览器或 `wget`/`curl` 分批下载；本案例已包含 **站点 E（黄厝等）Set_B 子集**（约 694 个 clip 文件夹）。

## 本仓库目录

```
.
├── config.yaml              # 路径与训练超参
├── requirements.txt
├── run_case_study.ps1       # 一键演示
├── repos/
│   └── Nearshore-Wave-Breaking-Type-Classification/   # 官方 notebook
├── data/
│   ├── raw/                 # 原始 zip（如 Set_B_by_site_E.zip）
│   ├── extracted/           # 解压后的嵌套目录
│   └── processed/WB_Set_B_jpg/  # 扁平化后供 CRNN 使用
├── scripts/
│   ├── prepare_set_b_flat.py
│   ├── inspect_dataset.py
│   ├── crnn_model.py
│   └── train_crnn_demo.py
└── outputs/
    ├── inspect/             # 样本拼图与统计
    └── crnn_demo/           # 演示训练权重与 metrics.json
```

## 环境要求

- Windows 10/11
- Python 3.11（推荐 conda 环境 `vwbt-case`）
- 可选：NVIDIA GPU + CUDA（本机检测到 RTX 4090 时将自动使用 CUDA）

### 安装步骤

```powershell
cd I:\Projects\20260522-Video-dataset-wave-breaking

conda create -n vwbt-case -y python=3.11 pip
conda activate vwbt-case
pip install -r requirements.txt

# 若需 GPU 版 PyTorch，可参考 https://pytorch.org 安装对应 cu121/cu124 wheel
```

## 运行案例

### 方式一：一键脚本

```powershell
.\run_case_study.ps1
```

### 方式二：分步执行

```powershell
conda activate vwbt-case
cd I:\Projects\20260522-Video-dataset-wave-breaking

# 1) 将嵌套 Set_B 目录扁平化为官方 notebook 期望的 WB_Set_B_jpg 布局
python scripts/prepare_set_b_flat.py

# 2) 统计与样本可视化
python scripts/inspect_dataset.py

# 3) 小规模 CRNN 演示训练（默认 120 clips、2 epoch）
python scripts/train_crnn_demo.py
```

### 官方 notebook（完整流程参考）

在 `repos/Nearshore-Wave-Breaking-Type-Classification/` 中：

- `data_processing.ipynb`：原始视频切分、ROI、抽帧
- `main_crnn.ipynb`：5 折交叉验证 CRNN 训练（需完整 `WB_Set B_jpg` 目录）

将 `data_path` 指向本仓库的 `data/processed/WB_Set_B_jpg` 即可对接。

## 手动下载说明

若需更多站点或 Set_A 视频：

1. 打开 https://figshare.com/articles/dataset/VWBT_9000/28814993
2. 选择对应 `Set_B_by_site_*.zip` 或 `Set_A_*.zip` 下载
3. 解压到 `data/extracted/` 下，重新运行 `prepare_set_b_flat.py`

Figshare 一般无需登录；大文件建议使用下载管理器或命令行续传。

## 作者与引用

论文作者：Yin Hang（第一作者）、Cai Feng、Chen Xi 等。引用请使用论文 DOI：`10.1038/s41597-025-06005-5`。

## 限制说明

- 演示训练仅使用本地子集与 2 个 epoch，**不能**复现论文全文指标
- 官方仓库未提供预训练权重，需自行训练或从作者处获取
- ResNet18 骨干在 demo 中冻结（与 notebook 一致），仅训练 FC + LSTM 部分
- 完整 5-fold、50 epoch 训练耗时与显存需求较高
