# VWBT-9000 资源索引（案例用）

## 论文

- DOI: https://doi.org/10.1038/s41597-025-06005-5
- 标题: *A Video Dataset for Nearshore Wave Breaking Type Classification*
- 期刊: Scientific Data (2025)

## Figshare 数据集

- 合集 DOI: https://doi.org/10.6084/m9.figshare.28814993
- 页面: https://figshare.com/articles/dataset/VWBT_9000/28814993

### 子集说明

| 子集 | 内容 | 用途 |
|------|------|------|
| Set_A | ~9000 段 30s MP4 | 原始视频、再处理 |
| Set_B | 540000 张 224×224 JPG（每 clip 60 帧） | 直接训练 CRNN |
| Set_A_by_site / Set_B_by_site | 按站点 A–F 分组 ZIP | 按需下载 |
| ERA5_offshore_wave_wind_by_clip.csv | 离岸波浪/风场 | 多模态/环境分析 |

本案例已下载：`Set_B_by_site_E.zip`（约 217 MB）+ `ERA5_offshore_wave_wind_by_clip.csv`。

其余站点 ZIP 需在 Figshare 页面手动选择下载（总体积很大，无官方预训练权重）。

## 代码仓库

- https://github.com/comyo/Nearshore-Wave-Breaking-Type-Classification
  - `data_processing.ipynb` — 视频切分、ROI、抽帧
  - `main_crnn.ipynb` — ResNet18 + LSTM CRNN，5-fold 训练

## 本仓库扩展脚本

见 `scripts/` 与根目录 `README.md`。
