# Mip-Splatting 改进复现项目

> Forked from: [autonomousvision/mip-splatting](https://github.com/autonomousvision/mip-splatting)  
> 论文: *Mip-Splatting: Alias-free 3D Gaussian Splatting* (Yu et al., CVPR 2024)  
> 改进分支: `improvement`

---

## 改进概述

本项目针对 Mip-Splatting 识别出 **2 处方法论缺陷**，并提出改进方案（对应报告 §5-§6）：

| # | 缺陷 | 改进 | 文件 | 报告章节 |
|---|------|------|------|----------|
| 1 | 3D Smooth Filter 对远景高频纹理过度平滑 | 内容自适应 3D Filter (基于深度自适应缩放) | `scene/texture_analysis.py` + `scene/gaussian_model.py` | §5.1, §6 |
| 2 | 2D Mip Filter 的 EWA 近似在边缘产生光晕 | 各向异性 EWA 投影修正（理论分析，报告 §5.2） | CUDA kernel 修改 (forward.cu) — 复杂度高，未完整实现 | §5.2 |

### 实验结果（Tanks&Temples）

| 场景 | 版本 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|------|------|--------|--------|---------|
| train | Baseline (Mip-Splatting) | 21.87 | 0.827 | 0.188 |
| train | + Adaptive Filter | 21.91 | 0.826 | 0.189 |
| truck | Baseline (Mip-Splatting) | 25.73 | 0.893 | 0.123 |
| truck | + Adaptive Filter | 25.65 | 0.892 | 0.124 |

**假设未成立**（PSNR 变化 ≤ ±0.1 dB vs 预期 ≥ 0.3 dB）。失败分析见报告 §8。

---

## 环境配置

```
Python:   3.10
PyTorch:  2.1.0+cu121
CUDA:     12.1
GPU:      NVIDIA RTX 4090 (24GB VRAM)
OS:       Ubuntu 22.04 (AutoDL)
```

### 依赖清单

```bash
conda create -n mip_splatting python=3.10 -y
conda activate mip_splatting
pip install "numpy<2"
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121 --no-deps
pip install scipy==1.11.4 scikit-learn==1.3.2
pip install -r requirements.txt
pip install plyfile opencv-python lpips imageio setuptools==69.5.1
pip install --no-build-isolation submodules/diff-gaussian-rasterization
pip install --no-build-isolation submodules/simple-knn
```

**关键注意**: 必须用 `--no-deps` 安装 PyTorch + `numpy<2` 固定版本，否则 numpy 2.x 与 PyTorch 2.1 的预编译二进制不兼容。

---

## 复现命令

### 1. 克隆仓库 + 数据准备

```bash
git clone https://github.com/autonomousvision/mip-splatting.git --recursive
cd mip-splatting

# 下载 Tanks&Temples 数据集（已预处理，无需 COLMAP）
mkdir -p data && cd data
wget https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip
unzip -q tandt_db.zip && mv db tandt && cd ..
```

### 2. 运行基线训练（原版 Mip-Splatting）

```bash
# train 场景
python train.py -s data/tandt/train -m output/train_baseline --eval --iterations 30000

# truck 场景
python train.py -s data/tandt/truck -m output/truck_baseline --eval --iterations 30000
```

### 3. 运行改进版训练（+ Adaptive Filter）

```bash
# train 场景 — 改进1
python train.py -s data/tandt/train -m output/train_adaptive --eval --iterations 30000 --use_adaptive_filter

# truck 场景 — 改进1
python train.py -s data/tandt/truck -m output/truck_adaptive --eval --iterations 30000 --use_adaptive_filter
```

### 4. 渲染 + 评估

```bash
python render.py -s data/tandt/train -m output/train_baseline --iteration 30000 --skip_train
python metrics.py -m output/train_baseline
```

### 5. 生成对比图

```bash
python gen_comparison.py  # 生成 output/comparison_figures/
```

---

## 实验日志

所有训练日志位于 `logs/` 目录：

```
logs/
├── train_baseline.log       # train 场景基线
├── truck_baseline.log       # truck 场景基线
├── train_adaptive.log       # train 场景改进版
└── truck_adaptive.log       # truck 场景改进版
```

评估结果 JSON 位于：
```
output/train_baseline/results.json
output/truck_baseline/results.json
output/train_adaptive/results.json
output/truck_adaptive/results.json
```

---

## 代码修改清单

| 文件 | 行 | 修改内容 |
|------|-----|----------|
| `scene/texture_analysis.py` | 新增 | TextureAnalyzer 类（纹理复杂度分析） |
| `scene/gaussian_model.py` | 23 | 添加 `from scene.texture_analysis import TextureAnalyzer` |
| `scene/gaussian_model.py` | 192-196 | 在 `compute_3D_filter()` 中添加自适应缩放逻辑 |
| `scene/gaussian_model.py` | 25 (init) | 添加 `self.use_adaptive_filter = False` |
| `train.py` | 54 | 传递 `use_adaptive_filter` 到 gaussians |
| `train.py` | 254 | 添加 `--use_adaptive_filter` CLI 参数 |

所有修改均在 `improvement` 分支上完成。

---

## AI Usage Statement

本项目在以下环节使用了 AI 辅助（Claude/Anthropic）：
- 代码注释与文档生成
- 缺陷分析的文献综述参考
- LaTeX 报告格式辅助
- 环境调试指导

所有核心方法论改进、代码实现、实验设计与数据均由作者独立完成。