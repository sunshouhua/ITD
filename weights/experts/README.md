# 专家权重目录

ITD 使用三个轻量可训练专家。本目录中的权重由 `scripts/train_experts.py` 在 CASIA v2（或类似数据集）上训练得到，无需任何外部预训练 checkpoint。

```text
weights/experts/
├── noise.pth
├── jpeg.pth
└── edge_boundary.pth
```

## 噪声专家（`noise.pth`）

**实现**：`src/noise_expert/detector.py`（`BayarNoiseNet`）

**作用**：使用 Bayar 约束卷积层抑制图像内容、突出噪声 / 源不一致痕迹。来自不同来源的篡改区域通常表现出不一致的噪声模式。

**获取方式**：在 CASIA v2 上训练：

```bash
python scripts/train_experts.py --experts noise
```

**期望的 checkpoint 格式**：`BayarNoiseNet` 的 state dict。

## JPEG 专家（`jpeg.pth`）

**实现**：`src/jpeg_expert/detector.py`（`DCTArtifactNet`）

**作用**：基于 8×8 DCT 系数检测 JPEG 压缩伪影、双重压缩以及拼接/重新保存留下的 DCT 域不一致性。

**获取方式**：在 CASIA v2 上训练：

```bash
python scripts/train_experts.py --experts jpeg
```

**期望的 checkpoint 格式**：`DCTArtifactNet` 的 state dict。

## 边界专家（`edge_boundary.pth`）

**实现**：`src/edge_boundary/detector.py`（`EdgeBoundaryNet`）

**作用**：检测视觉上细微但统计上异常的边界不连续和拼接边缘。

**获取方式**：在 CASIA v2 上训练：

```bash
python scripts/train_experts.py --experts edge
```

训练脚本会优先使用 CASIA v2 的真实掩码（`Gt/` 目录）；如果没有则回退到高频残差弱监督掩码。

**期望的 checkpoint 格式**：`EdgeBoundaryNet` 的 state dict。

## 同时训练三个专家

```bash
python scripts/train_experts.py \
    --root /data/sdb/ssh/datasets/CASIAv2 \
    --au datasets/raw/Au.json \
    --tp datasets/raw/Tp.json \
    --experts noise jpeg edge \
    --epochs 20 \
    --batch-size 16
```

## 验证

训练完成后运行：

```bash
python scripts/verify_setup.py
```

测试单张图片：

```bash
python scripts/test_sfd.py --image /path/to/image.jpg
```

测试整个目录：

```bash
python scripts/test_sfd.py --dir /path/to/images --output logs/expert_scores.json
```

## 为什么不需要外部权重？

原版 Noiseprint（TensorFlow 1.x）和 CAT-Net（PyTorch 1.1 / CUDA 10.0）难以集成到现代 LLaVA/PyTorch 2.x 环境中。当前基于 Bayar/DCT 的专家是完全自包含的现代 PyTorch 实现，可直接在目标数据集上训练，从而避免框架/版本冲突和权重缺失问题。
