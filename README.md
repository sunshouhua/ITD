# ITD: 图像篡改检测（Image Tampering Detection）

> 基于多模态大语言模型（MLLM）的**可解释、可扩展图像篡改检测**框架。

ITD 将 X2-DFD 框架从 deepfake 检测迁移到通用图像篡改检测场景（复制移动、拼接、修复、润饰）。模型不仅输出二分类结果（`authentic` / `tampered`），还会生成一段简洁、可读的文本解释。

> **已预置内容**：本仓库已包含 `weights/base/llava-v1.5-7b` 与 `weights/base/clip-vit-large-patch14-336` 基座模型权重。上传到服务器后，只要这些目录不为空，就无需再联网下载模型。若缺失，可使用 `bash download_weights.sh` 作为后备方案。

---

## 主要特点

- **可解释**：基于图像篡改的视觉线索生成自然语言解释。
- **可扩展**：支持即插即用外部专家检测器，包括 Noise（噪声/源不一致）、JPEG（JPEG 压缩伪影）和 Edge/Boundary（边界不连续），均输出 LLaVA 难以直接感知的低层互补线索。


- **无需 OpenAI API**：所有提示和解释均通过规则模板生成。
- **完整的训练与测试流程**：构建数据集、使用 LoRA 微调 LLaVA-1.5-7B，并在测试集上评估。
- **适配国内网络**：`install.sh` 自动配置清华镜像、`hf-mirror.com` 等国内源，无需访问境外网络。

---

## 项目结构

```
ITD/
├── config/
│   ├── train_config.yaml          # 训练配置
│   └── infer_config.yaml          # 推理/测试配置
├── datasets/
│   ├── prompts/
│   │   └── tampering_prompts.json # 基于规则的 SFS 提示
│   └── raw/                       # CASIA v2 数据 JSON（由 scripts/prepare_casia.py 生成）
├── deps/                          # 国内网络下预置的 LLaVA 源码（可选）
├── docs/
│   ├── DEPLOYMENT.md              # 服务器部署与训练操作手册
│   └── FRAMEWORK_MAPPING.md       # X2-DFD 到 ITD 的框架映射说明
├── eval/
│   ├── configs/infer_config.yaml  # 推理配置（eval runner 使用）
│   ├── infer/runner.py            # 批量推理脚本
│   └── tools/evaluate_results.py  # 计算 AUC/Accuracy/EER/AP
├── src/
│   ├── noise_expert/detector.py   # Noise 噪声/源不一致专家（Bayar CNN）
│   ├── jpeg_expert/detector.py    # JPEG 压缩伪影专家（DCT CNN）
│   └── edge_boundary/detector.py  # Edge/Boundary 边界不连续专家

├── train/

│   ├── configs/                   # 预留未来配置变体
│   ├── scripts/                   # 预留工具脚本
│   ├── tools/build_dataset.py     # SFS + WFS 数据集构造
│   ├── pipeline.py                # 端到端训练流水线
│   └── model_train.py             # LLaVA LoRA 训练封装
├── utils/
│   ├── paths.py                   # 统一路径管理
│   ├── annotation_utils.py        # 提示/回复构建工具
│   ├── model_scoring.py           # 专家检测器注册与聚合
│   ├── lora_inference.py          # LLaVA 推理封装
│   └── evaluation.py              # 检测与解释指标
├── scripts/
│   ├── prepare_casia.py           # 准备 CASIA v2 JSON
│   └── test_sfd.py                # 快速检测专家可用性
├── weights/
│   ├── base/                      # LLaVA + CLIP 权重
│   ├── checkpoints/               # 保存的 LoRA 适配器
│   └── hf_cache/                  # Hugging Face 缓存
├── demo.py                        # 单图演示
├── train.sh                       # 训练入口脚本
├── test.sh                        # 测试/评估入口脚本
├── install.sh                     # 安装依赖（国内网络版）
├── download_weights.sh            # 下载 LLaVA + CLIP 权重（国内镜像版，权重已预置时可跳过）
└── requirements.txt               # Python 依赖
```

---

## 快速开始（服务器环境）

> 假设服务器路径：
> - 项目代码：`/data/sdb/ssh/code/ITD`
> - CASIA v2 数据集：`/data/sdb/ssh/datasets/CASIAv2`（包含 `Au/` 和 `Tp/`）
> - 服务器仅可访问国内网络

### 1. 上传项目并进入目录

```bash
cd /data/sdb/ssh/code/ITD
chmod +x install.sh train.sh test.sh
# download_weights.sh 仅在 weights/base/ 为空时才需要执行；本仓库已预置权重时可跳过。
```

### 2. 安装依赖

```bash
bash install.sh
```

`install.sh` 会自动完成：
- 配置 pip / conda 使用清华镜像
- 设置 HuggingFace 使用 `hf-mirror.com`
- 安装 CUDA 12.4 版 PyTorch
- 安装 `requirements.txt` 中的依赖
- 安装 LLaVA（优先 pip，失败后尝试本地 `deps/llava`，再失败则提示手动上传）
- 安装 DeepSpeed

> **提示**：由于本仓库已预置 `weights/base/` 下的基座模型权重，`install.sh` 完成后可直接运行 `python scripts/verify_setup.py` 验证；只有当权重缺失时才需要 `bash download_weights.sh`。

> **注意**：如果 pip 无法安装 LLaVA，请先将 LLaVA 源码上传到 `/data/sdb/ssh/code/ITD/deps/llava`，再运行 `bash install.sh`。可从 Gitee 镜像下载：
> ```bash
> git clone https://gitee.com/mirrors/LLaVA.git deps/llava
> ```

### 3. 检查基座模型权重

本仓库已将基座模型权重预置在以下目录：

- `weights/base/llava-v1.5-7b`
- `weights/base/clip-vit-large-patch14-336`

上传到服务器后，先验证权重是否完整：

```bash
python scripts/verify_setup.py
```

如果 `weights/base/` 目录为空或验证失败，再执行下载脚本：

```bash
bash download_weights.sh
```

> `download_weights.sh` 默认使用国内镜像 `hf-mirror.com`，支持断点续传。下载完成后请再次运行 `python scripts/verify_setup.py` 确认完整。


### 4. 准备 CASIA v2 数据集索引

CASIA v2 图像已提前上传到服务器指定目录（如 `/data/sdb/ssh/datasets/CASIAv2`），`prepare_casia.py` 只是扫描该目录并生成 JSON 索引，**不会下载任何内容**。

```bash
python scripts/prepare_casia.py \
    --root /data/sdb/ssh/datasets/CASIAv2 \
    --output datasets/raw
```

将生成 `datasets/raw/Au.json` 和 `datasets/raw/Tp.json`。

> 如果服务器上的实际路径不同，请将 `--root` 替换为实际路径。`scripts/prepare_casia.py` 的默认 `--root` 就是 `/data/sdb/ssh/datasets/CASIAv2`。

### 5. 训练专家检测器

三个专家（Noise、JPEG、Edge/Boundary）使用轻量 CNN，直接在 CASIA v2 上训练，不需要下载外部预训练权重。运行：

```bash
python scripts/train_experts.py --experts noise jpeg edge
```

训练完成后权重保存到：

```text
weights/experts/
├── noise.pth
├── jpeg.pth
└── edge_boundary.pth
```

验证：

```bash
python scripts/verify_setup.py
```


### 6. 训练

```bash
./train.sh --run-train
```



该命令将：
1. 构建包含外部专家分数的可解释 VQA 训练数据集。
2. 启动 LLaVA LoRA 微调。
3. 将 LoRA 适配器保存到 `logs/ckpt/itd-lora`。


### 7. 测试

```bash
./test.sh --model-path logs/ckpt/itd-lora
```



该命令将：
1. 在 `config/infer_config.yaml` 中配置的测试集上运行推理。
2. 输出并打印 AUC、Accuracy、EER 和 AP。

### 8. 单图演示

```bash
python demo.py \
    --image /data/sdb/ssh/datasets/CASIAv2/Tp/Tp_D_CNN_M_B_nat0006_nat0006_1068.jpg \
    --model-base weights/base/llava-v1.5-7b \
    --adapter-path logs/ckpt/itd-lora
```

---

## 外部专家检测器

ITD 不再使用简单的启发式 SFD，而是接入三个与 LLaVA 互补的轻量可训练专家检测器。每个专家输出图像级篡改概率 `P(tampered)`，取值范围为 `[0, 1]`。

| 专家 | 检测线索 | 实现 | 权重位置 |
|---|---|---|---|
| Noise | 噪声 / 源不一致 | Bayar 约束 CNN (`src/noise_expert`) | `weights/experts/noise.pth` |
| JPEG | JPEG 压缩 / DCT 伪影 / 重压缩 | DCT 域 CNN (`src/jpeg_expert`) | `weights/experts/jpeg.pth` |
| Edge/Boundary | 边界 / 拼接边缘不连续 | ResNet18 分割网络 (`src/edge_boundary`) | `weights/experts/edge_boundary.pth` |

> 三个专家均为轻量 CNN，占用显存很小，可在训练前一次性计算并缓存。它们**不需要下载外部预训练权重**，直接在 CASIA v2 上训练即可。

### 训练专家

```bash
python scripts/train_experts.py --experts noise jpeg edge
```

默认参数：
- 训练 20 个 epoch
- 输入尺寸 256×256
- batch size 16
- 学习率 1e-3
- 权重保存到 `weights/experts/`

训练完成后会自动生成：

```text
weights/experts/
├── noise.pth
├── jpeg.pth
└── edge_boundary.pth
```

### 验证专家权重

```bash
python scripts/verify_setup.py
```

### 快速测试专家

```bash
python scripts/test_sfd.py --image /data/sdb/ssh/datasets/CASIAv2/Tp/Tp_D_CNN_M_B_nat0006_nat0006_1068.jpg
```



---

## 训练流程说明

训练流程与 X2-DFD 框架保持一致：

1. **MFA**：使用预定义的图像篡改相关问题（无需 API Key）。
2. **SFS**：选择强特征并生成基于规则的自然语言解释。
3. **WFS**：计算外部专家分数，并以辅助说明的形式注入训练提示。
4. **微调**：使用 LoRA 微调 LLaVA-1.5-7B（rank=16，alpha=32，默认 3 个 epoch）。

可以在训练时禁用专家分数：

```bash
./train.sh --run-train --no-scores
```

---

## 推理说明

推理阶段，runner 会执行以下步骤：
1. 为每张测试图像计算专家分数。
2. 构造如下形式的提示：
   ```
   <image>
   Is this image authentic or tampered? And by observation of Edge expert, the Edge score is 0.812.
   And by observation of Noise expert, the Noise score is 0.653. ...
   ```
3. 调用微调后的 LLaVA 模型生成判决结果与解释。
4. 从生成文本中提取 `authentic_score` 和 `tampered_score`。

---

## 评估指标

检测指标（由 `tampered_score` 计算）：
- **AUC**（ROC 曲线下面积）
- **Accuracy**（阈值 0.5 下的准确率）
- **EER**（等错误率）
- **AP**（平均精度）

可选解释指标（如果提供人工标注参考）：
- BLEU、ROUGE-L、METEOR

---

## 自定义扩展

### 添加新的专家检测器

1. 在 `src/<your_detector>/detector.py` 中实现检测器，暴露接口：
   ```python
   class YourDetector:
       def infer(self, image_paths: List[str]) -> Dict[str, Dict[str, float]]:
           ...
   ```
2. 在 `utils/model_scoring.py` 中注册 provider：
   ```python
   class YourProvider(ScoreProvider):
       ...
   _REGISTRY['your_detector'] = lambda **kw: YourProvider(...)
   ```
3. 在 `config/train_config.yaml` 和 `config/infer_config.yaml` 的 `weak_supplies` 中加入该检测器。

### 使用其他数据集

1. 将数据整理为两个目录：`authentic/` 和 `tampered/`。
2. 参考 `scripts/prepare_casia.py` 生成类似结构的 JSON：
   ```json
   {
     "Description": "/data/sdb/ssh/datasets/CASIAv2",
     "images": [
       {"image_path": "Au/1.jpg"},
       {"image_path": "Tp/2.jpg"}
     ]
   }
   ```
3. 更新 `config/train_config.yaml` 中的 `annotations.real_files` 和 `annotations.fake_files`。

---

## 注意事项

- 本项目有意不基于现有 `XITD` 目录，是全新的独立实现。
- 代码设计为在 Linux 服务器、CUDA 12.x 及 NVIDIA GPU（如 RTX 4090 / A100）上运行。
- 服务器仅访问国内网络时，请确保 `install.sh` 和 `download_weights.sh` 已正确配置清华镜像与 `hf-mirror.com`。
- 详细的服务器部署步骤请参考 `docs/DEPLOYMENT.md`。
- X2-DFD 理论与 ITD 实现的对应关系请参考 `docs/FRAMEWORK_MAPPING.md`。

---

## 引用

如果你在研究中使用了本项目，请引用原始 X2-DFD 论文：

```bibtex
@article{chen2024x2,
  title={X2-DFD: A framework for explainable and extendable deepfake detection},
  author={Chen, Yize and Yan, Zhiyuan and Cheng, Guangliang and Zhao, Kangran and Lyu, Siwei and Wu, Baoyuan},
  journal={arXiv preprint arXiv:2410.06126},
  year={2024}
}
```
