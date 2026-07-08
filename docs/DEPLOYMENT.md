ITD 服务器部署与训练操作手册（国内网络版）

> 适配 Linux 服务器、NVIDIA GPU（目标：RTX 4090）、CUDA 12.4，且服务器只能访问国内网络。

---

## 1. 服务器环境要求

| 项目 | 要求 |
|---|---|
| 操作系统 | Linux（推荐 Ubuntu 20.04/22.04） |
| GPU | NVIDIA GPU，显存 >= 16 GB（RTX 4090 24 GB 足够） |
| CUDA | 12.x |
| Python | 3.10（推荐） |
| Conda（可选） | Miniconda 或 Anaconda |
| 磁盘 | 至少 50 GB 空闲空间，用于模型和数据集 |
| 网络 | 仅国内网络（中国大陆），无需访问境外网络 |

---

## 2. 项目上传

假设项目已打包为 `ITD.tar.gz` 并上传到服务器。

> **注意**：`.gitignore` 默认忽略 `weights/base/*`、`weights/checkpoints/*`、`datasets/raw/*` 等大型文件。通过 `tar` / `rsync` / `scp` 上传时，请确认这些目录确实包含在压缩包/同步列表中，否则服务器上会缺失模型权重或数据集索引。

```bash
# 在服务器上执行
cd /data/sdb/ssh/code
tar -xzvf ITD.tar.gz
cd ITD
```

给脚本添加执行权限：

```bash
chmod +x install.sh train.sh test.sh
# download_weights.sh 仅在 weights/base/ 为空时需要；本仓库已预置权重时可跳过。
```

---

## 2.5 准备 LLaVA 源码（仅国内网络环境）

> **重要**：本节仅在服务器无法直接通过 pip 安装 `llava` 包时才需要。`install.sh` 会优先尝试 pip 镜像安装；失败后才会回退到本地 `deps/llava` 目录。

如需从源码安装 LLaVA，请先在可访问 GitHub 的机器上准备源码并上传到服务器：

```bash
# 在可访问 GitHub 的机器上执行
git clone https://github.com/haotian-liu/LLaVA.git
tar -czvf LLaVA.tar.gz LLaVA/

# 上传到服务器并解压
scp LLaVA.tar.gz user@server:/data/sdb/ssh/code/ITD/deps/
ssh user@server "cd /data/sdb/ssh/code/ITD/deps && tar -xzvf LLaVA.tar.gz && mv LLaVA llava"
```

完成后，在服务器上运行 `bash install.sh`，脚本会自动从 `deps/llava` 安装 LLaVA。

> **注意**：原版 LLaVA 仓库**没有** `v1.5` 分支或标签。`v1.5` 指的是 HuggingFace 上的模型版本（`liuhaotian/llava-v1.5-7b`）。训练时请使用 LLaVA 代码仓库的 `main` 分支。

---

## 3. Conda 环境搭建（推荐）

```bash
conda create -n itd python=3.10 -y
conda activate itd
```

如需使用虚拟环境：

```bash
python3.10 -m venv venv
source venv/bin/activate
```

---

## 4. 安装依赖

```bash
bash install.sh
```

该脚本会安装 PyTorch、transformers、LLaVA 等依赖。

> **注意**：`install.sh` 针对国内网络设计，默认使用清华 PyPI 镜像和 HuggingFace 镜像 `hf-mirror.com`，无需访问境外网络。
>
> 本仓库已预置 `weights/base/` 下的基座模型权重，因此安装完成后请先运行 `python scripts/verify_setup.py` 验证；只有当权重缺失时才需要 `bash download_weights.sh`。
>
> 如需从源码安装 LLaVA，请先在运行 `install.sh` 前将 LLaVA 源码放到 `deps/llava` 目录。LLaVA 仓库没有 `v1.5` 分支/标签，训练请使用 `main` 分支。

### 可选：Flash Attention 2（推荐，加速训练）

如需在 Ampere/Ada 架构 GPU（RTX 4090 / A100）上加速训练：

```bash
pip install ninja
pip install flash-attn --no-build-isolation
```

如果安装失败，代码会自动回退到标准 attention。

---

## 5. 检查基础模型权重

本仓库已将 `llava-v1.5-7b` 与 `clip-vit-large-patch14-336` 预置在 `weights/base/` 目录下。上传到服务器后，直接验证即可：

```bash
python scripts/verify_setup.py
```

验证通过后即可进入后续步骤，无需联网下载。

### 方案 A：自动下载（仅当权重缺失时使用）

如果 `weights/base/` 为空或验证失败，再运行下载脚本：

```bash
bash download_weights.sh
```

该脚本会将 `llava-v1.5-7b` 和 `clip-vit-large-patch14-336` 下载到 `weights/base/`。

> **注意**：`download_weights.sh` 默认使用 HuggingFace 国内镜像 `hf-mirror.com`，无需访问境外网络。下载完成后请再次运行 `python scripts/verify_setup.py` 确认完整。

### 方案 B：手动从 HuggingFace 镜像下载

如果自动脚本失败，可手动从镜像下载模型文件并放入 `weights/base/`。

1. 在浏览器中打开：
   - `https://hf-mirror.com/liuhaotian/llava-v1.5-7b`
   - `https://hf-mirror.com/openai/clip-vit-large-patch14-336`
2. 下载每个页面列出的所有文件（包括 `config.json`、`pytorch_model.bin` / `model.safetensors`、tokenizer 文件等）。
3. 放入以下目录：
   - `weights/base/llava-v1.5-7b/`
   - `weights/base/clip-vit-large-patch14-336/`
4. 确认目录非空，且至少包含 `config.json` 和一个权重文件（`pytorch_model.bin*` 或 `model.safetensors*`）：

```bash
python scripts/verify_setup.py
```

或者通过命令行下载（如果支持 `HF_ENDPOINT`）：

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/data/sdb/ssh/code/ITD/weights/hf_cache
python - <<PY
from huggingface_hub import snapshot_download
snapshot_download(repo_id="liuhaotian/llava-v1.5-7b", local_dir="weights/base/llava-v1.5-7b")
snapshot_download(repo_id="openai/clip-vit-large-patch14-336", local_dir="weights/base/clip-vit-large-patch14-336")
PY
```

> **注意**：`weights/hf_cache` 目录也会自动创建。可通过 `HF_HOME` 环境变量控制缓存位置。如果模型文件没有正确放置，训练时会报 "missing file" 或 "no file named" 错误。

> **上传提醒**：`.gitignore` 默认忽略 `weights/base/*` 等大型文件。通过 tar/rsync 等方式上传服务器时，请确保 `weights/base/` 目录确实被打包进去，否则服务器上权重会为空。

### 5.5 训练专家检测器

ITD 使用三个轻量可训练专家，为 LLaVA 提供互补的低层线索。与原版 Noiseprint（TensorFlow 1.x）和 CAT-Net（PyTorch 1.1 / CUDA 10.0）不同，这些专家均使用现代 PyTorch 实现，并直接在 CASIA v2 上训练，**无需下载外部预训练权重**。

| 专家 | 检测线索 | 实现 | 输出权重 |
|---|---|---|---|
| **Noise** | 噪声 / 源不一致 | Bayar 约束 CNN（`src/noise_expert`） | `weights/experts/noise.pth` |
| **JPEG** | JPEG 压缩 / DCT 伪影 | DCT 域 CNN（`src/jpeg_expert`） | `weights/experts/jpeg.pth` |
| **Edge/Boundary** | 边界不连续 | ResNet18 分割网络（`src/edge_boundary`） | `weights/experts/edge_boundary.pth` |

同时训练三个专家：

```bash
python scripts/train_experts.py \
    --root /data/sdb/ssh/datasets/CASIAv2 \
    --au datasets/raw/Au.json \
    --tp datasets/raw/Tp.json \
    --experts noise jpeg edge \
    --epochs 20 \
    --batch-size 16 \
    --output-dir weights/experts
```

训练完成后应生成：

```text
weights/experts/
├── noise.pth
├── jpeg.pth
└── edge_boundary.pth
```

与基础模型一起验证：

```bash
python scripts/verify_setup.py
```

> **注意**：边界专家会优先使用 CASIA v2 的真实掩码（`Gt/` 目录）；如果没有则回退到高频残差弱监督掩码。为获得最佳效果，请确保 `Gt/` 文件夹与 `Au/`、`Tp/` 位于同一级目录。

---

## 6. 准备 CASIA v2 数据集索引

CASIA v2 图像已提前上传到服务器指定目录。假设位于 `/data/sdb/ssh/datasets/CASIAv2`，目录结构如下：

```text
/data/sdb/ssh/datasets/CASIAv2/
├── Au/
│   ├── Au_1.jpg
│   ├── Au_2.jpg
│   └── ...
└── Tp/
    ├── Tp_1.jpg
    ├── Tp_2.jpg
    └── ...
```

运行以下命令生成 JSON 索引（**不会下载任何内容**）：

```bash
python scripts/prepare_casia.py --root /data/sdb/ssh/datasets/CASIAv2 --output datasets/raw
```

输出：

```text
datasets/raw/Au.json
datasets/raw/Tp.json
```

如果数据集目录名不同，可修改 `scripts/prepare_casia.py` 或手动创建 JSON。

> `scripts/prepare_casia.py` 的默认 `--root` 就是 `/data/sdb/ssh/datasets/CASIAv2`，如果数据集正好放在该路径，直接运行 `python scripts/prepare_casia.py` 即可。

---

## 7. 验证专家检测器（可用性检查）

在完整训练前，快速验证三个专家是否能加载并输出分数：

```bash
python scripts/test_sfd.py \
    --dir /data/sdb/ssh/datasets/CASIAv2/Tp \
    --output logs/expert_test_tp.json

python scripts/test_sfd.py \
    --dir /data/sdb/ssh/datasets/CASIAv2/Au \
    --output logs/expert_test_au.json
```

检查分数是否在 `[0, 1]` 范围内，且篡改图像分数普遍高于真实图像。如果某个专家权重缺失，脚本会报错并提示期望路径。

---

## 8. 训练

### 完整训练流程

```bash
./train.sh --run-train
```

该命令将：
1. 构建包含专家分数的可解释 VQA 训练数据集（`logs/datasets/train_merged.json`）。
2. 通过 DeepSpeed 启动 LLaVA LoRA 微调。
3. 将 LoRA 适配器保存到 `logs/ckpt/itd-lora`。

### 自定义训练选项

```bash
# 多 GPU 训练（如果可用）
./train.sh --run-train --gpus 0,1

# 不使用专家分数训练
./train.sh --run-train --no-scores

# 跳过数据集构建（使用已有的标注）
./train.sh --run-train --skip-build --train-json logs/datasets/train_merged.json

# 自定义输出目录
./train.sh --run-train --output-dir logs/ckpt/itd-lora-v2
```

### 训练超参数

编辑 `config/train_config.yaml`：

```yaml
training:
  num_train_epochs: 3
  per_device_train_batch_size: 2
  learning_rate: 2e-4
  lora_r: 16
  lora_alpha: 32
  mm_projector_lr: 2e-5
  bf16: true
```

对于 RTX 4090（24 GB 显存），默认设置可以舒适运行。如使用多 GPU，可适当增大 batch size。

### 监控训练

训练日志会输出到 stdout。如需使用 TensorBoard/WandB，可在配置中设置 `report_to: tensorboard`，然后运行：

```bash
tensorboard --logdir logs/ckpt/itd-lora
```

---

## 9. 测试与评估

### 在测试集上运行推理

```bash
./test.sh --model-path logs/ckpt/itd-lora
```

该命令会在 `config/infer_config.yaml` 中配置的数据集上运行推理并计算指标。

### 在指定数据集上测试

```bash
python -m eval.infer.runner \
    --config config/infer_config.yaml \
    --model-path logs/ckpt/itd-lora \
    --inputs /path/to/test_authentic.json /path/to/test_tampered.json \
    --output-dir logs/eval/custom_results
```

### 评估已有结果

```bash
python -m eval.tools.evaluate_results logs/eval/results/*.json --output logs/eval/results/metrics.json
```

### 期望的指标格式

```json
{
  "Au": {
    "AUC": 0.92,
    "Accuracy": 0.88,
    "EER": 0.13,
    "AP": 0.91
  },
  "Tp": {
    "AUC": 0.95,
    "Accuracy": 0.90,
    "EER": 0.10,
    "AP": 0.94
  }
}
```

> **注意**：以上为示意值，实际性能取决于数据集质量和训练时长。

---

## 10. 单图演示

```bash
python demo.py \
    --image /data/sdb/ssh/datasets/CASIAv2/Tp/Tp_1.jpg \
    --model-base weights/base/llava-v1.5-7b \
    --adapter-path logs/ckpt/itd-lora
```

期望输出示例：

```text
=== ITD Detection Result ===
Image: /data/datasets/CASIA2/Tp/Tp_1.jpg
Answer: This image is tampered. This image shows obvious edge discontinuities ...
Authentic Score: 0.12
Tampered Score: 0.88
============================
```

---

## 11. 常见问题与修复

### 问题：`CUDA out of memory`

**修复**：减小 batch size 或在 `config/train_config.yaml` 中开启梯度检查点：

```yaml
training:
  per_device_train_batch_size: 1
  gradient_checkpointing: true
```

### 问题：`flash_attn` 找不到

**修复**：安装 flash-attn，或直接使用标准 attention，代码会自动回退。

### 问题：`llava` 导入错误

**修复**：确保 `bash install.sh` 成功执行。国内网络下，LLaVA 优先从 PyPI 镜像安装；如果失败，请将 LLaVA 源码放到 `deps/llava` 后重新运行 `bash install.sh`。LLaVA 仓库没有 `v1.5` 分支/标签，训练请使用 `main` 分支。

```bash
# 如需从本地源码重新安装
cd deps/llava
pip install -e .
cd /data/sdb/ssh/code/ITD
```

### 问题：基础模型权重目录为空或缺失

**症状**：`python scripts/verify_setup.py` 提示 `weights/base/llava-v1.5-7b` 或 `weights/base/clip-vit-large-patch14-336` 缺失或为空。

**修复**：
1. 确认目录中确实有文件（不只是空文件夹）：
   ```bash
   ls -lh weights/base/llava-v1.5-7b
   ls -lh weights/base/clip-vit-large-patch14-336
   ```
2. 如果为空，按上方 **方案 B** 从 `hf-mirror.com` 手动下载。
3. 每个目录至少应包含：
   - `config.json`
   - 一个权重文件：`pytorch_model.bin`、`pytorch_model.bin.index.json`、`model.safetensors` 或 `model.safetensors.index.json`
4. 复制完成后再次运行：
   ```bash
   python scripts/verify_setup.py
   ```

### 问题：专家权重缺失或无法加载

**症状**：`python scripts/verify_setup.py` 提示 `weights/experts/noise.pth`、`weights/experts/jpeg.pth` 或 `weights/experts/edge_boundary.pth` 缺失；或 `python scripts/test_sfd.py` 加载 checkpoint 时报 `FileNotFoundError` / `RuntimeError`。

**修复**：
1. 确认目录存在：
   ```bash
   ls -lh weights/experts/
   ```
2. 按上方 **第 5.5 节** 训练缺失的专家：
   ```bash
   python scripts/train_experts.py --experts noise jpeg edge
   ```
3. 如果使用自定义 checkpoint，请确保它是纯 state dict（不是包含优化器状态的完整训练 checkpoint）。如有需要，可提取模型权重：
   ```python
   import torch
   ckpt = torch.load('original.pth', weights_only=True)
   torch.save(ckpt.get('model', ckpt), 'weights/experts/noise.pth')
   ```
4. 再次运行验证：
   ```bash
   python scripts/verify_setup.py
   ```

### 问题：HuggingFace 下载慢或被阻断

**修复**：`download_weights.sh` 已使用 `hf-mirror.com`。如仍失败，可显式设置镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
bash download_weights.sh
```

或手动从 `hf-mirror.com` 下载权重并放入：
- `weights/base/llava-v1.5-7b`
- `weights/base/clip-vit-large-patch14-336`

### 问题：数据集 JSON 路径不正确

**修复**：确保 JSON 中的 `Description` 字段指向数据集的绝对根目录，`image_path` 值相对于该根目录。

---

## 12. 生产部署检查清单

- [ ] 服务器已安装 CUDA 12.x 和 NVIDIA 驱动。
- [ ] `nvidia-smi` 能识别 GPU。
- [ ] 已创建 Conda/venv 环境并安装依赖。
- [ ] 项目包已上传到服务器，且 `weights/base/` 包含模型文件（`.gitignore` 会忽略该目录，打包上传时不要遗漏）。
- [ ] 基座模型权重已通过 `python scripts/verify_setup.py` 验证。
- [ ] 专家权重已训练到 `weights/experts/` 并通过 `python scripts/verify_setup.py` 验证。
- [ ] CASIA v2 数据集 JSON 索引已生成到 `datasets/raw/`（`scripts/prepare_casia.py` 只扫描已有目录，不下载数据）。
- [ ] 专家检测器已成功测试。
- [ ] 训练完成，LoRA 适配器已保存到 `logs/ckpt/itd-lora`。
- [ ] 推理和评估运行无错误。
- [ ] 单图演示脚本可在样例图像上运行。

---

## 13. 环境变量参考

| 变量 | 作用 | 示例 |
|---|---|---|
| `HF_HOME` | Hugging Face 缓存目录 | `/path/to/ITD/weights/hf_cache` |
| `CUDA_VISIBLE_DEVICES` | 选择 GPU | `0,1` |
| `USE_PROGRESS_BAR` | 是否禁用专家进度条 | `0` 或 `1` |

---

## 14. 联系与支持

LLaVA 安装相关问题，请参阅 [LLaVA GitHub Issues](https://github.com/haotian-liu/LLaVA/issues)。

ITD 相关问题，请参阅 `README.md` 和 `docs/FRAMEWORK_MAPPING.md`。
