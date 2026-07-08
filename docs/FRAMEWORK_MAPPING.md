# X2-DFD 到 ITD 框架映射说明

本文档说明如何将 **X2-DFD**（Chen 等，2024）的理论框架适配到面向通用图像篡改检测的 **ITD** 项目。

---

## 1. 问题域迁移

| 方面 | X2-DFD | ITD |
|---|---|---|
| 任务 | Deepfake / 人脸伪造检测 | 通用图像篡改检测 |
| 类别 | `real` / `fake` | `authentic` / `tampered` |
| 主要篡改痕迹 | 混合痕迹、扩散痕迹、面部不一致 | 噪声/源不一致、JPEG 压缩伪影、边界不连续 |
| 基础模型 | LLaVA-1.5-7B / 13B | LLaVA-1.5-7B |

---

## 2. 三阶段框架映射

### 阶段 1：模型特征评估（MFA）

**X2-DFD（论文）**：
- 使用 GPT-4o 生成 `N_f` 个与伪造相关的问题。
- 让基础 MLLM 在评估图像上回答 yes/no 问题。
- 计算每个问题的平衡准确率（BA）并排序。
- 人工验证过滤无关特征。

**X2-DFD（代码）**：
- 在 `eval/tools/feature_annotation.py` 中实现。
- 使用 GPT-4o 生成问题，LLaVA 回答。

**ITD 实现**：
- 默认无需 OpenAI API。
- 预定义的篡改相关问题存放在 `datasets/prompts/tampering_prompts.json` 的 `mfa_questions` 中。
- `authentic` 和 `tampered` 两类的强特征预列在 `strong_features` 中。
- 可选：在 `train/tools/build_dataset.py` 中开启 `use_mfa=True` 以模拟排序（可扩展为真实 LLM 评估）。

| X2-DFD 组件 | ITD 对应实现 |
|---|---|
| `N_f` 个问题 | `tampering_prompts.json` 中的 `mfa_questions` |
| 基于 BA 的排序 | 预定义排序 + 可选启发式排序 |
| 人工验证 | 通过精选的提示模板实现 |

---

### 阶段 2：强特征增强（SFS）

**X2-DFD（论文）**：
- 将强特征总结为 `P_real` 和 `P_fake` 提示。
- 构建 VQA 对：`(图像, P_fixed, A_final)`，其中 `A_final = 判决 + 解释`。

**X2-DFD（代码）**：
- 在 `train/pipeline.py` 和 `eval/tools/feature_annotation.py` 中实现。
- 基于强特征使用 GPT-4o 生成解释。

**ITD 实现**：
- 基于规则的提示模板存放在 `datasets/prompts/tampering_prompts.json` 的 `prompt_templates` 中。
- `train/tools/build_dataset.py` 根据标签和最强专家信号选择解释模板。
- 使用 `utils.annotation_utils.compose_labeled_response` 为 GPT 回复添加 `This image is authentic/tampered.` 前缀。

| X2-DFD 组件 | ITD 对应实现 |
|---|---|
| `P_real` / `P_fake` | `prompt_templates.authentic` / `prompt_templates.tampered` |
| `P_fixed` | `Is this image authentic or tampered?` |
| `A_final` | `compose_labeled_response()` 的输出 |
| VQA 数据集 | `logs/datasets/train_merged.json` |

---

### 阶段 3：弱特征补充（WFS）

**X2-DFD（论文）**：
- 部署特定特征检测器（SFD）提取弱特征（如混合检测器、扩散检测器）。
- 将检测器分数 `s` 注入提示。
- 训练 MLLM 利用这些弱信号。

**X2-DFD（代码）**：
- 在 `utils/model_scoring.py` 和 `train/pipeline.py` 中实现。
- 支持 `blending`、`diffusion_detector`、`aligner`、`forensics` 等 provider。
- 支持多专家提示和基于阈值的辅助说明。

**ITD 实现**：
- 三个轻量可训练专家：`Noise`（Bayar CNN）、`JPEG`（DCT CNN）、`Edge/Boundary`（ResNet18 分割）。
- 所有专家均在 `utils/model_scoring.py` 中注册。
- 每个专家输出 `[0, 1]` 范围内的 `P(tampered)` 分数，作为 LLaVA 难以直接感知的互补弱信号。
- 分数通过 `build_multi_expert_prompt()` 注入提示。
- 当分数超过阈值（`lo`/`hi`）时，在 `train/tools/build_dataset.py` 中添加辅助说明。

| X2-DFD 组件 | ITD 对应实现 |
|---|---|
| 专家检测器 | `BayarNoiseDetector`、`DCTArtifactDetector`、`EdgeBoundaryDetector` |
| 分数 `s` | `[0, 1]` 范围内的 `P(tampered)` |
| 分数注入 | `utils.annotation_utils.build_multi_expert_prompt()` |
| 辅助说明 | `train/tools/build_dataset.py` 中基于阈值的说明 |

---

## 3. 训练与推理映射

### 训练

| X2-DFD | ITD |
|---|---|
| 使用 LoRA 微调 LLaVA | `train/model_train.py` 封装 `llava.train.train` |
| 2 层 MLP projector + LoRA | `mm_projector_type: mlp2x_gelu`，`lora_r: 16` |
| 在 FF++ 上训练 3 个 epoch | 在 CASIA v2 上训练 3 个 epoch |
| 单张 RTX 4090 | 默认单张 RTX 4090，或多 GPU（`--gpus`） |

### 推理

| X2-DFD | ITD |
|---|---|
| `eval/infer/runner.py` | `eval/infer/runner.py`（适配篡改检测） |
| 测试时注入专家分数 | `eval/infer/runner.py::_build_scored_items()` |
| 输出判决 + 解释 | `utils/lora_inference.py` |
| 提取 real/fake 分数 | `utils/lora_inference.py::_extract_scores_from_text()` |

---

## 4. 评估映射

| X2-DFD | ITD |
|---|---|
| 帧级 / 视频级 AUC | 图像级 AUC |
| Accuracy、EER、AP | `utils/evaluation.py` |
| 解释指标（BLEU、CIDEr、ROUGE-L、METEOR、SPICE） | 可选：`utils/evaluation.py::evaluate_explanation()` |
| 人工评估 / GPT-4o 评估 | 未实现（可后续添加） |

---

## 5. 代码复用说明

- **`XITD/` 中的代码未被复用**。ITD 基于 X2-DFD 的设计模式从零实现。
- **LLaVA 训练代码** 通过官方 `llava` Python 包或本地 `deps/llava` 源码复用（`install.sh` 会自动处理）。
- **基座模型权重**已预置在 `weights/base/`，上传到服务器后无需联网下载。
- **项目结构** 借鉴 X2-DFD，但针对通用图像篡改检测做了简化。

---

## 6. 可扩展性

ITD 保留了 X2-DFD 的即插即用设计：

1. **新增专家检测器**：在 `src/` 中实现模型封装，并在 `utils/model_scoring.py` 中注册 provider。
2. **新增数据集**：添加 JSON 文件并更新 `config/train_config.yaml`。
3. **新增强特征**：在 `datasets/prompts/tampering_prompts.json` 中添加模板。
4. **更换 MLLM 骨干**：在配置中替换 `model.base`（支持未来的 MLLM）。

---

## 7. 总结表

| X2-DFD 阶段 | X2-DFD 代码模块 | ITD 对应模块 | 状态 |
|---|---|---|---|
| MFA | `eval/tools/feature_annotation.py` | `datasets/prompts/tampering_prompts.json` + `train/tools/build_dataset.py::run_mfa()` | 已实现（基于规则，无需 API） |
| SFS | `train/pipeline.py` + 标注工具 | `train/tools/build_dataset.py` + `utils/annotation_utils.py` | 已实现 |
| WFS | `utils/model_scoring.py` + `src/blending/` + `src/diffusion/` | `utils/model_scoring.py` + `src/noise_expert/`、`src/jpeg_expert/`、`src/edge_boundary/` | 已实现 |
| 训练 | `train/model_train.py` + `train/pipeline.py` | `train/model_train.py` + `train/pipeline.py` | 已实现 |
| 推理 | `eval/infer/runner.py` | `eval/infer/runner.py` | 已实现 |
| 评估 | `utils/lora_inference.py` + 指标 | `utils/evaluation.py` + `eval/tools/evaluate_results.py` | 已实现 |

该映射说明 ITD 在忠实实现 X2-DFD 框架的同时，成功将其适配到了通用图像篡改检测领域。
