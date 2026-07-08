#!/usr/bin/env bash
# 国内网络环境下下载 LLaVA 基座模型与 CLIP 视觉塔到 weights/base/ 目录
# 使用 HuggingFace 国内镜像 hf-mirror.com，支持断点续传
# 如果 weights/base/ 下已包含完整模型文件，download_weights.py 会自动跳过。

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# 默认使用国内镜像
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-weights/hf_cache}"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_ENABLE_HF_TRANSFER=0

echo "[download_weights.sh] 使用 HuggingFace 镜像: ${HF_ENDPOINT}"
echo "[download_weights.sh] HuggingFace 缓存目录: ${HF_HOME}"

python download_weights.py

echo "[download_weights.sh] 下载完成。"
echo "[download_weights.sh] 模型权重保存在:"
echo "  - weights/base/llava-v1.5-7b"
echo "  - weights/base/clip-vit-large-patch14-336"
echo "[download_weights.sh] 如果下载失败，可手动从 hf-mirror.com 下载并放到上述目录。"
