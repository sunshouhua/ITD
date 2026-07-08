#!/usr/bin/env bash
# ITD 国内网络环境安装脚本
# 适配：Linux 服务器、CUDA 12.x、NVIDIA GPU（如 RTX 4090）
# 功能：使用清华镜像、hf-mirror.com 等国内源完成依赖安装，避免访问境外网络
# 
# 自动检测服务器已有环境：
# - 已存在 LLaVA 源码 (deps/llava)
# - 已存在基础模型权重 (weights/base/llava-v1.5-7b, weights/base/clip-vit-large-patch14-336)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

PYTHON="${PYTHON:-python3}"

echo "[install.sh] 项目目录: $(pwd)"
echo "[install.sh] Python 解释器: ${PYTHON}"

# 检查是否在国内网络环境
IS_CHINA_ENV="${ITD_CHINA_ENV:-1}"

# 检查已有环境
HAS_LLAVA_SRC=0
HAS_LLAVA_WEIGHTS=0
HAS_CLIP_WEIGHTS=0

if [ -d "deps/llava" ] && ([ -f "deps/llava/setup.py" ] || [ -f "deps/llava/pyproject.toml" ]); then
    HAS_LLAVA_SRC=1
    echo "[install.sh] ✅ 检测到 LLaVA 源码: deps/llava"
fi

if [ -d "weights/base/llava-v1.5-7b" ] && [ -f "weights/base/llava-v1.5-7b/config.json" ] && [ -f "weights/base/llava-v1.5-7b/mm_projector.bin" ]; then
    HAS_LLAVA_WEIGHTS=1
    echo "[install.sh] ✅ 检测到 LLaVA 基础模型权重: weights/base/llava-v1.5-7b"
fi

if [ -d "weights/base/clip-vit-large-patch14-336" ] && [ -f "weights/base/clip-vit-large-patch14-336/config.json" ] && [ -f "weights/base/clip-vit-large-patch14-336/pytorch_model.bin" ]; then
    HAS_CLIP_WEIGHTS=1
    echo "[install.sh] ✅ 检测到 CLIP 视觉塔权重: weights/base/clip-vit-large-patch14-336"
fi

# 1. 配置 pip 使用清华镜像
if [ "${IS_CHINA_ENV}" = "1" ]; then
    echo "[install.sh] 配置 pip 使用阿里云镜像..."
    mkdir -p ~/.pip
    cat > ~/.pip/pip.conf <<'EOF'
[global]
index-url = https://mirrors.aliyun.com/pypi/simple/
timeout = 120
trusted-host = mirrors.aliyun.com
EOF
fi

# 2. 配置 conda 清华镜像（如果存在 conda）
if command -v conda &>/dev/null && [ "${IS_CHINA_ENV}" = "1" ]; then
    echo "[install.sh] 配置 conda 使用中科大镜像..."
    conda config --add channels https://mirrors.ustc.edu.cn/anaconda/pkgs/main/ 2>/dev/null || true
    conda config --add channels https://mirrors.ustc.edu.cn/anaconda/pkgs/free/ 2>/dev/null || true
    conda config --add channels https://mirrors.ustc.edu.cn/anaconda/cloud/conda-forge/ 2>/dev/null || true
    conda config --add channels https://mirrors.ustc.edu.cn/anaconda/cloud/pytorch/ 2>/dev/null || true
    conda config --set show_channel_urls yes 2>/dev/null || true
fi

# 3. 设置 HuggingFace 镜像（国内下载模型）
if [ "${IS_CHINA_ENV}" = "1" ]; then
    export HF_ENDPOINT="https://hf-mirror.com"
    echo "[install.sh] 设置 HuggingFace 镜像: ${HF_ENDPOINT}"
fi

# 4. 创建 deps 目录提示
mkdir -p deps

# 5. 升级 pip / setuptools / wheel
echo "[install.sh] 升级 pip、setuptools、wheel..."
"${PYTHON}" -m pip install --upgrade pip setuptools wheel

# 6. 安装 PyTorch (CUDA 12.1)，使用官方 PyTorch 镜像（国内可访问）
PYTORCH_INDEX="https://download.pytorch.org/whl/cu121"
if [ "${IS_CHINA_ENV}" = "1" ]; then
    echo "[install.sh] 安装 PyTorch (CUDA 12.1)，使用官方 PyTorch 镜像（国内可访问）..."
fi

echo "[install.sh] PyTorch 镜像源: ${PYTORCH_INDEX}"
"${PYTHON}" -m pip install torch==2.1.2 torchvision==0.16.2 --index-url "${PYTORCH_INDEX}"

# 7. 安装 requirements.txt 依赖
echo "[install.sh] 安装 requirements.txt 依赖..."
"${PYTHON}" -m pip install -r requirements.txt

# 8. 安装 LLaVA
# 国内网络优先尝试 pip 安装；失败后尝试本地 deps/llava；再失败则提示用户
echo "[install.sh] 安装 LLaVA..."
LLAVA_INSTALLED=0

# 如果本地已提供 LLaVA 源码，优先使用本地安装（最可靠）
if [ -d "deps/llava" ] && ([ -f "deps/llava/setup.py" ] || [ -f "deps/llava/pyproject.toml" ]); then
    echo "[install.sh] 检测到本地 deps/llava，优先从本地源码安装 LLaVA..."
    cd deps/llava
    "${PYTHON}" -m pip install -e .
    cd "${SCRIPT_DIR}"
    LLAVA_INSTALLED=1
elif "${PYTHON}" -m pip install llava==1.2.2.post1; then
    echo "[install.sh] LLaVA 通过 pip 安装成功"
    LLAVA_INSTALLED=1
else
    echo "[install.sh] pip 安装 LLaVA 失败，且未找到本地 deps/llava 目录。"
fi

if [ "${LLAVA_INSTALLED}" = "0" ]; then
    echo "[install.sh] 错误：无法安装 LLaVA。"
    echo "[install.sh] 由于服务器无法访问境外网络，请按以下方式之一提供 LLaVA 源码："
    echo "  方式1：从 Gitee 镜像下载 LLaVA 源码到本项目的 deps/llava 目录"
    echo "        git clone https://gitee.com/mirrors/LLaVA.git deps/llava"
    echo "  方式2：从其他可访问 GitHub 的机器下载 LLaVA 源码，上传到本服务器的 deps/llava 目录"
    echo "        git clone https://github.com/haotian-liu/LLaVA.git "
    echo "        将 LLaVA 文件夹重命名为 llava 并放到本项目的 deps/ 目录下"
    echo "  方式3：使用已下载的 LLaVA 源码压缩包"
    echo "        tar -xzvf LLaVA.tar.gz -C deps/"
    echo "        mv deps/LLaVA deps/llava"
    echo ""
    echo "[install.sh] 上传完成后，请重新运行 bash install.sh"
    exit 1
fi

# 9. 安装 DeepSpeed（可选，加速训练）
echo "[install.sh] 安装 DeepSpeed..."
"${PYTHON}" -m pip install deepspeed==0.14.0 || {
    echo "[install.sh] WARNING: DeepSpeed 安装失败，训练将回退到普通 PyTorch 数据并行。"
}

# 10. 验证安装
echo "[install.sh] 验证 PyTorch CUDA 可用性..."
"${PYTHON}" - <<'PY'
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"GPU count: {torch.cuda.device_count()}")
PY

echo "[install.sh] 验证 LLaVA 安装..."
"${PYTHON}" -c "import llava; print('LLaVA 导入成功')" || {
    echo "[install.sh] WARNING: LLaVA 导入失败，请检查安装日志。"
    exit 1
}

echo "[install.sh] 全部依赖安装完成。"

# 11. 检查模型权重状态
echo "[install.sh] --- 模型权重状态 ---"
if [ "${HAS_LLAVA_WEIGHTS}" = "1" ] && [ "${HAS_CLIP_WEIGHTS}" = "1" ]; then
    echo "[install.sh] ✅ 所有基础模型权重已就绪:"
    echo "[install.sh]   - LLaVA: weights/base/llava-v1.5-7b"
    echo "[install.sh]   - CLIP: weights/base/clip-vit-large-patch14-336"
    echo "[install.sh] 下一步：python scripts/verify_setup.py"
elif [ "${HAS_LLAVA_WEIGHTS}" = "0" ]; then
    echo "[install.sh] ❌ 缺少 LLaVA 基础模型权重"
    echo "[install.sh]   请确保 weights/base/llava-v1.5-7b/ 目录包含完整模型文件"
    echo "[install.sh]   或运行: bash download_weights.sh"
elif [ "${HAS_CLIP_WEIGHTS}" = "0" ]; then
    echo "[install.sh] ❌ 缺少 CLIP 视觉塔权重"
    echo "[install.sh]   请确保 weights/base/clip-vit-large-patch14-336/ 目录包含完整模型文件"
    echo "[install.sh]   或运行: bash download_weights.sh"
fi

echo ""
echo "[install.sh] 📋 安装完成检查清单:"
echo "[install.sh]   [ ] Python 环境配置完成"
echo "[install.sh]   [ ] PyTorch + CUDA 安装完成"
echo "[install.sh]   [ ] LLaVA 源码安装完成"
echo "[install.sh]   [ ] 基础模型权重已就绪"
echo "[install.sh]   [ ] DeepSpeed 安装完成（可选）"
echo ""
echo "[install.sh] 下一步操作:"
echo "[install.sh]   1. 验证环境: python scripts/verify_setup.py"
echo "[install.sh]   2. 准备数据集: python scripts/run_all_experiments.py --skip-experts --skip-training"
echo "[install.sh]   3. 训练专家检测器: python scripts/train_experts.py"
echo "[install.sh]   4. 训练 LoRA: python -m train.pipeline --config config/train_config_casia_imd.yaml --run-train"
echo "[install.sh]   5. 运行所有实验: python scripts/run_all_experiments.py"
