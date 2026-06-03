#!/usr/bin/env bash
# 创建并配置 Qwen3.5-0.8B 微调的 conda 环境
set -e

ENV_NAME=qwen35

# 创建 conda 环境（python 3.11）
conda create -y -n "${ENV_NAME}" python=3.11

# 激活环境（脚本中需要先 source conda）
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

# 安装依赖
pip install -r requirements.txt

# ----------------------------------------------------------------------------
# 提示：
# - flash-linear-attention 与 causal-conv1d 需要与本机 CUDA / PyTorch 版本匹配，
#   否则可能编译失败。若安装报错，可在 requirements.txt 中注释掉这两行，
#   模型会自动回退到较慢的纯 PyTorch 实现（功能不受影响）。
# - 如需 flash-attention，请单独按官方说明安装匹配 CUDA 的 wheel。
# ----------------------------------------------------------------------------
echo "环境 ${ENV_NAME} 准备完成。使用前请先: conda activate ${ENV_NAME}"
