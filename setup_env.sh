#!/usr/bin/env bash
# 一键创建 Qwen3.5-0.8B 项目所需的两个 conda 环境（已在 RTX 4090 + 驱动 580 实测跑通）：
#   - qwen35        : 全量微调训练
#   - qwen35-serve  : vLLM 推理服务
#
# 用法:
#   bash setup_env.sh           # 建两个环境
#   bash setup_env.sh train     # 只建训练环境
#   bash setup_env.sh serve     # 只建推理环境
#
# 精确版本见 env-lock/*.lock.txt（可用 `pip install -r <lock>` 复现完全一致的环境）。
set -e

TARGET="${1:-all}"
source "$(conda info --base)/etc/profile.d/conda.sh"

setup_train() {
  echo "==================== 创建训练环境 qwen35 ===================="
  conda create -y -n qwen35 python=3.11
  conda activate qwen35

  # 关键：transformers 5.x 用了 torch.float8_e8m0fnu，要求 torch >= 2.7。实测 torch 2.8.0+cu128。
  pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
      --index-url https://download.pytorch.org/whl/cu128

  # transformers 必须用 main(5.x) 才认识 Qwen3.5 混合架构（4.57.x 不认）。
  pip install "git+https://github.com/huggingface/transformers.git@main"
  pip install accelerate datasets bitsandbytes tensorboard

  # 可选：线性注意力加速 kernel；装不上可忽略（会回退较慢的 torch/sdpa 实现）。
  pip install flash-linear-attention "causal-conv1d>=1.4" || \
      echo "[warn] flash-linear-attention / causal-conv1d 安装失败，已跳过（将回退纯 torch 实现）。"

  # 注意：不要在本环境装 deepspeed —— 若本机无 CUDA toolkit(CUDA_HOME)，
  # accelerate 会在 import deepspeed 时崩溃。单卡全量微调用不到它。
  conda deactivate
  echo "[ok] qwen35 训练环境就绪"
}

setup_serve() {
  echo "==================== 创建推理环境 qwen35-serve ===================="
  conda create -y -n qwen35-serve python=3.12
  conda activate qwen35-serve

  # vLLM >= 0.17 才支持 Qwen3.5 的 GDN 混合架构；实测 0.22.0。
  # vllm 会自动拉取匹配的 torch(2.11/cu130) 与 transformers，故单独一个环境，避免冲突。
  pip install -U vllm
  conda deactivate
  echo "[ok] qwen35-serve 推理环境就绪"
  echo "    提示：serve 时需设 VLLM_USE_FLASHINFER_SAMPLER=0（serve_vllm.sh 已内置），"
  echo "    本机无系统 CUDA toolkit 时避免 flashinfer JIT 编译失败。"
}

setup_sglang() {
  echo "==================== 创建 SGLang 环境 qwen35-sglang ===================="
  conda create -y -n qwen35-sglang python=3.12
  conda activate qwen35-sglang
  # 用 PyPI 预编译 wheel（勿用 git main——要 Rust 编译器）。
  pip install -U sglang
  # 修 transformers(5.6) 与 kernels 的版本冲突（最新 kernels 把 version 改必填会导致 import 崩）。
  pip install "kernels>=0.12.0,<0.13"
  conda deactivate
  echo "[ok] qwen35-sglang 环境就绪"
  echo "    注意：本机无系统 CUDA toolkit 时，SGLang 启动需 nvcc/ninja/libcudart（serve_sglang.sh 已封装）。"
  echo "    详见 SGLANG.md。建议优先用 vLLM。"
}

case "${TARGET}" in
  train)  setup_train ;;
  serve)  setup_serve ;;
  sglang) setup_sglang ;;
  all)    setup_train; setup_serve ;;
  *) echo "用法: bash setup_env.sh [train|serve|sglang|all]"; exit 1 ;;
esac

echo ""
echo "完成。训练: conda activate qwen35 && bash run_train.sh"
echo "      推理: conda activate qwen35-serve && bash serve_vllm.sh"
