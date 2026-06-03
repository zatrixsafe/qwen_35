#!/usr/bin/env bash
# 用 vLLM 启动 OpenAI 兼容的推理服务（端口 8000）。已在 RTX 4090 实测验证。
#
# 重要背景（踩坑总结）：
# 1) Qwen3.5-0.8B 原始模型是【多模态】(Qwen3_5ForConditionalGeneration，带 vision tower)。
#    我们的全量微调用 AutoModelForCausalLM 只训了【纯文本 LM】，存出来是 Qwen3_5ForCausalLM。
#    但 vLLM 0.22 的注册表里只有多模态架构、没有纯文本入口，直接 serve 纯文本 checkpoint 会报
#    "Expected Qwen3_5Config but found Qwen3_5TextConfig"。
#    => 解决：先用 convert_to_vllm.py 把微调 LM 权重塞回完整多模态结构，得到 outputs/*_vllm，
#       再用 --language-model-only 只加载语言模型部分来服务。
# 2) flashinfer 采样器会在启动时 JIT 编译 CUDA kernel，需要系统 CUDA toolkit(nvcc)。
#    本机没有 => 设 VLLM_USE_FLASHINFER_SAMPLER=0 改用原生采样，彻底绕开 JIT。
#    （GDN 注意力走 Triton，不受影响。）
# 3) 推理用独立环境 qwen35-serve（vllm 自带 torch 2.11/cu130），与训练环境 qwen35 隔离。

set -euo pipefail

# 推理环境的 vllm（不要用训练环境）。
VLLM_BIN="/home/alan/anaconda3/envs/qwen35-serve/bin/vllm"

# 模型路径：默认指向【转换后】的可服务 checkpoint（见 convert_to_vllm.py）。
# 也可直接填 "Qwen/Qwen3.5-0.8B" 跑官方原始模型（同样需要 --language-model-only）。
MODEL_PATH="${MODEL_PATH:-outputs/smoke_test_vllm}"

SERVED_MODEL_NAME="qwen3.5-0.8b-sft"
PORT=8000

# 关键环境变量：禁用 flashinfer 采样器，避免无 nvcc 时 JIT 编译失败。
export VLLM_USE_FLASHINFER_SAMPLER=0

# 提示：
#   - 模型默认为非思考 (non-thinking) 模式。
#   - 若显存不足 (OOM)，调小 --max-model-len 或 --gpu-memory-utilization。
CUDA_VISIBLE_DEVICES=0 "${VLLM_BIN}" serve "${MODEL_PATH}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --port "${PORT}" \
    --language-model-only \
    --trust-remote-code \
    --dtype bfloat16 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.85
