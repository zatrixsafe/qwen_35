#!/usr/bin/env bash
# 用 SGLang 启动 OpenAI 兼容的推理服务（端口 8000）。
# Qwen3.5 是混合架构 (Gated DeltaNet + Gated Attention)，官方说明兼容 SGLang。
# 注意：混合架构可能需要较新版本的 SGLang，若启动报错请先升级 SGLang。

set -euo pipefail

# 模型路径：默认指向微调输出目录。
# 也可以改成 "Qwen/Qwen3.5-0.8B" 直接跑官方原始模型。
MODEL_PATH="outputs/qwen3_5_0_8b_sft"

# 对外暴露的模型名（OpenAI 接口里 model 字段用这个）。
SERVED_MODEL_NAME="qwen3.5-0.8b-sft"
PORT=8000

# 提示：
#   - 模型默认为非思考 (non-thinking) 模式。
#   - 若显存不足 (OOM)，可调小 --context-length 或 --mem-fraction-static。
python -m sglang.launch_server \
    --model-path "${MODEL_PATH}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --port "${PORT}" \
    --trust-remote-code \
    --dtype bfloat16 \
    --context-length 8192 \
    --mem-fraction-static 0.85
