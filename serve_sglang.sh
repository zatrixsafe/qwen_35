#!/usr/bin/env bash
# 用 SGLang 启动 OpenAI 兼容推理服务（端口 8000）。已在 RTX 4090 实测跑通。
#
# ⚠ 强烈建议优先用 vLLM（serve_vllm.sh）——在本机（无系统 CUDA toolkit）上 SGLang 需要
#   较多环境手术。完整背景与踩坑见 SGLANG.md。本脚本封装了所有必要的环境变量。
#
# 前置条件（一次性，见 SGLANG.md / setup_env.sh）：
#   1) conda env qwen35-sglang：pip install sglang（预编译 wheel，勿用 git main——要 Rust）
#   2) 降级 kernels：pip install "kernels>=0.12.0,<0.13"（修 transformers 5.6 兼容）
#   3) checkpoint 需含 processor 配置：python convert_to_vllm.py 已会保存；
#      若缺，跑 AutoProcessor.from_pretrained(base).save_pretrained(<ckpt>)
#   4) 需要 nvcc + ninja + libcudart（SGLang 启动时 JIT 编译 kernel）：
#      本脚本用 CUDA_HOME 指向一套带 nvcc 的 pip CUDA toolkit，并补 libcudart.so/lib64 链接。

set -euo pipefail

ENVB="/home/alan/anaconda3/envs/qwen35-sglang/bin"
# 一套带 nvcc 的完整 pip CUDA13 toolkit（这里复用推理环境 qwen35-serve 里的；也可在本环境装 nvidia-cuda-nvcc）
CUDA_HOME_DIR="${CUDA_HOME_DIR:-/home/alan/anaconda3/envs/qwen35-serve/lib/python3.12/site-packages/nvidia/cu13}"

MODEL_PATH="${MODEL_PATH:-outputs/qwen3_5_0_8b_sft_vllm}"   # 用转换后的完整结构 checkpoint（含 processor 配置）
SERVED_MODEL_NAME="qwen3.5-0.8b-sft"
PORT="${PORT:-8000}"

# 补齐 JIT 编译/链接所需：libcudart.so 无版本符号链接 + lib64->lib（toolkit 用 lib，编译器找 lib64）
[ -e "${CUDA_HOME_DIR}/lib64" ] || ln -s lib "${CUDA_HOME_DIR}/lib64" 2>/dev/null || true
[ -e "${CUDA_HOME_DIR}/lib/libcudart.so" ] || ln -s libcudart.so.13 "${CUDA_HOME_DIR}/lib/libcudart.so" 2>/dev/null || true

export USE_HUB_KERNELS=NO                       # 避免 transformers hub kernels（与 kernels 库版本冲突）
export CUDA_HOME="${CUDA_HOME_DIR}"
export PATH="${ENVB}:${CUDA_HOME_DIR}/bin:${PATH}"          # ninja(env bin) + nvcc(cu13 bin)
export LIBRARY_PATH="${CUDA_HOME_DIR}/lib"                  # 链接期找 libcudart
export LD_LIBRARY_PATH="${CUDA_HOME_DIR}/lib:${LD_LIBRARY_PATH:-}"   # 运行期加载

# --attention-backend triton + --sampling-backend pytorch：尽量少依赖 flashinfer；
# 即便如此 sgl 仍会 JIT 编译 activation 等 kernel（故上面的 nvcc/ninja/cudart 必备）。
CUDA_VISIBLE_DEVICES=0 "${ENVB}/python" -m sglang.launch_server \
    --model-path "${MODEL_PATH}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --host 127.0.0.1 --port "${PORT}" \
    --attention-backend triton \
    --sampling-backend pytorch \
    --context-length 8192 \
    --mem-fraction-static 0.8 \
    --trust-remote-code
