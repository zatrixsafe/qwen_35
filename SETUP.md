# Qwen3.5-0.8B 全量微调 + vLLM 推理 —— 环境与搭建步骤

> 本文档基于在单卡 RTX 4090 上**实测跑通**的真实环境整理。
> 整条链路：全量微调 → 转换 → vLLM serve → OpenAI 客户端，已端到端验证。

---

## 1. 硬件与系统

| 项目 | 实测值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090 (24 GB, 计算能力 sm_89) |
| NVIDIA 驱动 | 580.159.03 |
| 操作系统 | Ubuntu 22.04.5 LTS，内核 6.8 |
| gcc / g++ | 11.4（系统自带，链接器用得到） |
| conda | Anaconda，conda 24.1.2 |

> ⚠️ **没有系统级 CUDA toolkit（无 `/usr/local/cuda`、无 `nvcc`）**。
> 这点很关键：torch 自带运行库够用，但任何需要现场编译 CUDA kernel 的组件（如 flashinfer JIT）会失败，下面有对应规避方案。

---

## 2. 为什么要分两个 conda 环境

Qwen3.5 是**很新的混合架构**（Gated DeltaNet 线性注意力 + Gated Attention），且训练栈与推理栈对 torch 版本要求**互相冲突**，所以拆成两个隔离环境：

| 环境 | 用途 | 关键依赖 |
|---|---|---|
| `qwen35` | 全量微调训练 | Python 3.11 · torch 2.8.0+cu128 · transformers 5.10.0.dev0 (main) |
| `qwen35-serve` | vLLM 推理服务 | Python 3.12 · vllm 0.22.0（自带 torch 2.11.0+cu130 · transformers 5.9.0） |

> vllm 会固定自己的 torch/transformers 版本，装进训练环境会把它冲坏，因此必须分开。
>
> **一键搭建**：`bash setup_env.sh`（建两个环境）。
> **精确复现**：`env-lock/qwen35.train.lock.txt` 与 `env-lock/qwen35-serve.lock.txt` 是两个环境的 `pip freeze` 全量锁定，建好对应 python 版本的空环境后 `pip install -r <lock 文件>` 即可装出完全一致的依赖。

---

## 3. 训练环境 `qwen35` 搭建

```bash
# 3.1 创建环境
conda create -y -n qwen35 python=3.11
conda activate qwen35

# 3.2 安装 torch（关键：transformers 5.x 用了 torch.float8_e8m0fnu，要求 torch >= 2.7）
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu128

# 3.3 安装 transformers main（5.x，才认识 qwen3_5 架构）+ 其余依赖
pip install "git+https://github.com/huggingface/transformers.git@main"
pip install accelerate datasets bitsandbytes tensorboard

# 3.4 （可选）线性注意力加速 kernel；装不上可跳过，会回退较慢的 torch/sdpa 实现
pip install flash-linear-attention causal-conv1d || true
```

**实测版本**：torch 2.8.0+cu128 · transformers 5.10.0.dev0 · accelerate 1.10.1 · datasets 4.2.0 · tokenizers 0.22.1 · bitsandbytes 0.48.1 · tensorboard 2.20.0

### 训练环境的 3 个坑（已规避）
1. **torch ≥ 2.7**：否则 `import transformers` 直接崩在 `torch.float8_e8m0fnu`。
2. **不要装 deepspeed**：若装了且本机无 CUDA toolkit，accelerate 会在 `import deepspeed` 时崩。单卡全量微调用不到，已卸载。
3. **transformers 必须 main**：4.57.x 不认识 `qwen3_5`，报 "does not recognize this architecture"。

---

## 4. 推理环境 `qwen35-serve` 搭建

```bash
# 4.1 创建环境
conda create -y -n qwen35-serve python=3.12
conda activate qwen35-serve

# 4.2 装 vllm（>=0.17 才支持 Qwen3.5 GDN 混合架构；这里用 0.22.0）
#     vllm 会自动拉匹配的 torch 2.11+cu130 与 transformers
pip install -U vllm
```

**实测版本**：vllm 0.22.0 · torch 2.11.0+cu130 · transformers 5.9.0 · flashinfer 0.6.11.post2 · triton 3.6.0 · openai 2.40.0

### 推理环境的 1 个坑（已规避）
- **flashinfer 采样器**会在启动时 JIT 编译 CUDA kernel，需要 `nvcc`。本机没有系统 CUDA toolkit → 启动失败（nvcc/ninja/链接 报错）。
  **解法**：设环境变量 `VLLM_USE_FLASHINFER_SAMPLER=0`，改用原生采样，彻底绕开 JIT（GDN 注意力走 Triton，不受影响）。已写进 `serve_vllm.sh`。
- ❌ 不要手动把 `CUDA_HOME` 指向 pip 的 cu13 toolkit 去强行编译——会触发 `CUDA error 804 (forward compatibility)`。

---

## 5. 完整使用流程

```bash
# ---------- 训练 ----------
conda activate qwen35
# 数据放到 data/train.jsonl（每行 {"messages":[{"role","content"},...]}，兼容 alpaca）
bash run_train.sh
# 产物在 outputs/qwen3_5_0_8b_sft/

# ---------- 转换为 vLLM 可服务格式 ----------
# Qwen3.5-0.8B 原始是多模态模型；vllm 只认多模态架构，不认纯文本 SFT checkpoint。
# 该脚本把微调好的语言模型权重塞回完整多模态结构。
python convert_to_vllm.py --ft_dir outputs/qwen3_5_0_8b_sft
# 产物在 outputs/qwen3_5_0_8b_sft_vllm/

# ---------- 起服务（OpenAI 兼容，端口 8000）----------
conda activate qwen35-serve
MODEL_PATH=outputs/qwen3_5_0_8b_sft_vllm bash serve_vllm.sh
# serve_vllm.sh 已内置：--language-model-only + VLLM_USE_FLASHINFER_SAMPLER=0

# ---------- 测试 ----------
python infer_test.py --prompt "你好"                  # openai 客户端（流式）
# 或 curl：
curl -s http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen3.5-0.8b-sft","messages":[{"role":"user","content":"你好"}],"max_tokens":128}'

# ---------- 停止服务 ----------
pkill -f "vllm serve"
```

---

## 6. 显存与性能（实测）

- 全量微调 0.8B：bf16 + gradient_checkpointing + adamw_torch，峰值约 6–10 GB，单卡 4090 轻松。
- vLLM 服务：max-model-len 8192 时 KV cache ~17 GB，最大并发 ~144x。
- 若 OOM：训练端减小 `--max_seq_len` / `--per_device_train_batch_size`，或换 `--optim paged_adamw_8bit`；服务端调小 `--max-model-len` / `--gpu-memory-utilization`。

---

## 7. 系统级注意事项

- **驱动自动升级会导致 GPU 失效**：apt 后台升级 NVIDIA 驱动用户态包后，内核模块仍是旧版 → `nvidia-smi` 报 "Driver/library version mismatch"，CUDA 全部不可用。**需 `sudo reboot`** 让内核模块与用户态对齐。可考虑 `sudo apt-mark hold nvidia-driver-580` 锁版本避免意外升级。
