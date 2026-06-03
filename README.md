# Qwen3.5-0.8B 单卡 4090 全量微调 + vLLM/SGLang 推理

在单张 **RTX 4090 (24GB)** 上对 **`Qwen/Qwen3.5-0.8B`** 做**全量微调（非 LoRA）**，并用 **vLLM** 部署 OpenAI 兼容服务。整条链路（训练 → 转换 → serve → 评测）已实测跑通。

> 详细环境与搭建步骤见 **[SETUP.md](SETUP.md)**；本文是总览与使用说明。

---

## 1. 两个关键事实（先看，否则会踩坑）

1. **Qwen3.5 是混合架构**（Gated DeltaNet 线性注意力 + Gated Attention）。必须用 **transformers main(5.x)**，且 transformers 5.x 要求 **torch ≥ 2.7**。
2. **`Qwen3.5-0.8B` 官方就是多模态（视觉-语言）模型**（`Qwen3_5ForConditionalGeneration`，自带 vision tower）。
   - 我们用 `AutoModelForCausalLM` 加载，transformers 只取其中的**语言模型**部分来训练 → 微调产物是**纯文本** checkpoint。
   - vLLM 只注册了多模态架构、不认纯文本 checkpoint，所以 **serve 前需用 `convert_to_vllm.py` 把微调好的语言模型权重塞回完整结构**，再用 `--language-model-only` 服务。

---

## 2. 环境（两个隔离的 conda 环境）

| 环境 | 用途 | 核心栈 |
|---|---|---|
| `qwen35` | 训练 | Python 3.11 · torch 2.8.0+cu128 · transformers 5.x(main) · accelerate/datasets |
| `qwen35-serve` | 推理 | Python 3.12 · vllm 0.22 (自带 torch 2.11/cu130) |

> vLLM 会固定自己的 torch/transformers，装进训练环境会冲突，故分开。完整安装命令见 **[SETUP.md](SETUP.md)** 第 3、4 节。

显存：0.8B 全量微调（bf16 + 梯度检查点 + AdamW）峰值约 **6–14GB**，4090 轻松；vLLM 服务 KV cache 约 17GB。

---

## 3. 数据准备

JSONL，每行一个样本，推荐 messages 对话格式：

```json
{"messages":[{"role":"user","content":"你好，介绍一下你自己"},{"role":"assistant","content":"我是……"}]}
```

也兼容 Alpaca 格式（`{instruction, input, output}`，自动转换）。把数据放到 `data/train.jsonl`，可参考 `data/sample.jsonl`。
数据加载 / 对话模板渲染 / assistant-only loss mask / collator 见 `src/data_utils.py`。

---

## 4. 训练

```bash
conda activate qwen35
bash run_train.sh                 # 调用 train_sft.py
```

关键默认超参：

| 超参 | 默认 | 说明 |
|---|---|---|
| `learning_rate` | `1e-5` | 全量微调用较小 lr |
| `num_train_epochs` | `3` | |
| `per_device_train_batch_size` | `1` | |
| `gradient_accumulation_steps` | `16` | 等效 batch=16 |
| `max_seq_len` | `2048` | |
| 精度 | `bf16` | |
| `gradient_checkpointing` | 开 | 省显存 |
| loss | **assistant-only** | 仅对 assistant 回复计 loss |

改超参直接编辑 `run_train.sh`。显存吃紧（如换 2B）可加 `--optim paged_adamw_8bit`，或 `--deepspeed configs/ds_zero2_offload.json`。
产物保存在 `outputs/qwen3_5_0_8b_sft/`。

---

## 5. 转换为 vLLM 可服务格式

```bash
conda activate qwen35
python convert_to_vllm.py --ft_dir outputs/qwen3_5_0_8b_sft
# 产出 outputs/qwen3_5_0_8b_sft_vllm/（完整多模态结构，LM 权重=你的微调权重）
```

该步把微调的语言模型权重写回原始多模态结构、保留官方 vision tower（已验证微调权重 **320/320 bit 级一致**）。

---

## 6. 推理服务（OpenAI 兼容，端口 8000）

```bash
conda activate qwen35-serve
MODEL_PATH=outputs/qwen3_5_0_8b_sft_vllm bash serve_vllm.sh
```

`serve_vllm.sh` 已内置关键配置：`--language-model-only`（只加载语言模型）+ `VLLM_USE_FLASHINFER_SAMPLER=0`（绕开无 nvcc 时的 flashinfer JIT 编译）。

> **SGLang（备选）**：也可用 `bash serve_sglang.sh`（环境 `qwen35-sglang`）。但本机无系统 CUDA toolkit 时 SGLang 启动需较多环境手术（已封装在脚本里），**推荐优先用 vLLM**。完整过程见 **[SGLANG.md](SGLANG.md)**。三后端（transformers/vLLM/SGLang）greedy 输出实测逐字一致。

**测试：**

```bash
python infer_test.py --prompt "你好"          # openai 客户端（流式）
python infer_test.py --no-server --model outputs/qwen3_5_0_8b_sft --prompt "你好"   # 不连服务，本地transformers生成

# curl（注意 model 用 served-model-name: qwen3.5-0.8b-sft）
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen3.5-0.8b-sft",
  "messages": [{"role": "user", "content": "用一句话介绍你自己"}],
  "temperature": 1.0, "top_p": 1.0, "extra_body": {"top_k": 20}
}'

# 停止服务
pkill -f "vllm serve"
```

> 官方推荐采样：`temperature=1.0, top_p=1.0, top_k=20`。

---

## 7. 评测：vLLM vs transformers 一致性

`eval_compare.py` 在**相同输入 token + greedy 解码**下对比"transformers 本地加载微调模型"与"vLLM 服务"的输出：

```bash
conda activate qwen35      # 需能本地加载模型 + 访问运行中的服务
python eval_compare.py --hf_model outputs/qwen3_5_0_8b_sft --max_new_tokens 64
```

实测 **12/12 prompt 输出逐字一致、字符级 100%** → 证明转换无损、服务行为与本地模型等价。

---

## 8. 目录结构

```
qwen3_5/
├── README.md / SETUP.md / SGLANG.md  # 总览 / 环境搭建 / SGLang 实战记录
├── requirements.txt               # 训练依赖（含版本约束）
├── env-lock/                      # 两个环境的 pip freeze 精确锁定（完全复现用）
│   ├── qwen35.train.lock.txt
│   └── qwen35-serve.lock.txt
├── setup_env.sh                   # 一键创建两个环境（train + serve）
├── train_sft.py                   # HF Trainer 全量微调入口
├── run_train.sh                   # 单卡训练启动
├── src/data_utils.py              # 数据加载 + 对话模板 mask + collator
├── configs/ds_zero2_offload.json  # DeepSpeed 备选（更大模型用）
├── convert_to_vllm.py             # 纯文本 checkpoint → vLLM 可服务结构
├── serve_vllm.sh / serve_sglang.sh# OpenAI 兼容服务（端口 8000）
├── infer_test.py                  # 推理客户端（含 --no-server 本地生成）
├── eval_compare.py                # vLLM vs transformers 一致性评测
└── data/sample.jsonl              # 示例数据（train.jsonl 自备，已 gitignore）
```

---

## 9. 常见问题（FAQ）

**报错不认识 `qwen3_5` 架构** → transformers 太旧，需 main(5.x)：`pip install "git+https://github.com/huggingface/transformers.git@main"`（且 torch ≥ 2.7）。

**`import transformers` 崩在 `torch.float8_e8m0fnu`** → torch < 2.7，升级到 2.8.0+cu128。

**训练启动时 deepspeed/CUDA_HOME 报错** → 本机无 CUDA toolkit；训练环境**不要装 deepspeed**（已说明）。

**vLLM 启动报 "Could not find nvcc" / ninja / collect2 链接失败** → flashinfer 在 JIT 编译采样 kernel。设 `VLLM_USE_FLASHINFER_SAMPLER=0`（`serve_vllm.sh` 已内置）。**不要**手动把 CUDA_HOME 指向 pip 的 cu13，会触发 CUDA error 804。

**vLLM 报 "Expected Qwen3_5Config but found Qwen3_5TextConfig"** → 直接 serve 了纯文本 checkpoint；先跑 `convert_to_vllm.py`，serve 时加 `--language-model-only`。

**`nvidia-smi` 报 "Driver/library version mismatch"** → 系统(apt)后台升级了 NVIDIA 驱动用户态但内核模块未更新，**需 `sudo reboot`**。可 `sudo apt-mark hold nvidia-driver-580` 锁版本。

**显存不足 (OOM)** → 减小 `--max_seq_len` / `--per_device_train_batch_size`（增大 grad_accum 维持等效 batch），或 `--optim paged_adamw_8bit`，或 DeepSpeed offload；服务端调小 `--max-model-len` / `--gpu-memory-utilization`。
