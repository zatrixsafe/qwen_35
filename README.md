# Qwen3.5-0.8B 单卡 4090 全量微调 + vLLM/SGLang 推理

## 1. 项目简介

本项目演示如何在**单张 RTX 4090 (24GB)** 上对 **Qwen/Qwen3.5-0.8B** 进行**全量微调（Full Fine-Tuning，非 LoRA）**，并使用 **vLLM** 或 **SGLang** 部署 OpenAI 兼容的推理服务。

Qwen3.5 采用**混合架构（Hybrid Architecture）**，在层间交替使用 **Gated DeltaNet（线性注意力 / 状态空间式）** 与 **Gated Attention（门控标准注意力）**。这种设计在长序列下兼顾效率与表达能力，但也带来两点要求：

- 需要**较新版本的 `transformers`**，否则会因为不认识 `Qwen3.5` 的 `model_type` / 架构而报错。
- 线性注意力部分依赖专用 **kernel**（如 `flash-linear-attention`、`causal-conv1d`）以获得最佳速度；若未安装会**回退到纯 PyTorch 实现**，功能正常但速度较慢。

> 说明：相比 LoRA，全量微调会更新模型的全部参数，需要更多显存与显存中的优化器状态，但对小模型（0.8B）而言在 4090 上完全可行，且通常能获得更好的下游效果。

## 2. 硬件 / 显存说明

在 **bf16 + AdamW** 配置下，0.8B 全量微调的显存占用大致包括：模型权重、梯度、AdamW 一阶/二阶动量、激活值。开启 `gradient_checkpointing` 后，0.8B 全量微调约需 **11–14GB 显存**，单卡 4090 24GB 可轻松跑起，并留有余量用于更长序列或更大 batch。

| 模型规模 | 全量微调 (bf16 + AdamW) | 建议 |
|----------|------------------------|------|
| 0.8B | 约 11–14GB | 4090 轻松运行，默认配置即可 |
| 2B | 约 24GB 边界或超出 | 需开启 **8-bit 优化器**（`paged_adamw_8bit`）或 **DeepSpeed ZeRO-2 + offload** |

> 显存与 `max_seq_len`、`per_device_train_batch_size`、`gradient_checkpointing` 强相关；OOM 时优先调这几项（见第 8 节）。

## 3. 环境安装

推荐使用提供的脚本一键创建 conda 环境（`qwen35`，Python 3.11）并安装依赖：

```bash
bash setup_env.sh
```

或手动安装：

```bash
conda create -n qwen35 python=3.11 -y
conda activate qwen35
pip install -r requirements.txt
```

> **关于线性注意力 kernel：** `flash-linear-attention` 和 `causal-conv1d` 对编译环境（CUDA / 工具链）较敏感，可能装不上。**装不上时可在 `requirements.txt` 中将其注释掉**，模型会自动回退到较慢的纯 PyTorch 实现，训练与推理仍可正常进行，只是速度下降。
>
> 此外请确保 `transformers` 为较新版本（见第 8 节），否则会无法识别 Qwen3.5 的混合架构。

## 4. 数据准备

训练数据为 **JSONL** 格式，每行一个样本。推荐使用 messages 对话格式：

```json
{"messages":[{"role":"user","content":"你好，介绍一下你自己"},{"role":"assistant","content":"我是一个由 Qwen3.5 微调而来的助手……"}]}
```

也**兼容 Alpaca 格式**（`{instruction, input, output}`），会被自动转换为对话格式：

```json
{"instruction":"把下面的句子翻译成英文","input":"今天天气很好","output":"The weather is nice today."}
```

使用步骤：

1. 把你的训练数据放到 `data/train.jsonl`。
2. 可参考示例文件 `data/sample.jsonl` 了解格式。

数据加载、对话模板渲染（SFT 预处理）与 batch 拼接（collator）逻辑见 `src/data_utils.py`。

## 5. 训练

一键启动单卡全量微调：

```bash
bash run_train.sh
```

该脚本调用 `train_sft.py`（基于 HuggingFace `Trainer`）。关键超参默认值如下：

| 超参 | 默认值 | 说明 |
|------|--------|------|
| `learning_rate` | `1e-5` | 全量微调建议较小学习率 |
| `num_train_epochs` | `3` | 训练轮数 |
| `per_device_train_batch_size` | `1` | 单卡 batch size |
| `gradient_accumulation_steps` | `16` | 等效 batch = 1 × 16 = 16 |
| `max_seq_len` | `2048` | 最大序列长度 |
| 精度 | `bf16` | 4090 原生支持 |
| `gradient_checkpointing` | 开启 | 显著降低显存 |
| loss 计算 | **assistant-only** | 仅对 assistant 回复部分计算 loss，user/prompt 部分被 mask |

**修改超参：** 直接编辑 `run_train.sh` 中传给 `train_sft.py` 的命令行参数即可，例如调整 `--learning_rate`、`--num_train_epochs`、`--max_seq_len`、`--per_device_train_batch_size`、`--gradient_accumulation_steps` 等。

**切换到 DeepSpeed（备选方案）：** 当显存吃紧（如换更大模型）时，可启用 DeepSpeed ZeRO-2 + offload。在启动命令中加上：

```bash
--deepspeed configs/ds_zero2_offload.json
```

该配置将优化器状态 offload 到 CPU，进一步降低显存占用（代价是速度下降）。

## 6. 推理加速

训练完成后，可用 **vLLM** 或 **SGLang** 启动 **OpenAI 兼容**的推理服务（**二选一**，均监听端口 **8000**）。

**方式一：vLLM**

```bash
bash serve_vllm.sh
```

**方式二：SGLang**

```bash
bash serve_sglang.sh
```

> 两者都提供与 OpenAI API 兼容的接口（`/v1/chat/completions` 等），按需选择其一即可。

**curl 示例：**

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.5-0.8b",
    "messages": [{"role": "user", "content": "用一句话介绍你自己"}],
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 20
  }'
```

**Python 客户端示例：**

```bash
# 连接已启动的服务（端口 8000）
python infer_test.py

# 不启服务，直接本地加载模型生成
python infer_test.py --no-server
```

> **官方推荐采样参数：** `temperature=1.0`、`top_p=1.0`、`top_k=20`。建议沿用以获得稳定生成效果。

## 7. 目录结构

```
qwen3_5/
├── README.md                      # 本文档
├── requirements.txt               # Python 依赖
├── setup_env.sh                   # 创建 conda 环境 qwen35 并安装依赖
├── run_train.sh                   # 单卡全量微调启动脚本
├── train_sft.py                   # HF Trainer 全量微调入口
├── serve_vllm.sh                  # vLLM OpenAI 兼容服务（端口 8000）
├── serve_sglang.sh                # SGLang OpenAI 兼容服务（端口 8000）
├── infer_test.py                  # 推理客户端测试（支持 --no-server 本地生成）
├── configs/
│   └── ds_zero2_offload.json      # DeepSpeed ZeRO-2 + offload 备选配置
├── src/
│   └── data_utils.py              # 数据加载 + 对话模板 SFT 预处理 + collator
└── data/
    ├── sample.jsonl               # 示例数据
    └── train.jsonl                # 你的训练数据（自行准备）
```

## 8. 常见问题（FAQ）

**Q1. 显存不足 / OOM 怎么办？**

按以下顺序逐步调整：

1. 减小 `--max_seq_len`（如 2048 → 1024）。
2. 确认 `gradient_checkpointing` 已开启。
3. 减小 `--per_device_train_batch_size`（如已是 1，可增大 `--gradient_accumulation_steps` 维持等效 batch）。
4. 改用 8-bit 优化器：将优化器设为 `paged_adamw_8bit`，大幅降低优化器状态显存。
5. 仍不够则启用 DeepSpeed offload（见第 5 节，`configs/ds_zero2_offload.json`）。

**Q2. 线性注意力 kernel 装不上（flash-linear-attention / causal-conv1d 编译失败）？**

把它们从 `requirements.txt` 中注释掉再安装即可。模型会自动**回退到纯 PyTorch 实现**，训练/推理功能不受影响，仅速度变慢。kernel 编译通常依赖匹配的 CUDA 工具链与 GCC 版本，可在环境就绪后再单独尝试安装。

**Q3. 报错不认识模型架构 / `model_type` 不支持（KeyError: 'qwen3.5' 之类）？**

这是 **`transformers` 版本过低**导致的——旧版本不认识 Qwen3.5 的混合架构（Gated DeltaNet + Gated Attention）。请升级到支持 Qwen3.5 的较新版本：

```bash
pip install -U transformers
```

如仍不支持，可安装 transformers 的最新开发版（从源码安装）。同理，vLLM / SGLang 也需使用支持 Qwen3.5 架构的版本。
