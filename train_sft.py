# -*- coding: utf-8 -*-
"""Qwen3.5-0.8B 单卡 4090 全量 SFT 微调脚本。

使用 HuggingFace Trainer + TrainingArguments。
- 全量微调（所有参数可训，无 LoRA/PEFT）
- bf16 + gradient_checkpointing
- assistant-only loss masking（见 src/data_utils.py）
"""

import argparse
import os
import sys

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

# 让脚本无论从哪里运行都能找到 src 包
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from data_utils import (  # noqa: E402
    SFTDataCollator,
    build_supervised_example,
    load_sft_dataset,
)


def parse_args():
    p = argparse.ArgumentParser(description="Qwen3.5-0.8B 全量 SFT 微调")

    # 模型与数据
    p.add_argument("--model_name_or_path", type=str, default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--data_path", type=str, default="data/train.jsonl")
    p.add_argument("--output_dir", type=str, default="outputs/qwen3_5_0_8b_sft")

    # 训练超参
    p.add_argument("--num_train_epochs", type=float, default=3.0)
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=16)
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--lr_scheduler_type", type=str, default="cosine")
    p.add_argument("--max_seq_len", type=int, default=2048)

    # 日志与保存
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--save_steps", type=int, default=200)
    p.add_argument("--save_total_limit", type=int, default=3)
    p.add_argument("--report_to", type=str, default="tensorboard")

    # 性能与精度
    p.add_argument("--bf16", action="store_true", default=True,
                   help="使用 bf16（默认开启）")
    p.add_argument("--no_bf16", dest="bf16", action="store_false",
                   help="关闭 bf16")
    p.add_argument("--gradient_checkpointing", action="store_true", default=True,
                   help="开启梯度检查点（默认开启，省显存）")
    p.add_argument("--no_gradient_checkpointing", dest="gradient_checkpointing",
                   action="store_false", help="关闭梯度检查点")
    p.add_argument("--optim", type=str, default="adamw_torch",
                   help="优化器，如 adamw_torch / paged_adamw_8bit")
    p.add_argument("--seed", type=int, default=42)

    # DeepSpeed（可选）
    p.add_argument("--deepspeed", type=str, default=None,
                   help="DeepSpeed 配置 json 路径，如 configs/ds_zero2_offload.json")

    return p.parse_args()


def load_tokenizer_and_model(model_name_or_path: str):
    """加载 tokenizer 与模型。

    Qwen3.5 是混合架构(Gated DeltaNet + Gated Attention)，需要 trust_remote_code。
    attn_implementation 优先尝试 flash_attention_2，失败回退 sdpa。
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        use_fast=True,
    )
    # 没有 pad_token 时用 eos 兜底
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 优先 flash_attention_2，失败回退 sdpa
    model = None
    last_err = None
    for attn_impl in ("flash_attention_2", "sdpa"):
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name_or_path,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                attn_implementation=attn_impl,
            )
            print(f"[load] 成功使用 attn_implementation={attn_impl}")
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"[load] attn_implementation={attn_impl} 加载失败，尝试回退: {e}")
    if model is None:
        raise RuntimeError(f"模型加载失败: {last_err}")

    return tokenizer, model


def main():
    args = parse_args()
    set_seed(args.seed)

    tokenizer, model = load_tokenizer_and_model(args.model_name_or_path)

    # 开启梯度检查点时，必须关闭 use_cache，否则会冲突报警告/出错
    if args.gradient_checkpointing:
        model.config.use_cache = False
    else:
        model.config.use_cache = True

    # 加载并预处理数据集 -------------------------------------------------------
    raw_dataset = load_sft_dataset(args.data_path)

    def _map_fn(example):
        return build_supervised_example(
            example["messages"], tokenizer, args.max_seq_len
        )

    train_dataset = raw_dataset.map(
        _map_fn,
        remove_columns=raw_dataset.column_names,
        desc="tokenize & mask (assistant-only)",
    )

    data_collator = SFTDataCollator(tokenizer=tokenizer)

    # TrainingArguments -------------------------------------------------------
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lr_scheduler_type=args.lr_scheduler_type,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        # 关键：use_reentrant=False 与现代模型/混合架构兼容更好
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=args.optim,
        seed=args.seed,
        report_to=args.report_to,
        deepspeed=args.deepspeed,
        logging_first_step=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )

    # 开始训练 ----------------------------------------------------------------
    trainer.train()

    # 保存最终模型与 tokenizer
    trainer.save_model()
    tokenizer.save_pretrained(args.output_dir)
    print(f"[done] 模型已保存到 {args.output_dir}")


if __name__ == "__main__":
    main()
