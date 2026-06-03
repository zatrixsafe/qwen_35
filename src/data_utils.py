# -*- coding: utf-8 -*-
"""SFT 数据加载与处理工具。

主要功能：
1. load_sft_dataset       : 加载本地 jsonl/json 或 HF dataset，统一成含 `messages` 列的数据集
2. build_supervised_example: 用增量前缀法做 assistant-only loss masking
3. SFTDataCollator        : batch 内动态 padding（labels 用 -100，attention_mask 用 0）
"""

import os
from dataclasses import dataclass
from typing import Any, Dict, List

import torch
from datasets import Dataset, load_dataset


# ---------------------------------------------------------------------------
# 1. 数据集加载
# ---------------------------------------------------------------------------
def _alpaca_to_messages(example: Dict[str, Any]) -> Dict[str, Any]:
    """把 alpaca 风格 {instruction, input, output} 转成 messages 格式。"""
    instruction = (example.get("instruction") or "").strip()
    inp = (example.get("input") or "").strip()
    output = (example.get("output") or "").strip()

    # instruction + input 拼成 user 内容
    if inp:
        user_content = f"{instruction}\n\n{inp}"
    else:
        user_content = instruction

    messages = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": output},
    ]
    return {"messages": messages}


def _normalize_to_messages(dataset: Dataset) -> Dataset:
    """把任意数据集统一成只含 `messages` 列。

    - 已有 `messages` 列：原样保留（只保留该列）
    - 含 alpaca 字段(instruction/output)：自动转换
    """
    column_names = dataset.column_names

    if "messages" in column_names:
        # 已经是 messages 格式，去掉其它列，避免 collator 报错
        remove = [c for c in column_names if c != "messages"]
        if remove:
            dataset = dataset.remove_columns(remove)
        return dataset

    if "instruction" in column_names and "output" in column_names:
        dataset = dataset.map(
            _alpaca_to_messages,
            remove_columns=column_names,
            desc="convert alpaca -> messages",
        )
        return dataset

    raise ValueError(
        "数据集无法识别：需要包含 `messages` 列，或 alpaca 风格的 "
        "`instruction`/`output` 字段。实际列为: %s" % column_names
    )


def load_sft_dataset(path_or_name: str) -> Dataset:
    """加载 SFT 数据集，返回含 `messages` 列的 datasets.Dataset。

    支持：
      - 本地 .jsonl / .json 文件
      - HuggingFace Hub 上的 dataset 名（如 "tatsu-lab/alpaca"）
    """
    # 本地文件：按扩展名用 datasets 的 json loader
    if os.path.isfile(path_or_name):
        ext = os.path.splitext(path_or_name)[1].lower()
        if ext in (".jsonl", ".json"):
            # datasets 的 "json" loader 同时支持 jsonl 和 json
            ds = load_dataset("json", data_files=path_or_name, split="train")
        else:
            raise ValueError("不支持的本地文件类型: %s（仅支持 .jsonl/.json）" % ext)
    else:
        # 当作 HF dataset 名加载
        ds = load_dataset(path_or_name, split="train")

    return _normalize_to_messages(ds)


# ---------------------------------------------------------------------------
# 2. 监督样本构建（assistant-only mask，增量前缀法）
# ---------------------------------------------------------------------------
IGNORE_INDEX = -100


def build_supervised_example(
    messages: List[Dict[str, str]],
    tokenizer,
    max_len: int,
) -> Dict[str, List[int]]:
    """把一条对话渲染成训练样本，只对 assistant 回复计 loss。

    增量前缀法：对每个 assistant 消息 index i
      start = len(apply_chat_template(messages[:i],   add_generation_prompt=True))
      end   = len(apply_chat_template(messages[:i+1], add_generation_prompt=False))
    把 labels[start:end] 填回真实 token，其余位置设为 -100。
    """
    # 兼容不同 transformers 版本：apply_chat_template(tokenize=True) 在 5.x 返回
    # BatchEncoding(dict-like)，旧版返回 List[int]。统一取出 List[int]。
    def _encode(msgs, add_generation_prompt):
        out = tokenizer.apply_chat_template(
            msgs,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
        )
        # 注意：transformers 5.x 的 BatchEncoding 继承自 UserDict，并不是 dict 子类，
        # 故不能用 isinstance(out, dict) 判断；用 keys/包含性判断更稳妥。
        if hasattr(out, "keys") and "input_ids" in out:
            out = out["input_ids"]
        # 单条对话时极少出现嵌套 [[...]]，做一次拍平保护
        if len(out) and isinstance(out[0], list):
            out = out[0]
        return [int(x) for x in out]

    # 完整对话的 token ids（作为 input_ids 与 labels 的来源）
    input_ids = _encode(messages, add_generation_prompt=False)

    # 全部初始化为 IGNORE_INDEX，后面把 assistant 段填回去
    labels = [IGNORE_INDEX] * len(input_ids)

    found_assistant = False
    for i, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue

        # 前缀：到第 i 条之前 + 生成提示符（assistant 回复的起点）
        if i == 0:
            # 极少见：首条就是 assistant，则起点为 0
            start = 0
        else:
            prefix_ids = _encode(messages[:i], add_generation_prompt=True)
            start = len(prefix_ids)

        # 到第 i 条结束（含 assistant 内容及其结束标记）
        full_ids = _encode(messages[: i + 1], add_generation_prompt=False)
        end = len(full_ids)

        # 边界保护：不超过 input_ids 长度
        start = max(0, min(start, len(input_ids)))
        end = max(start, min(end, len(input_ids)))

        # 把 assistant 段的 label 填回真实 token
        for pos in range(start, end):
            labels[pos] = input_ids[pos]
        found_assistant = True

    # 至少保证有一个 assistant 段被监督；否则退化为对最后一段计 loss，
    # 防止整条样本全是 -100 导致 loss 为 NaN。
    if not found_assistant:
        labels = list(input_ids)

    # 截断到 max_len
    input_ids = input_ids[:max_len]
    labels = labels[:max_len]
    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


# ---------------------------------------------------------------------------
# 3. 动态 padding collator
# ---------------------------------------------------------------------------
@dataclass
class SFTDataCollator:
    """按 batch 内最长序列做动态 padding。

    input_ids      -> pad_token_id（无则用 eos_token_id）
    labels         -> -100
    attention_mask -> 0
    """

    tokenizer: Any

    def __post_init__(self):
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        if pad_id is None:
            raise ValueError("tokenizer 既没有 pad_token_id 也没有 eos_token_id")
        self.pad_token_id = pad_id

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)

        batch_input_ids = []
        batch_labels = []
        batch_attention = []

        for f in features:
            ids = f["input_ids"]
            labels = f["labels"]
            attn = f["attention_mask"]
            pad_n = max_len - len(ids)

            # 右侧 padding
            batch_input_ids.append(ids + [self.pad_token_id] * pad_n)
            batch_labels.append(labels + [IGNORE_INDEX] * pad_n)
            batch_attention.append(attn + [0] * pad_n)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention, dtype=torch.long),
        }
