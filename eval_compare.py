# -*- coding: utf-8 -*-
"""对比 transformers 本地推理 与 vLLM 服务 在【相同输入、greedy 解码】下的输出差异。

为什么这样设计才严谨：
- 必须用 greedy(temperature=0)：采样模式下两边天然随机，无法比较。
- 两边喂【完全相同的 token ids】：把 transformers 渲染好的 input_ids 直接传给 vLLM 的
  /v1/completions（prompt 支持传 token id 列表），从而排除 chat 模板 / 特殊 token 差异，
  只比较模型前向本身。
- 预期：因 vLLM 用不同 kernel(GDN Triton/fused) 且 bf16 数值路径不同，logits 会有微小差异，
  greedy 可能在某个 token 后开始分叉。报告"最长公共前缀 token 数"比"是否完全相等"更有信息量。

用法：
    conda activate qwen35
    python eval_compare.py \
        --hf_model outputs/smoke_test \
        --base_url http://localhost:8000/v1 \
        --served_model qwen3.5-0.8b-sft \
        --max_new_tokens 64
"""

import argparse
import json
import urllib.request

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_PROMPTS = [
    "你好，请简单介绍一下你自己",
    "用一句话说明什么是机器学习",
    "Translate to English: 今天天气很好。",
    "1+1等于几？只回答数字。",
    "列出三种常见的编程语言。",
    "Write a Python function that returns the square of a number.",
    "请用中文写一首关于春天的两句诗。",
    "What is the capital of France?",
    "解释一下什么是过拟合(overfitting)。",
    "把这句话改写得更正式：这个东西还挺好用的。",
    "Give me three tips for learning a new language.",
    "简述牛顿第一定律。",
]


def encode_chat(tokenizer, user_text):
    """渲染单轮对话并返回 input_ids(list[int])，与训练/服务保持一致。"""
    messages = [{"role": "user", "content": user_text}]
    out = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True
    )
    if hasattr(out, "keys") and "input_ids" in out:  # BatchEncoding
        out = out["input_ids"]
    if len(out) and isinstance(out[0], list):
        out = out[0]
    return [int(x) for x in out]


def hf_generate(model, tokenizer, input_ids, max_new_tokens):
    """transformers 本地 greedy 生成，返回新生成的 token id 列表。"""
    ids = torch.tensor([input_ids], dtype=torch.long, device=model.device)
    attn = torch.ones_like(ids)
    with torch.no_grad():
        out = model.generate(
            input_ids=ids,
            attention_mask=attn,
            do_sample=False,            # greedy
            num_beams=1,
            temperature=None,
            top_p=None,
            top_k=None,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    return out[0][len(input_ids):].tolist()


def vllm_generate(base_url, served_model, input_ids, max_new_tokens):
    """调用 vLLM /v1/completions，prompt 直接传 token ids，greedy，返回新生成 token id 列表。"""
    url = base_url.rstrip("/") + "/completions"
    body = {
        "model": served_model,
        "prompt": input_ids,          # 直接传 token id 列表，保证输入完全一致
        "temperature": 0.0,           # greedy
        "max_tokens": max_new_tokens,
        "logprobs": 0,                # 触发返回 token 信息
    }
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        resp = json.load(r)
    choice = resp["choices"][0]
    # 优先用 logprobs 里的 token id 序列；没有就回退到文本(后续再编码)
    tokens = choice.get("logprobs", {}).get("tokens") if choice.get("logprobs") else None
    return choice["text"], tokens


def common_prefix_len(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main():
    p = argparse.ArgumentParser(description="对比 transformers vs vLLM 输出差异(greedy)")
    p.add_argument("--hf_model", default="outputs/smoke_test",
                   help="transformers 本地加载的微调 checkpoint(纯文本)")
    p.add_argument("--base_url", default="http://localhost:8000/v1")
    p.add_argument("--served_model", default="qwen3.5-0.8b-sft")
    p.add_argument("--max_new_tokens", type=int, default=64)
    args = p.parse_args()

    print(f"[加载] transformers 模型: {args.hf_model}")
    tok = AutoTokenizer.from_pretrained(args.hf_model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.hf_model, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda",
    ).eval()

    def first_char_diff(a, b):
        """返回首个不同字符的位置；完全相同返回 -1。"""
        m = min(len(a), len(b))
        for i in range(m):
            if a[i] != b[i]:
                return i
        return -1 if len(a) == len(b) else m

    n_text_eq = 0       # strip 后文本完全相同
    n_char_prefix = 0   # 公共字符前缀总长
    n_char_total = 0
    rows = []
    for prompt in DEFAULT_PROMPTS:
        ids = encode_chat(tok, prompt)
        hf_ids = hf_generate(model, tok, ids, args.max_new_tokens)
        vllm_text, _ = vllm_generate(args.base_url, args.served_model, ids, args.max_new_tokens)
        hf_text = tok.decode(hf_ids, skip_special_tokens=True)

        # 以【文本】为准比较（strip 掉首尾空白/换行，排除 EOS/换行收尾差异）
        h, v = hf_text.strip(), vllm_text.strip()
        text_eq = (h == v)
        diff_at = first_char_diff(h, v)               # -1 表示完全相同
        cprefix = len(h) if diff_at == -1 else diff_at
        n_text_eq += int(text_eq)
        n_char_prefix += cprefix
        n_char_total += max(len(h), len(v), 1)
        rows.append((prompt, h, v, text_eq, diff_at, len(h), len(v)))

    print("\n" + "=" * 80)
    for prompt, h, v, text_eq, diff_at, lh, lv in rows:
        print(f"\n[Prompt] {prompt}")
        print(f"  HF  : {h!r}")
        print(f"  vLLM: {v!r}")
        tag = "✅ 文本完全一致" if text_eq else f"⚠ 首个差异在第 {diff_at} 字符 (HF {lh}字/vLLM {lv}字)"
        print(f"  → {tag}")
    print("\n" + "=" * 80)
    pct = 100.0 * n_char_prefix / n_char_total
    print(f"汇总(greedy, 相同输入 token):")
    print(f"  - 文本完全一致(strip 后): {n_text_eq}/{len(rows)}")
    print(f"  - 字符级公共前缀占比      : {pct:.2f}%  ({n_char_prefix}/{n_char_total} 字符)")
    print("说明: 比较【生成文本】而非重编码后的 token(文本→token 不可逆, 会假性不一致)。"
          "HF 末尾常多一个换行/EOS, 已 strip 排除。")


if __name__ == "__main__":
    main()
