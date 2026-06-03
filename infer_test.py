#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Qwen3.5-0.8B SFT 推理测试脚本。

两种模式：
1. 默认（连服务）：通过 openai 客户端访问本地 vLLM / SGLang 起的 OpenAI 兼容服务，
   发一条 chat.completions 请求并流式打印输出。
2. --no-server：不连服务，直接用 transformers 本地加载微调输出目录做一次生成，
   方便在没起服务时快速验证微调效果。

官方推荐采样参数（Qwen3.5-2B，0.8B 同类即可）：
    temperature=1.0, top_p=1.0, top_k=20, presence_penalty=2.0
模型默认为非思考 (non-thinking) 模式。
"""

import argparse

# 微调产物目录（--no-server 模式本地加载用）。
LOCAL_MODEL_PATH = "outputs/qwen3_5_0_8b_sft"

# 官方推荐采样参数。
TEMPERATURE = 1.0
TOP_P = 1.0
TOP_K = 20
PRESENCE_PENALTY = 2.0
MAX_TOKENS = 512


def run_with_server(base_url: str, model: str, prompt: str) -> None:
    """连接 OpenAI 兼容服务，发送 chat.completions 请求并流式打印。"""
    from openai import OpenAI

    # api_key 任意填，本地服务不校验。
    client = OpenAI(base_url=base_url, api_key="EMPTY")

    # 发起流式 chat.completions 请求，使用官方推荐采样参数。
    # 注意：top_k 不是 OpenAI 标准字段，通过 extra_body 透传给 vLLM / SGLang。
    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=TEMPERATURE,
        top_p=TOP_P,
        presence_penalty=PRESENCE_PENALTY,
        max_tokens=MAX_TOKENS,
        stream=True,
        extra_body={"top_k": TOP_K},
    )

    # 逐块打印增量内容。
    print(f"[Prompt] {prompt}\n[Response] ", end="", flush=True)
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta and delta.content:
            print(delta.content, end="", flush=True)
    print()  # 收尾换行


def run_no_server(prompt: str, model_path: str = LOCAL_MODEL_PATH) -> None:
    """不连服务，直接用 transformers 本地加载模型做一次生成。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[本地加载] {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    # 用 chat template 构造输入（默认非思考模式）。
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    # 用官方推荐采样参数做一次生成。
    output_ids = model.generate(
        **inputs,
        do_sample=True,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        top_k=TOP_K,
        max_new_tokens=MAX_TOKENS,
    )

    # 只取新生成的部分并解码。
    generated = output_ids[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated, skip_special_tokens=True)
    print(f"[Prompt] {prompt}\n[Response] {response}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qwen3.5-0.8B SFT 推理测试脚本"
    )
    parser.add_argument(
        "--base_url",
        default="http://localhost:8000/v1",
        help="OpenAI 兼容服务地址（默认 http://localhost:8000/v1）",
    )
    parser.add_argument(
        "--model",
        default="qwen3.5-0.8b-sft",
        help="模型名（与服务 --served-model-name 一致）",
    )
    parser.add_argument(
        "--prompt",
        default="你好，请简单介绍一下你自己。",
        help="测试用的提示词",
    )
    parser.add_argument(
        "--no-server",
        action="store_true",
        help="不连服务，直接用 transformers 本地加载模型做一次生成",
    )
    args = parser.parse_args()

    if args.no_server:
        # --no-server 模式下，--model 当作本地权重目录；未显式指定时回退默认产物目录。
        local_path = args.model if args.model != parser.get_default("model") else LOCAL_MODEL_PATH
        run_no_server(args.prompt, local_path)
    else:
        run_with_server(args.base_url, args.model, args.prompt)


if __name__ == "__main__":
    main()
