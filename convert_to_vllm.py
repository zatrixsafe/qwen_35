# -*- coding: utf-8 -*-
"""把【纯文本全量微调】的 checkpoint 转换成 vLLM 可服务的【完整多模态结构】checkpoint。

为什么需要这一步：
- Qwen3.5-0.8B 原始模型是多模态 (Qwen3_5ForConditionalGeneration，含 vision tower)。
- train_sft.py 用 AutoModelForCausalLM 只对语言模型 (Qwen3_5ForCausalLM) 做了全量微调，
  存出来的 checkpoint 是纯文本架构 (model_type=qwen3_5_text)。
- 但 vLLM 0.22 只注册了多模态架构 Qwen3_5ForConditionalGeneration，没有纯文本入口，
  直接 serve 纯文本 checkpoint 会报 "Expected Qwen3_5Config but found Qwen3_5TextConfig"。

做法：
- 加载原始完整多模态模型（保留 vision 权重）。
- 用微调好的语言模型权重 (key 前缀 model.language_model.*) 覆盖其 LM 部分。
- 保存为完整多模态 checkpoint，之后用 `vllm serve <out> --language-model-only` 服务。

用法：
    python convert_to_vllm.py \
        --ft_dir outputs/qwen3_5_0_8b_sft \
        --base Qwen/Qwen3.5-0.8B \
        --out_dir outputs/qwen3_5_0_8b_sft_vllm
"""

import argparse
import glob
import os

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer


def get_full_model_class():
    """拿到加载完整多模态模型的类。"""
    import transformers

    cls = getattr(transformers, "Qwen3_5ForConditionalGeneration", None)
    if cls is not None:
        return cls
    # 退路：用 AutoModelForImageTextToText
    from transformers import AutoModelForImageTextToText

    return AutoModelForImageTextToText


def load_ft_state_dict(ft_dir):
    """读取微调 checkpoint 的全部权重（支持单文件或分片 safetensors）。"""
    shards = sorted(glob.glob(os.path.join(ft_dir, "*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"{ft_dir} 下没有找到 .safetensors 权重文件")
    sd = {}
    for shard in shards:
        sd.update(load_file(shard))
    return sd


def main():
    p = argparse.ArgumentParser(description="纯文本 SFT checkpoint -> vLLM 可服务的完整结构")
    p.add_argument("--ft_dir", type=str, default="outputs/qwen3_5_0_8b_sft",
                   help="微调输出目录（纯文本 checkpoint）")
    p.add_argument("--base", type=str, default="Qwen/Qwen3.5-0.8B",
                   help="原始完整多模态模型（提供 vision 权重与多模态 config）")
    p.add_argument("--out_dir", type=str, default=None,
                   help="输出目录，默认 <ft_dir>_vllm")
    args = p.parse_args()

    out_dir = args.out_dir or (args.ft_dir.rstrip("/") + "_vllm")

    cls = get_full_model_class()
    print(f"[1/4] 加载原始完整模型: {args.base}")
    full = cls.from_pretrained(
        args.base, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cpu"
    )

    print(f"[2/4] 读取微调权重: {args.ft_dir}")
    ft_sd = load_ft_state_dict(args.ft_dir)

    full_sd = full.state_dict()
    matched, missing = 0, []
    for k, v in ft_sd.items():
        if k in full_sd and full_sd[k].shape == v.shape:
            full_sd[k] = v
            matched += 1
        else:
            missing.append(k)
    print(f"[3/4] 覆盖 LM 权重: 匹配 {matched}/{len(ft_sd)}；未匹配示例: {missing[:3]}")
    if matched == 0:
        raise RuntimeError("没有任何权重匹配，检查 ft_dir 与 base 是否对应同一模型。")

    full.load_state_dict(full_sd)
    os.makedirs(out_dir, exist_ok=True)
    full.save_pretrained(out_dir, safe_serialization=True)
    # tokenizer/chat_template 用微调目录的（与训练一致）
    AutoTokenizer.from_pretrained(args.ft_dir, trust_remote_code=True).save_pretrained(out_dir)
    # 多模态处理器配置：vLLM 用 --language-model-only 时不需要，但 SGLang 加载会要求。
    # 从原始 base 模型生成并保存 processor_config.json，让产物对两种后端都自包含。
    try:
        from transformers import AutoProcessor
        AutoProcessor.from_pretrained(args.base, trust_remote_code=True).save_pretrained(out_dir)
        print("      已保存 processor 配置（SGLang 需要）")
    except Exception as e:  # noqa: BLE001
        print(f"      [warn] 保存 processor 失败（vLLM 不影响；SGLang 需手动补）: {type(e).__name__}")
    print(f"[4/4] 已保存可服务 checkpoint 到: {out_dir}")
    print(f"      启动: MODEL_PATH={out_dir} bash serve_vllm.sh")


if __name__ == "__main__":
    main()
