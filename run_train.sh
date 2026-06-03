#!/usr/bin/env bash
# 单卡(4090) 启动 Qwen3.5-0.8B 全量 SFT 微调
set -e

CUDA_VISIBLE_DEVICES=0 python train_sft.py \
  --model_name_or_path Qwen/Qwen3.5-0.8B \
  --data_path data/train.jsonl \
  --output_dir outputs/qwen3_5_0_8b_sft \
  --num_train_epochs 3 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 1e-5 \
  --warmup_ratio 0.03 \
  --weight_decay 0.0 \
  --lr_scheduler_type cosine \
  --max_seq_len 2048 \
  --logging_steps 10 \
  --save_steps 200 \
  --save_total_limit 3 \
  --optim adamw_torch \
  --bf16 \
  --gradient_checkpointing \
  --seed 42 \
  --report_to tensorboard

# ----------------------------------------------------------------------------
# 切换到 DeepSpeed（以后跑更大模型 / 显存吃紧时）：
#   1) 把上面 `python train_sft.py` 改为 `deepspeed train_sft.py`
#      （或保持 python 也可，Trainer 会读取 --deepspeed 配置）
#   2) 追加参数： --deepspeed configs/ds_zero2_offload.json
# 例如：
#   CUDA_VISIBLE_DEVICES=0 deepspeed train_sft.py \
#     ...上面同样的参数... \
#     --deepspeed configs/ds_zero2_offload.json
# ----------------------------------------------------------------------------
