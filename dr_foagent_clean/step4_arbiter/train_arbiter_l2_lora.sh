#!/usr/bin/env bash
# Step 4C: Lightweight 24GB LoRA SFT for clean vanilla Qwen3-VL-4B-Instruct Agent-Arbiter
# Locked primary tier: 832x832 x 3 (verified 14.86 GiB peak VRAM, 2,028 visual tokens, 0 truncation).
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
CANVAS="${CANVAS:-832}"
if [ "$CANVAS" = "832" ]; then
  export MAX_PIXELS=1003520
  MAX_LEN=2560
else
  export MAX_PIXELS=262144
  MAX_LEN=1280
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="/root/autodl-tmp/envs/forgeryvcr/bin:${PATH}"

MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/dr_foagent_clean/models/Qwen3-VL-4B-Instruct}"
DATA_DIR="${DATA_DIR:-/root/autodl-tmp/dr_foagent_clean/step4_arbiter/l2_sft_data_${CANVAS}}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/dr_foagent_clean/step4_arbiter/ckpt_l2_lora_${CANVAS}}"
LR="${LR:-1e-5}"
EPOCHS="${EPOCHS:-1}"
SAVE_STEPS="${SAVE_STEPS:-25}"
EVAL_STEPS="${EVAL_STEPS:-25}"

echo "[L2 Arbiter Train] MODEL=$MODEL_PATH CANVAS=${CANVAS}x3 MAX_PIXELS=$MAX_PIXELS MAX_LEN=$MAX_LEN LR=$LR EPOCHS=$EPOCHS"
echo "[L2 Arbiter Train] DATA_DIR=$DATA_DIR OUT_DIR=$OUT_DIR"

swift sft \
  --model "$MODEL_PATH" \
  --train_type lora \
  --dataset "${DATA_DIR}/train_l2.jsonl" \
  --val_dataset "${DATA_DIR}/val_l2.jsonl" \
  --torch_dtype bfloat16 \
  --attn_impl sdpa \
  --num_train_epochs "$EPOCHS" \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate "$LR" \
  --warmup_ratio 0.05 \
  --adam_beta1 0.9 \
  --adam_beta2 0.95 \
  --weight_decay 0.1 \
  --lora_rank 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --target_modules all-linear \
  --freeze_vit true \
  --freeze_aligner true \
  --freeze_llm false \
  --gradient_checkpointing true \
  --max_length "$MAX_LEN" \
  --eval_steps "$EVAL_STEPS" \
  --save_steps "$SAVE_STEPS" \
  --save_only_model true \
  --save_total_limit 12 \
  --logging_steps 5 \
  --output_dir "$OUT_DIR" \
  --seed 42
