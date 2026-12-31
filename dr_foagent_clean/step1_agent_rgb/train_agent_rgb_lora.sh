#!/usr/bin/env bash
set -euo pipefail

export MAX_PIXELS=1003520
export PATH="/root/autodl-tmp/envs/forgeryvcr/bin:/usr/local/cuda/bin:$PATH"

PY=/root/autodl-tmp/envs/forgeryvcr/bin/python
SFT_PY=/root/autodl-tmp/ForgeryVCR/ms-swift/swift/cli/sft.py
ROOT=/root/autodl-tmp/dr_foagent_clean/step1_agent_rgb

SMOKE="${1:-}"
EXTRA_ARGS=()
DATA_DIR="${DATA_DIR:-${ROOT}/sft_data}"
OUT_DIR="${OUT_DIR:-${ROOT}/ckpt_lora}"
LR="${LR:-1.5e-5}"

if [[ "${SMOKE}" == "--smoke" ]]; then
    echo "=== Running 10-step LoRA SFT Smoke Test (DATA_DIR=${DATA_DIR}, LR=${LR}) ==="
    OUT_DIR="${OUT_DIR}_smoke"
    rm -rf "${OUT_DIR}"
    EXTRA_ARGS=(--max_steps 10 --eval_steps 10 --save_steps 10 --save_only_model true --logging_steps 2)
else
    echo "=== Running Full 1-Epoch Agent-RGB Single-Turn LoRA SFT (DATA_DIR=${DATA_DIR}, OUT_DIR=${OUT_DIR}, LR=${LR}) ==="
    EXTRA_ARGS=(--num_train_epochs 1 --eval_steps 100 --save_steps 50 --save_only_model true --save_total_limit 14 --logging_steps 20)
fi

"${PY}" "${SFT_PY}" \
  --model /root/autodl-tmp/ForgeryVCR/weights/ForgeryVCR/GRPO \
  --model_type qwen3_vl \
  --train_type lora \
  --dataset "${DATA_DIR}/train_sft.jsonl" \
  --val_dataset "${DATA_DIR}/val_sft.jsonl" \
  --system 'You are a helpful assistant in natural image tampering detection.' \
  --torch_dtype bfloat16 \
  --attn_impl sdpa \
  --per_device_train_batch_size 2 \
  --per_device_eval_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --learning_rate "${LR}" \
  --adam_beta1 0.9 \
  --adam_beta2 0.95 \
  --weight_decay 0.1 \
  --lora_rank 16 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --freeze_vit true \
  --freeze_aligner true \
  --freeze_llm false \
  --gradient_checkpointing true \
  --max_length 1536 \
  --warmup_ratio 0.05 \
  --output_dir "${OUT_DIR}" \
  --seed 42 \
  "${EXTRA_ARGS[@]}"

if [[ "${SMOKE}" == "--smoke" ]]; then
    echo "=== Smoke test passed! Cleaning up ${OUT_DIR} ==="
    rm -rf "${OUT_DIR}"
fi
