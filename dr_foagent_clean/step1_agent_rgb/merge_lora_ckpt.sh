#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <lora_checkpoint_dir> <merged_output_dir>"
    exit 1
fi

ADAPTER_DIR="$1"
OUT_DIR="$2"

export MAX_PIXELS=1003520
export PATH="/root/autodl-tmp/envs/forgeryvcr/bin:/usr/local/cuda/bin:$PATH"

echo "=== Merging LoRA via official swift export ==="
echo "  adapters : ${ADAPTER_DIR}"
echo "  output   : ${OUT_DIR}"

rm -rf "${OUT_DIR}"
/root/autodl-tmp/envs/forgeryvcr/bin/swift export \
    --adapters "${ADAPTER_DIR}" \
    --merge_lora true \
    --output_dir "${OUT_DIR}"

echo "=== Verifying merged model files ==="
ls -la "${OUT_DIR}"
