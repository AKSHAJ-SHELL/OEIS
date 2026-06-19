#!/usr/bin/env bash
# Local MLX LoRA fine-tune: Qwen2.5-Math-1.5B-Instruct.
# Completion-only loss (--mask-prompt) + module/scale parity (config/mlx_lora.yaml).
#
# Data dir MUST contain files named exactly train.jsonl and valid.jsonl
# (mlx-lm requirement) in {"messages": [...]} chat format.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DATA_DIR="${DATA_DIR:-./storage/processed}"
ADAPTER_DIR="${ADAPTER_DIR:-./storage/checkpoints/mlx}"
LORA_CFG="${LORA_CFG:-config/mlx_lora.yaml}"
MODEL="${MODEL:-Qwen/Qwen2.5-Math-1.5B-Instruct}"
EPOCHS="${EPOCHS:-1.0}"
BATCH="${BATCH:-4}"

if [[ ! -f "${DATA_DIR}/train.jsonl" ]]; then
  echo "ERROR: ${DATA_DIR}/train.jsonl not found. mlx-lm needs train.jsonl + valid.jsonl by exact name." >&2
  exit 1
fi

# iters = ceil(epochs * N / batch)  -- kills the under-training footgun (no hardcoded 15000).
N=$(wc -l < "${DATA_DIR}/train.jsonl" | tr -d ' ')
ITERS=$(python3 -c "import math; print(math.ceil(${EPOCHS}*${N}/${BATCH}))")
echo "train=${N}  epochs=${EPOCHS}  batch=${BATCH}  -> iters=${ITERS}"

mkdir -p "${ADAPTER_DIR}"

# --mask-prompt and --num-layers are explicit on the CLI (load-bearing, known-good flags).
# lora_parameters (scale 2.0, 7 modules, rank 16) come from -c; CLI overrides config on conflict.
# Note: recent mlx-lm uses --num-layers (older builds: --lora-layers). Verify once at setup.
python -m mlx_lm.lora \
  --model "${MODEL}" \
  --train \
  --data "${DATA_DIR}" \
  --adapter-path "${ADAPTER_DIR}" \
  --mask-prompt \
  --num-layers -1 \
  --batch-size "${BATCH}" \
  --iters "${ITERS}" \
  --learning-rate 1e-4 \
  --max-seq-length 1024 \
  --grad-checkpoint \
  -c "${LORA_CFG}"

echo "Adapter written to ${ADAPTER_DIR}"
echo "Sanity check: grep the run log for 'Trainable' to confirm 7 modules x all layers got adapters."
