#!/usr/bin/env bash
# Phase 4 only: convert 7B to 4-bit MLX weights for local inference.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="${1:-./storage/checkpoints/qwen2.5-math-7b-4bit}"
python -m mlx_lm.convert --hf-path Qwen/Qwen2.5-Math-7B-Instruct -q --q-bits 4 --mlx-path "$OUT"
echo "Converted to $OUT"
