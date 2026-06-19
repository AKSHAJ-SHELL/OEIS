#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
bash model/train_mlx.sh
python -m eval.harness --backend mlx --adapter ./storage/checkpoints/mlx --seed 42
