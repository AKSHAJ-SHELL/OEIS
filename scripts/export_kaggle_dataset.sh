#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="${1:-./storage/kaggle_dataset}"
mkdir -p "$OUT"
cp storage/processed/tier_a.jsonl "$OUT/"
cp storage/processed/kaggle_train.jsonl "$OUT/"
cp storage/processed/kaggle_valid.jsonl "$OUT/"
cp kaggle/dataset-metadata.json "$OUT/" 2>/dev/null || true
echo "Kaggle dataset bundle ready at $OUT"
echo "Upload with: kaggle datasets create -p $OUT"
