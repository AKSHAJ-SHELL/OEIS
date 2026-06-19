#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
python -m data.rec_index crawl
python -m data.mirror fetch-bulk
python -m data.mirror fetch-candidates
python -m data.mirror stats
