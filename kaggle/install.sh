#!/usr/bin/env bash
# Unsloth Kaggle install — do NOT reinstall torch.
# Update versions from https://github.com/unslothai/unsloth Kaggle notebook snippet.
set -euo pipefail
pip install --no-deps "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install datasets peft accelerate bitsandbytes pyyaml --upgrade
