"""Load config/default.yaml from repo root."""
from __future__ import annotations

from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG = _REPO_ROOT / "config" / "default.yaml"


def repo_root() -> Path:
    return _REPO_ROOT


def load_config(path: Path | str | None = None) -> dict:
    cfg_path = Path(path) if path else _DEFAULT_CONFIG
    with open(cfg_path) as f:
        return yaml.safe_load(f)
