"""Tests for build_tasks export."""
from __future__ import annotations

import json
from pathlib import Path

from data.build_tasks import export_all


def test_export_dual_jsonl(tmp_path):
    tier_a = tmp_path / "tier_a.jsonl"
    records = [
        {
            "a_num": "A000045",
            "offset": 0,
            "signature": [1, 1],
            "program": "def gen(N):\n    return []\n",
            "terms_main": ["0", "1", "1", "2", "3"],
            "verify_terms": ["0", "1", "1", "2", "3"] + [str(i) for i in range(4, 55)],
            "split": "train",
        },
        {
            "a_num": "A000129",
            "offset": 1,
            "signature": [2, 1],
            "program": "def gen(N):\n    return []\n",
            "terms_main": ["1", "2", "5"],
            "verify_terms": ["1", "2", "5"] + [str(i) for i in range(6, 55)],
            "split": "dev",
        },
    ]
    with open(tier_a, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    out_dir = tmp_path / "processed"
    export_all(tier_a, out_dir, {"truncation": 20})

    assert (out_dir / "train.jsonl").exists()
    assert (out_dir / "valid.jsonl").exists()
    assert (out_dir / "kaggle_train.jsonl").exists()
    assert (out_dir / "kaggle_valid.jsonl").exists()

    train_line = json.loads((out_dir / "train.jsonl").read_text().splitlines()[0])
    assert "messages" in train_line
    assert train_line["messages"][0]["role"] == "user"

    kaggle_train = (out_dir / "kaggle_train.jsonl").read_text()
    mlx_train = (out_dir / "train.jsonl").read_text()
    assert kaggle_train == mlx_train
