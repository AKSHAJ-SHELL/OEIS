"""Export train/valid JSONL for MLX and Kaggle from tier_a.jsonl."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.chat_template import to_mlx_record
from data.config_loader import load_config


def load_tier_a(path: Path) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def truncate_terms(terms: list[str], n: int) -> list[str]:
    return terms[:n]


def export_jsonl(records: list[dict], split: str, truncation: int, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(out_path, "w") as f:
        for rec in records:
            if rec.get("split") != split:
                continue
            terms = truncate_terms(rec.get("terms_main") or [], truncation)
            offset = int(rec.get("offset") or 0)
            program = rec.get("program", "")
            row = to_mlx_record(terms, offset, program)
            f.write(json.dumps(row) + "\n")
            count += 1
    return count


def export_all(tier_a_path: Path, out_dir: Path, cfg: dict) -> None:
    records = load_tier_a(tier_a_path)
    truncation = int(cfg.get("truncation", 20))

    for split, mlx_name, kaggle_name in [
        ("train", "train.jsonl", "kaggle_train.jsonl"),
        ("dev", "valid.jsonl", "kaggle_valid.jsonl"),
    ]:
        n = export_jsonl(records, split, truncation, out_dir / mlx_name)
        print(f"{mlx_name}: {n} examples (split={split})")
        # Same messages content for Kaggle bundle
        if kaggle_name != mlx_name:
            (out_dir / kaggle_name).write_text((out_dir / mlx_name).read_text())

    import shutil

    dest = out_dir / "tier_a.jsonl"
    if tier_a_path.resolve() != dest.resolve():
        shutil.copy2(tier_a_path, dest)


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["export"])
    ap.add_argument(
        "--tier-a",
        type=Path,
        default=Path("./storage/processed/tier_a.jsonl"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./storage/processed"),
    )
    args = ap.parse_args()

    if args.command == "export":
        if not args.tier_a.exists():
            raise SystemExit(f"missing {args.tier_a}; run self_consistency build-tier-a first")
        export_all(args.tier_a, args.out_dir, cfg)


if __name__ == "__main__":
    main()
