"""Eval harness: pass@1 / pass@k-with-verifier on signature-held-out splits."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from data.chat_template import extract_program
from data.config_loader import load_config
from infer.propose import sample_programs
from infer.verify import verify_program


def load_records(tier_a_path: Path, split: str) -> list[dict]:
    records = []
    with open(tier_a_path) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("split") == split:
                records.append(rec)
    return records


def order_bucket(order: int) -> str:
    if order <= 3:
        return "le3"
    if order <= 6:
        return "4to6"
    return "7plus"


def evaluate_record(record: dict, programs: list[str], cfg: dict) -> bool:
    """Pass iff any candidate exactly verifies against verify_terms (no signature match)."""
    verify_terms = record.get("verify_terms") or []
    surplus_min = int(cfg.get("surplus_min", 20))
    timeout = float(cfg.get("sandbox", {}).get("timeout_seconds", 10))

    for prog in programs:
        if not prog:
            continue
        ok, _, _ = verify_program(
            prog,
            verify_terms,
            recurrence_order=None,
            surplus_min=surplus_min,
            timeout_seconds=timeout,
        )
        if ok:
            return True
    return False


def _generate_programs(
    backend: str,
    model,
    tokenizer,
    terms,
    offset: int,
    *,
    greedy: bool,
    sample_k: int,
    temperatures: list[float],
    seed: int | None,
):
    if greedy:
        if backend == "mlx":
            from infer.backends.mlx import generate as gen_fn
        else:
            from infer.backends.cuda import generate as gen_fn

        completion = gen_fn(
            model,
            tokenizer,
            terms,
            offset,
            temp=0.0,
            seed=seed,
        )
        prog = extract_program(completion)
        return [prog] if prog else []

    return sample_programs(
        backend,
        model,
        tokenizer,
        terms,
        offset,
        k=sample_k,
        temperatures=temperatures,
        seed=seed,
    )


def _eval_subset(
    records: list[dict],
    backend: str,
    model,
    tokenizer,
    cfg: dict,
    *,
    greedy: bool,
    sample_k: int,
    seed: int | None,
) -> dict:
    truncation = int(cfg.get("truncation", 20))
    temperatures = list(cfg.get("temperatures", [0.2, 0.6, 0.9]))

    passed = 0
    by_order: dict[str, list[bool]] = defaultdict(list)
    by_time: dict[str, list[bool]] = defaultdict(list)
    noise_passed = 0
    noise_total = 0

    for rec in records:
        terms = (rec.get("terms_main") or [])[:truncation]
        offset = int(rec.get("offset") or 0)
        programs = _generate_programs(
            backend,
            model,
            tokenizer,
            terms,
            offset,
            greedy=greedy,
            sample_k=sample_k,
            temperatures=temperatures,
            seed=seed,
        )
        ok = evaluate_record(rec, programs, cfg)

        if rec.get("is_noise"):
            noise_total += 1
            noise_passed += int(ok)
            continue

        passed += int(ok)
        order = len(rec.get("signature") or [])
        by_order[order_bucket(order)].append(ok)
        tag = "post_cutoff" if rec.get("time_holdout") else "pre_cutoff"
        by_time[tag].append(ok)

    n_real = sum(1 for r in records if not r.get("is_noise"))
    rate = passed / n_real if n_real else 0.0

    def _rate(items: list[bool]) -> float | None:
        return sum(items) / len(items) if items else None

    return {
        "total": n_real,
        "passed": passed,
        "pass_rate": rate,
        "by_order": {k: _rate(v) for k, v in sorted(by_order.items())},
        "by_time_holdout": {k: _rate(v) for k, v in sorted(by_time.items())},
        "noise_total": noise_total,
        "noise_false_positives": noise_passed,
        "noise_fp_rate": noise_passed / noise_total if noise_total else None,
    }


def run_harness(
    tier_a_path: Path,
    backend: str,
    model_name: str,
    adapter_path: str | None,
    cfg: dict,
    *,
    split: str = "dev",
    limit: int | None = None,
    k: int | None = None,
    seed: int | None = None,
) -> dict:
    records = load_records(tier_a_path, split)
    if limit:
        records = records[:limit]

    sample_k = k or int(cfg.get("sample_k", 32))

    if backend == "mlx":
        from infer.backends import mlx as be
    else:
        from infer.backends import cuda as be

    model, tokenizer = be.load_model(model_name, adapter_path)

    pass1 = _eval_subset(
        records,
        backend,
        model,
        tokenizer,
        cfg,
        greedy=True,
        sample_k=1,
        seed=seed,
    )
    passk = _eval_subset(
        records,
        backend,
        model,
        tokenizer,
        cfg,
        greedy=False,
        sample_k=sample_k,
        seed=seed,
    )

    return {
        "backend": backend,
        "adapter": adapter_path,
        "split": split,
        "sample_k": sample_k,
        "seed": seed,
        "pass_at_1": pass1,
        "pass_at_k": passk,
    }


def compare_base_vs_lora(
    tier_a_path: Path,
    backend: str,
    model_name: str,
    adapter_path: str,
    cfg: dict,
    **kwargs,
) -> dict:
    base = run_harness(
        tier_a_path, backend, model_name, None, cfg, **kwargs
    )
    lora = run_harness(
        tier_a_path, backend, model_name, adapter_path, cfg, **kwargs
    )
    return {"base": base, "lora": lora}


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description="OEIS discovery eval harness")
    ap.add_argument("--backend", choices=["mlx", "cuda"], required=True)
    ap.add_argument("--model", default=cfg["mlx"]["model"])
    ap.add_argument("--adapter", default=None)
    ap.add_argument(
        "--tier-a",
        type=Path,
        default=Path("./storage/processed/tier_a.jsonl"),
    )
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=cfg.get("eval_seed", 42))
    ap.add_argument(
        "--compare-base",
        action="store_true",
        help="run base zero-shot and LoRA on identical set",
    )
    ap.add_argument("--greedy", action="store_true", help="pass@1 only (skip pass@k)")
    args = ap.parse_args()

    if args.compare_base:
        if not args.adapter:
            ap.error("--compare-base requires --adapter")
        result = compare_base_vs_lora(
            args.tier_a,
            args.backend,
            args.model,
            args.adapter,
            cfg,
            split=args.split,
            limit=args.limit,
            k=args.k,
            seed=args.seed,
        )
    elif args.greedy:
        records = load_records(args.tier_a, args.split)
        if args.limit:
            records = records[: args.limit]
        if args.backend == "mlx":
            from infer.backends import mlx as be
        else:
            from infer.backends import cuda as be
        model, tokenizer = be.load_model(args.model, args.adapter)
        result = _eval_subset(
            records,
            args.backend,
            model,
            tokenizer,
            cfg,
            greedy=True,
            sample_k=1,
            seed=args.seed,
        )
        result = {"pass_at_1": result, "split": args.split}
    else:
        result = run_harness(
            args.tier_a,
            args.backend,
            args.model,
            args.adapter,
            cfg,
            split=args.split,
            limit=args.limit,
            k=args.k,
            seed=args.seed,
        )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
