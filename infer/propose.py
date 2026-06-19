"""Sample-k program generation with backend abstraction."""
from __future__ import annotations

import argparse
from typing import Optional

from data.chat_template import extract_program


def sample_programs(
    backend: str,
    model,
    tokenizer,
    terms,
    offset: int,
    *,
    k: int = 32,
    temperatures: list[float] | None = None,
    seed: Optional[int] = None,
) -> list[str]:
    if temperatures is None:
        temperatures = [0.2, 0.6, 0.9]

    per_temp = max(1, k // len(temperatures))
    programs: list[str] = []
    sample_seed = seed

    if backend == "mlx":
        from infer.backends import mlx as be
    elif backend == "cuda":
        from infer.backends import cuda as be
    else:
        raise ValueError(f"unknown backend: {backend}")

    for i, temp in enumerate(temperatures):
        for j in range(per_temp):
            s = None if sample_seed is None else sample_seed + i * 1000 + j
            completion = be.generate(
                model,
                tokenizer,
                terms,
                offset,
                temp=temp,
                seed=s,
            )
            prog = extract_program(completion)
            if prog:
                programs.append(prog)
    return programs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["mlx", "cuda"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--terms", required=True, help="comma-separated integers")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    terms = [t.strip() for t in args.terms.split(",")]

    if args.backend == "mlx":
        from infer.backends import mlx as be

        model, tokenizer = be.load_model(args.model, args.adapter)
    else:
        from infer.backends import cuda as be

        model, tokenizer = be.load_model(args.model, args.adapter)

    progs = sample_programs(
        args.backend,
        model,
        tokenizer,
        terms,
        args.offset,
        k=args.k,
        seed=args.seed,
    )
    for i, p in enumerate(progs):
        print(f"--- candidate {i} ---")
        print(p)


if __name__ == "__main__":
    main()
