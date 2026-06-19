"""Surplus-gated self-consistency checks; build tier_a.jsonl."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from data.compile_recurrence import compile_program_source, recurrence_order
from data.config_loader import load_config
from data.mirror import connect, fetch_bfile, iter_candidates_with_signature
from data.splits import (
    cap_split_by_signature,
    make_noise_records,
    make_splits,
    split_stats,
)
from infer.sandbox import run_program_gen
from infer.verify import count_matching_terms, compute_surplus


def _reference_terms(seq: dict, conn, cfg) -> list[str]:
    bfile = seq.get("bfile_terms")
    if bfile:
        return [str(t) for t in bfile]
    main = seq.get("terms_main") or []
    return [str(t) for t in main]


def _ensure_bfile(seq: dict, conn, cfg) -> list[str]:
    terms = _reference_terms(seq, conn, cfg)
    mirror_cfg = cfg.get("mirror", {})
    k = recurrence_order(seq["recurrence_signature"])
    surplus_cfg = cfg.get("surplus_min", 20)
    if len(terms) - k < surplus_cfg + 5:
        fetched = fetch_bfile(
            conn,
            seq["a_num"],
            mirror_cfg.get("user_agent", "oeis-discover-research/0.1"),
            Path(mirror_cfg.get("cache_dir", "./storage/cache")),
        )
        if fetched:
            seq["bfile_terms"] = fetched
            terms = [str(t) for t in fetched]
    return terms


def select_verify_terms(terms: list[str], cfg: dict) -> list[str]:
    vt_cfg = cfg.get("verify_terms", {})
    min_terms = int(vt_cfg.get("min_terms", 50))
    max_digits = int(vt_cfg.get("max_total_digits", 50000))
    truncation = int(cfg.get("truncation", 20))
    min_terms = max(min_terms, truncation + 1)

    selected: list[str] = []
    digit_count = 0
    for t in terms:
        selected.append(t)
        digit_count += len(t.lstrip("-"))
        if len(selected) >= min_terms and digit_count >= max_digits * 0.25:
            if digit_count >= max_digits:
                break
        if digit_count >= max_digits:
            break
    if len(selected) < min_terms:
        for t in terms[len(selected) :]:
            selected.append(t)
            digit_count += len(t.lstrip("-"))
            if len(selected) >= min_terms:
                break
            if digit_count >= max_digits:
                break
    return selected


def _enforce_shown_subset(record: dict, cfg: dict) -> bool:
    """shown terms (truncation prefix) must be strict subset of verify_terms."""
    truncation = int(cfg.get("truncation", 20))
    terms_main = record.get("terms_main") or []
    verify = record.get("verify_terms") or []
    shown = terms_main[:truncation]
    if len(verify) <= len(shown):
        return False
    if verify[: len(shown)] != shown:
        return False
    record["shown_len"] = len(shown)
    return True


def check_record(seq: dict, conn, cfg) -> dict | None:
    sig = seq["recurrence_signature"]
    if not sig:
        return None
    terms_main = [str(t) for t in (seq.get("terms_main") or [])]
    if len(terms_main) < len(sig):
        return None

    ref_terms = _ensure_bfile(seq, conn, cfg)
    program = compile_program_source(sig, [int(t) for t in terms_main])
    try:
        generated = run_program_gen(program, len(ref_terms))
    except Exception:
        return None

    ref_ints = [int(t) for t in ref_terms]
    match_count = count_matching_terms(generated, ref_ints)
    order = recurrence_order(sig)
    surplus = compute_surplus(match_count, order)
    if surplus < cfg.get("surplus_min", 20):
        return None

    verify_terms = select_verify_terms(ref_terms, cfg)
    record = {
        "a_num": seq["a_num"],
        "offset": seq.get("offset") or 0,
        "signature": sig,
        "program": program,
        "terms_main": terms_main,
        "verify_terms": verify_terms,
        "surplus": surplus,
        "created": seq.get("created"),
    }
    if not _enforce_shown_subset(record, cfg):
        return None
    return record


def build_tier_a(output: Path, cfg: dict) -> int:
    mirror_cfg = cfg.get("mirror", {})
    split_cfg = cfg.get("splits", {})
    db_path = Path(mirror_cfg.get("db_path", "./storage/mirror/oeis.db"))
    conn = connect(db_path)
    sequences = iter_candidates_with_signature(conn)

    raw_records: list[dict] = []
    for seq in tqdm(sequences, desc="tier-a check"):
        rec = check_record(seq, conn, cfg)
        if rec:
            raw_records.append(rec)
    conn.close()

    records = make_splits(
        raw_records,
        dev_frac=float(split_cfg.get("dev_frac", 0.05)),
        test_frac=float(split_cfg.get("test_frac", 0.05)),
        seed=int(split_cfg.get("seed", 42)),
        date_cutoff=cfg.get("date_cutoff", "2025-01-01"),
        max_per_sig=int(split_cfg.get("max_per_sig", 50)),
    )

    max_dev = split_cfg.get("max_dev_records")
    max_test = split_cfg.get("max_test_records")
    if max_dev:
        records = cap_split_by_signature(
            records, "dev", int(max_dev), seed=int(split_cfg.get("seed", 42))
        )
    if max_test:
        records = cap_split_by_signature(
            records, "test", int(max_test), seed=int(split_cfg.get("seed", 42))
        )

    noise_n = int(split_cfg.get("noise_negative_count", 0))
    if noise_n > 0:
        noise = make_noise_records(
            noise_n,
            cfg,
            seed=int(split_cfg.get("seed", 42)),
            split=str(split_cfg.get("noise_split", "test")),
        )
        records.extend(noise)

    stats = split_stats(records)
    print(f"split stats: {stats}")
    if stats["signature_leakage"] != 0:
        raise RuntimeError("signature leakage across splits — bug in make_splits")

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    print(f"wrote {len(records)} records to {output}")
    return len(records)


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build-tier-a"])
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("./storage/processed/tier_a.jsonl"),
    )
    args = ap.parse_args()

    if args.command == "build-tier-a":
        build_tier_a(args.output, cfg)


if __name__ == "__main__":
    main()
