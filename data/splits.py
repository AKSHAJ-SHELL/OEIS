"""Signature-stratified train/dev/test splits for Tier-A records."""
from __future__ import annotations

import random
from collections import defaultdict


def make_splits(
    records: list[dict],
    dev_frac: float = 0.05,
    test_frac: float = 0.05,
    seed: int = 42,
    date_cutoff: str = "2025-01-01",
    max_per_sig: int = 50,
) -> list[dict]:
    """Hold out whole signature vectors — never split a signature across partitions."""
    by_sig: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        sig = tuple(r["signature"])
        by_sig[sig].append(r)

    rng_cap = random.Random(seed)
    for sig in by_sig:
        if len(by_sig[sig]) > max_per_sig:
            rng_cap.shuffle(by_sig[sig])
            by_sig[sig] = by_sig[sig][:max_per_sig]

    rng = random.Random(seed)
    by_order: dict[int, list[tuple]] = defaultdict(list)
    for sig in by_sig:
        by_order[len(sig)].append(sig)

    test_sigs: set[tuple] = set()
    dev_sigs: set[tuple] = set()
    for _order, sigs in by_order.items():
        rng.shuffle(sigs)
        n = len(sigs)
        n_test = max(1, int(n * test_frac)) if n >= 3 else (1 if n >= 2 else 0)
        n_dev = max(0, int(n * dev_frac))
        test_sigs |= set(sigs[:n_test])
        dev_sigs |= set(sigs[n_test : n_test + n_dev])

    out: list[dict] = []
    for sig, group in by_sig.items():
        if sig in test_sigs:
            split = "test"
        elif sig in dev_sigs:
            split = "dev"
        else:
            split = "train"
        for r in group:
            r = dict(r)
            r["split"] = split
            created = r.get("created") or ""
            r["time_holdout"] = bool(created and created > date_cutoff)
            out.append(r)
    return out


def cap_split_by_signature(
    records: list[dict],
    split: str,
    max_records: int,
    seed: int = 42,
    *,
    skip_noise: bool = True,
) -> list[dict]:
    """Subsample a split by dropping whole signature groups (moved to train)."""
    by_sig: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        if r.get("split") != split:
            continue
        if skip_noise and r.get("is_noise"):
            continue
        by_sig[tuple(r.get("signature") or ())].append(r)

    rng = random.Random(seed)
    sigs = list(by_sig.keys())
    rng.shuffle(sigs)

    kept_ids: set[str] = set()
    count = 0
    dropped_sigs: set[tuple] = set()
    for sig in sigs:
        group = by_sig[sig]
        if count >= max_records:
            dropped_sigs.add(sig)
            continue
        if count + len(group) > max_records and count > 0:
            dropped_sigs.add(sig)
            continue
        for r in group:
            kept_ids.add(r["a_num"])
        count += len(group)

    result: list[dict] = []
    for r in records:
        r = dict(r)
        if r.get("split") != split:
            result.append(r)
            continue
        if skip_noise and r.get("is_noise"):
            result.append(r)
            continue
        sig = tuple(r.get("signature") or ())
        if sig in dropped_sigs or r["a_num"] not in kept_ids:
            r["split"] = "train"
        result.append(r)
    return result


def make_noise_records(
    n: int,
    cfg: dict,
    seed: int = 42,
    *,
    split: str = "test",
) -> list[dict]:
    """Structureless random sequences — should never verify (verifier negative control)."""
    rng = random.Random(seed)
    truncation = int(cfg.get("truncation", 20))
    min_terms = int(cfg.get("verify_terms", {}).get("min_terms", 50))

    records: list[dict] = []
    for i in range(n):
        length = max(min_terms, truncation + 10)
        terms = [str(rng.randint(-(10**6), 10**6)) for _ in range(length)]
        records.append(
            {
                "a_num": f"NOISE_{i:05d}",
                "offset": 0,
                "signature": [],
                "program": "",
                "terms_main": terms[:truncation],
                "verify_terms": terms[:length],
                "surplus": 0,
                "created": "",
                "split": split,
                "time_holdout": False,
                "is_noise": True,
            }
        )
    return records


def split_stats(records: list[dict]) -> dict:
    counts: dict[str, int] = defaultdict(int)
    sigs: dict[str, set[tuple]] = defaultdict(set)
    for r in records:
        s = r.get("split", "?")
        counts[s] += 1
        if not r.get("is_noise"):
            sigs[s].add(tuple(r.get("signature") or ()))
    overlap = sigs["train"] & sigs["dev"] | sigs["train"] & sigs["test"] | sigs["dev"] & sigs["test"]
    return {
        "counts": dict(counts),
        "unique_signatures": {k: len(v) for k, v in sigs.items()},
        "signature_leakage": len(overlap),
    }
