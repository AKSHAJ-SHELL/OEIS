"""Tests for signature-stratified splits."""
from __future__ import annotations

from data.splits import cap_split_by_signature, make_noise_records, make_splits, split_stats


def _rec(a_num: str, sig: list[int], created: str = "2020-01-01") -> dict:
    return {
        "a_num": a_num,
        "signature": sig,
        "terms_main": ["1", "2"],
        "verify_terms": ["1", "2", "3", "4", "5"] * 10,
        "created": created,
    }


def test_signature_never_splits_across_partitions():
    records = []
    for i in range(10):
        records.append(_rec(f"A{i:06d}", [1, 1]))
    for i in range(10):
        records.append(_rec(f"B{i:06d}", [2, 1]))
    for i in range(10):
        records.append(_rec(f"C{i:06d}", [1]))

    out = make_splits(records, dev_frac=0.1, test_frac=0.1, seed=42, max_per_sig=100)
    stats = split_stats(out)
    assert stats["signature_leakage"] == 0

    by_sig_split: dict[tuple, set[str]] = {}
    for r in out:
        sig = tuple(r["signature"])
        by_sig_split.setdefault(sig, set()).add(r["split"])
    for sig, splits in by_sig_split.items():
        assert len(splits) == 1, f"signature {sig} in multiple splits: {splits}"


def test_time_holdout_is_orthogonal_tag():
    records = [
        _rec("A000001", [1, 1], "2024-06-01"),
        _rec("A000002", [1, 1], "2025-06-01"),
    ]
    out = make_splits(records, seed=1, max_per_sig=10)
    tags = {r["time_holdout"] for r in out if tuple(r["signature"]) == (1, 1)}
    assert True in tags and False in tags
    splits = {r["split"] for r in out}
    assert len(splits) == 1


def test_max_per_sig_caps_trivial_families():
    records = [_rec(f"A{i:06d}", [1]) for i in range(100)]
    out = make_splits(records, seed=42, max_per_sig=20)
    assert len([r for r in out if r["signature"] == [1]]) == 20


def test_cap_split_moves_whole_signatures_to_train():
    records = []
    for sig in ([1], [2], [1, 1], [2, 1], [3, -1]):
        for i in range(5):
            records.append(_rec(f"X{sig}{i}", list(sig)))
    out = make_splits(records, dev_frac=0.4, test_frac=0.4, seed=1, max_per_sig=50)
    capped = cap_split_by_signature(out, "dev", max_records=8, seed=1)
    dev = [r for r in capped if r["split"] == "dev"]
    assert len(dev) <= 8


def test_noise_records_flagged():
    noise = make_noise_records(10, {"truncation": 20, "verify_terms": {"min_terms": 50}}, seed=1)
    assert all(r["is_noise"] for r in noise)
    assert all(len(r["verify_terms"]) > 20 for r in noise)
