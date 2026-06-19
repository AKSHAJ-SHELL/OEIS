"""Tests for verification-only scoring."""
from __future__ import annotations

from data.compile_recurrence import compile_program_source
from infer.verify import infer_order_from_program, verify_program


def test_infer_order_from_program():
    src = compile_program_source([2, 1], [1, 2, 5])
    assert infer_order_from_program(src) == 2


def test_verify_does_not_use_published_signature():
    """Scoring is execution-only; published signature field is ignored."""
    terms_int = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89]
    terms_str = [str(t) for t in terms_int]
    prog = compile_program_source([1, 1], terms_int[:2])
    ok, match_count, _ = verify_program(
        prog,
        terms_str,
        recurrence_order=None,
        surplus_min=5,
    )
    assert match_count == len(terms_str)
    assert ok


def test_noise_random_program_fails():
    noise_terms = [str(i * 17 + 3) for i in range(55)]
    bogus = "def gen(N):\n    sig = [1]\n    base = [0]\n    k = len(sig)\n    if N <= k: return base[:N]\n    seq = list(base)\n    for _ in range(N - k):\n        seq.append(seq[-1] + 999999)\n    return seq\n"
    ok, _, _ = verify_program(bogus, noise_terms, surplus_min=20)
    assert not ok
