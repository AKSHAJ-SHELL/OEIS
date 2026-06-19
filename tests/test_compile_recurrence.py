"""Tests for iterative recurrence compilation and verification."""
from __future__ import annotations

import pytest

from data.compile_recurrence import compile_program_source, make_recurrence
from infer.sandbox import run_program_gen
from infer.verify import compute_surplus, count_matching_terms, verify_program


def test_fibonacci_offset_zero():
    sig = [1, 1]
    terms = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]
    gen = make_recurrence(sig, terms)
    out = gen(10)
    assert out == terms[:10]

    src = compile_program_source(sig, terms)
    sandbox_out = run_program_gen(src, 10)
    assert sandbox_out == terms[:10]


def test_pell_numbers_offset_one():
    """offset-1 style (A000129): sig [2,1], bases [1,2] -> 1,2,5,12,29,..."""
    sig = [2, 1]
    terms = [1, 2, 5, 12, 29, 70, 169]
    gen = make_recurrence(sig, terms)
    out = gen(len(terms))
    assert out == terms

    src = compile_program_source(sig, terms)
    sandbox_out = run_program_gen(src, len(terms))
    assert sandbox_out == terms


def test_surplus_and_verify():
    sig = [1, 1]
    terms = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89]
    src = compile_program_source(sig, terms)
    verify_terms = [str(t) for t in terms]
    ok, match_count, surplus = verify_program(
        src,
        verify_terms,
        len(sig),
        surplus_min=5,
    )
    assert match_count == len(verify_terms)
    assert surplus == match_count - len(sig)
    assert ok


def test_mismatch_fails_verify():
    sig = [1, 1]
    terms = [0, 1, 1, 2, 3, 5]
    bad_src = compile_program_source([1, 2], terms)
    verify_terms = [str(t) for t in terms]
    ok, _, _ = verify_program(bad_src, verify_terms, len(sig), surplus_min=1)
    assert not ok


def test_count_matching_terms_partial():
    assert count_matching_terms([1, 2, 99], [1, 2, 3]) == 2
    assert compute_surplus(5, 2) == 3
