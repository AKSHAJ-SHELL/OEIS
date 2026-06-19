"""Tests for OEIS signature parsing."""
from __future__ import annotations

from data.parse_signature import parse_signature_from_entry


def test_parse_from_h_line():
    lines = [
        "%N Fibonacci numbers",
        "%H Index entries for linear recurrences with constant coefficients, signature (1,1)",
    ]
    assert parse_signature_from_entry(lines) == [1, 1]


def test_parse_negative_coefficients():
    lines = [
        "%H Index entries for linear recurrences with constant coefficients, signature (3,-5,3,-1)",
    ]
    assert parse_signature_from_entry(lines) == [3, -5, 3, -1]


def test_parse_from_xref_list():
    lines = ["%N test"]
    xref = ["Index entries for linear recurrences with constant coefficients, signature (2,1)"]
    assert parse_signature_from_entry(lines, xref) == [2, 1]
