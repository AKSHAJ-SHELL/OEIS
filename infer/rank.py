"""Rank verified candidates by surplus and MDL."""
from __future__ import annotations


def mdl_cost(program: str) -> int:
    return len(program)


def rank_candidates(
    verified: list[tuple[str, int, int]],
) -> list[tuple[str, int, int]]:
    """Each item: (program, surplus, mdl). Sort by (-surplus, mdl)."""
    return sorted(verified, key=lambda x: (-x[1], x[2]))
