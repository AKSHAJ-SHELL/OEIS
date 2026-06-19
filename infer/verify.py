"""Exact integer verification against reference terms."""
from __future__ import annotations

import re

from infer.sandbox import run_program_gen

_SIG_RE = re.compile(r"sig\s*=\s*\[(.*?)\]", re.DOTALL)


def infer_order_from_program(program: str) -> int | None:
    """Estimate recurrence order from generated source (sig = [...])."""
    m = _SIG_RE.search(program)
    if not m:
        return None
    inner = m.group(1).strip()
    if not inner:
        return None
    parts = [p.strip() for p in inner.split(",") if p.strip()]
    return len(parts) if parts else None


def count_matching_terms(generated: list[int], reference: list[int]) -> int:
    n = min(len(generated), len(reference))
    count = 0
    for i in range(n):
        if generated[i] != reference[i]:
            break
        count += 1
    return count


def compute_surplus(match_count: int, recurrence_order: int) -> int:
    return match_count - recurrence_order


def verify_program(
    program: str,
    verify_terms: list[str],
    recurrence_order: int | None = None,
    surplus_min: int = 20,
    timeout_seconds: float = 10.0,
) -> tuple[bool, int, int]:
    """Returns (verified, match_count, surplus).

    Scores by execution + exact integer match only — never compares signature strings.
    If recurrence_order is None, infer from program source.
    """
    ref = [int(t) for t in verify_terms]
    order = recurrence_order if recurrence_order is not None else infer_order_from_program(program)
    if order is None:
        order = 1

    try:
        generated = run_program_gen(program, len(ref), timeout_seconds=timeout_seconds)
    except Exception:
        return False, 0, -order

    match_count = count_matching_terms(generated, ref)
    surplus = compute_surplus(match_count, order)
    ok = surplus >= surplus_min and match_count == len(ref)
    return ok, match_count, surplus
