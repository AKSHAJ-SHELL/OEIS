"""Compile linear recurrence signatures to iterative gen(N) Python source."""
from __future__ import annotations

import textwrap


def make_recurrence(sig: list[int], terms: list[int]):
    """Return gen(N) function — iterative bottom-up, no recursion."""
    k = len(sig)
    base = [int(t) for t in terms[:k]]

    def gen(N: int) -> list[int]:
        if N <= 0:
            return []
        if N <= k:
            return base[:N]
        seq = list(base)
        for _ in range(N - k):
            nxt = sum(c * seq[-1 - i] for i, c in enumerate(sig))
            seq.append(int(nxt))
        return seq

    return gen


def compile_program_source(sig: list[int], terms: list[int]) -> str:
    """Emit Python source string matching make_recurrence logic."""
    k = len(sig)
    base = [int(t) for t in terms[:k]]
    sig_repr = repr(sig)
    base_repr = repr(base)
    return textwrap.dedent(
        f"""
        def gen(N):
            sig = {sig_repr}
            base = {base_repr}
            k = len(sig)
            if N <= 0:
                return []
            if N <= k:
                return base[:N]
            seq = list(base)
            for _ in range(N - k):
                nxt = sum(c * seq[-1 - i] for i, c in enumerate(sig))
                seq.append(int(nxt))
            return seq
        """
    ).strip() + "\n"


def recurrence_order(sig: list[int]) -> int:
    return len(sig)
