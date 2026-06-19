"""Hardened subprocess executor for model-generated programs."""
from __future__ import annotations

import multiprocessing as mp
import signal
import textwrap
from typing import Any


def _worker(program: str, n_terms: int, q: mp.Queue) -> None:
    ns: dict[str, Any] = {}
    try:
        exec(compile(program, "<program>", "exec"), {"__builtins__": _safe_builtins()}, ns)
        if "gen" not in ns:
            q.put(("error", "no gen() defined"))
            return
        result = ns["gen"](n_terms)
        q.put(("ok", result))
    except Exception as e:
        q.put(("error", str(e)))


def _safe_builtins() -> dict:
    allowed = (
        "abs all any bin bool chr dict divmod enumerate filter float format "
        "frozenset hash hex int isinstance iter len list map max min oct ord "
        "pow range repr reversed round set slice sorted str sum tuple zip"
    ).split()
    b = __builtins__ if isinstance(__builtins__, dict) else __builtins__.__dict__
    return {k: b[k] for k in allowed if k in b}


def run_program_gen(program: str, n_terms: int, timeout_seconds: float = 10.0) -> list[int]:
    """Execute program in subprocess with timeout; return gen(n_terms)."""
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    proc = ctx.Process(target=_worker, args=(program, n_terms, q))
    proc.start()
    proc.join(timeout=timeout_seconds)
    if proc.is_alive():
        proc.kill()
        proc.join()
        raise TimeoutError(f"program exceeded {timeout_seconds}s")

    if q.empty():
        raise RuntimeError("no result from sandbox worker")

    status, payload = q.get()
    if status == "error":
        raise RuntimeError(payload)
    out = payload
    return [int(x) for x in out]


def wrap_user_program(program: str) -> str:
    return textwrap.dedent(program).strip() + "\n"
