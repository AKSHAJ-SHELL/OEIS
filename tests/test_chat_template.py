"""Tests for chat template helpers."""
from __future__ import annotations

from data.chat_template import (
    build_user_content,
    extract_program,
    to_mlx_record,
)


def test_build_user_content():
    s = build_user_content([1, 1, 2, 3], offset=0)
    assert "<task=recurrence>" in s
    assert "offset=0" in s
    assert "1, 1, 2, 3" in s


def test_to_mlx_record_has_messages():
    rec = to_mlx_record([1, 2], 1, "def gen(N):\n    return []\n")
    assert "messages" in rec
    assert rec["messages"][0]["role"] == "user"
    assert rec["messages"][1]["role"] == "assistant"


def test_extract_program_fence():
    text = "Here:\n```python\ndef gen(N):\n    return [1]\n```"
    prog = extract_program(text)
    assert prog is not None
    assert prog.startswith("def gen")


def test_extract_program_no_fence():
    prog = extract_program("def gen(N):\n    return []\n")
    assert prog.startswith("def gen")
