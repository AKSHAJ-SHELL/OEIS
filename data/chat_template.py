"""Shared chat formatting for OEIS recurrence discovery.

Single source of truth for (terms, offset) -> prompt and how the target program
is wrapped, so the MLX and CUDA stacks train and infer on *identical* text. If the
two stacks disagree here, every downstream metric is contaminated by template drift.

Used by:
  - data/build_tasks.py      writes {"messages": [...]} records (MLX + Kaggle, same content)
  - model/train_kaggle.py    format_for_unsloth() -> {"text": ...} for TRL
  - infer/propose.py         render_prompt() at inference, extract_program() on output
"""
from __future__ import annotations

import re
from typing import Optional, Sequence

# Qwen2.5 ChatML turn markers. train_on_responses_only() (CUDA) masks everything
# before RESPONSE_PART; MLX --mask-prompt masks everything before the final
# assistant message. Both leave loss on the program only. If you swap base-model
# family, update these two strings (they are model-specific, not universal).
INSTRUCTION_PART = "<|im_start|>user\n"
RESPONSE_PART = "<|im_start|>assistant\n"

DEFAULT_TASK = "recurrence"


def build_user_content(terms: Sequence, offset: int, task: str = DEFAULT_TASK) -> str:
    shown = ", ".join(str(t) for t in terms)
    return f"<task={task}>\nTerms (offset={offset}): {shown}"


def build_messages(
    terms: Sequence,
    offset: int,
    program: Optional[str] = None,
    task: str = DEFAULT_TASK,
) -> list[dict]:
    """program=None -> inference (user turn only). program set -> training pair."""
    msgs = [{"role": "user", "content": build_user_content(terms, offset, task)}]
    if program is not None:
        msgs.append({"role": "assistant", "content": program.rstrip() + "\n"})
    return msgs


def to_mlx_record(
    terms: Sequence,
    offset: int,
    program: str,
    task: str = DEFAULT_TASK,
) -> dict:
    """MLX 'chat' format. With --mask-prompt the final (assistant) message is the
    completion and the only thing loss is computed on."""
    return {"messages": build_messages(terms, offset, program, task)}


def format_for_unsloth(row: dict, tokenizer) -> dict:
    """TRL SFTTrainer wants a flat 'text' column, not raw messages. Render the same
    record the MLX side trains on. No add_generation_prompt: this is the full pair;
    train_on_responses_only() handles the masking."""
    return {"text": tokenizer.apply_chat_template(row["messages"], tokenize=False)}


def render_prompt(tokenizer, terms: Sequence, offset: int, task: str = DEFAULT_TASK) -> str:
    """Exact same user turn as training, primed for generation."""
    msgs = build_messages(terms, offset, program=None, task=task)
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


_FENCE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)


def extract_program(completion: str) -> Optional[str]:
    """Pull the gen(N) program out of a model completion. Prefers a fenced block,
    falls back to everything from the first top-level def. Returns None if no def."""
    m = _FENCE.search(completion)
    body = m.group(1) if m else completion
    idx = body.find("def ")
    if idx == -1:
        return None
    return body[idx:].strip()
