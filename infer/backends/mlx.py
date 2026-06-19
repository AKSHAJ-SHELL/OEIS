"""MLX inference backend."""
from __future__ import annotations

from typing import Optional

from data.chat_template import render_prompt


def load_model(model_path: str, adapter_path: Optional[str] = None):
    from mlx_lm import load

    if adapter_path:
        return load(model_path, adapter_path=adapter_path)
    return load(model_path)


def generate(
    model,
    tokenizer,
    terms,
    offset: int,
    *,
    max_tokens: int = 512,
    temp: float = 0.7,
    seed: Optional[int] = None,
) -> str:
    from mlx_lm import generate as mlx_generate
    from mlx_lm.sample_utils import make_sampler

    prompt = render_prompt(tokenizer, terms, offset)
    sampler = make_sampler(temp=temp, top_p=0.95, seed=seed)
    return mlx_generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        sampler=sampler,
        verbose=False,
    )
