"""CUDA / HF PEFT inference backend."""
from __future__ import annotations

from typing import Optional

import torch

from data.chat_template import render_prompt


def load_model(model_name: str, adapter_path: Optional[str] = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        adapter_path or model_name,
        trust_remote_code=True,
    )
    if adapter_path:
        from peft import PeftModel

        base = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base, adapter_path)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
    model.eval()
    return model, tokenizer


def generate(
    model,
    tokenizer,
    terms,
    offset: int,
    *,
    max_new_tokens: int = 512,
    temp: float = 0.7,
    seed: Optional[int] = None,
) -> str:
    if seed is not None:
        torch.manual_seed(seed)

    prompt = render_prompt(tokenizer, terms, offset)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temp > 0,
            temperature=temp if temp > 0 else None,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = out[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=False)
