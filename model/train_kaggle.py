#!/usr/bin/env python
"""Kaggle / CUDA LoRA fine-tune via Unsloth.

Parity with the MLX stack is the whole point:
  - same 7 target modules, rank 16
  - effective scaling 2.0  (lora_alpha=32 / r=16)  == MLX scale: 2.0
  - completion-only loss via train_on_responses_only()  == MLX --mask-prompt
Plus the two things Kaggle forces:
  - resume_from_checkpoint (sessions cap ~12h; a 7B epoch won't fit one)
  - periodic HF Hub push (/kaggle/working is ephemeral)

Run from kaggle/oeis_discover_train.ipynb AFTER the pinned install cell.
Do NOT `pip install torch` on Kaggle — the image already ships torch+CUDA; reinstalling breaks it.
T4 is Turing = fp16 only (no bf16); dtype=None lets Unsloth pick fp16 automatically.

Usage:
  python model/train_kaggle.py --size 1.5b --data-dir /kaggle/input/oeis-tier-a
  python model/train_kaggle.py --size 7b   --data-dir /kaggle/input/oeis-tier-a   # Phase 4
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import yaml
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.chat_template import INSTRUCTION_PART, RESPONSE_PART, format_for_unsloth


def load_cfg(path: str, size: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)["cuda"]
    if size == "7b":
        cfg.update(cfg.get("model_7b", {}))
        cfg["model"] = "Qwen/Qwen2.5-Math-7B-Instruct"
    return cfg


def _make_sft_trainer(model, tokenizer, train_ds, eval_ds, sft_args):
    """Handle TRL version churn: tokenizer vs processing_class."""
    for kwargs in (
        {"processing_class": tokenizer},
        {"tokenizer": tokenizer},
    ):
        try:
            return SFTTrainer(
                model=model,
                train_dataset=train_ds,
                eval_dataset=eval_ds,
                args=sft_args,
                **kwargs,
            )
        except TypeError:
            continue
    raise RuntimeError("SFTTrainer init failed with both processing_class and tokenizer")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "config/default.yaml"))
    ap.add_argument("--size", choices=["1.5b", "7b"], default="1.5b")
    ap.add_argument("--data-dir", default="/kaggle/input/oeis-tier-a")
    ap.add_argument("--output-dir", default="/kaggle/working/ckpt")
    args = ap.parse_args()
    cfg = load_cfg(args.config, args.size)

    hub_repo = cfg.get("hub_repo")
    if hub_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import login

        login(os.environ["HF_TOKEN"])

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model"],
        max_seq_length=cfg["max_seq_length"],
        dtype=None,
        load_in_4bit=cfg.get("load_in_4bit", False),
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["r"],
        target_modules=cfg["target_modules"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=cfg["seed"],
        use_rslora=False,
    )

    files = {
        "train": os.path.join(args.data_dir, cfg["data_train"]),
        "validation": os.path.join(args.data_dir, cfg["data_valid"]),
    }
    ds = load_dataset("json", data_files=files)
    ds = ds.map(lambda r: format_for_unsloth(r, tokenizer), remove_columns=["messages"])

    length_kw = {"max_length": cfg["max_seq_length"]}
    sft = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=float(cfg["learning_rate"]),
        num_train_epochs=float(cfg["num_epochs"]),
        logging_steps=20,
        save_strategy="steps",
        save_steps=cfg.get("save_steps", 500),
        seed=cfg["seed"],
        dataset_text_field="text",
        report_to="none",
        push_to_hub=bool(hub_repo),
        hub_model_id=hub_repo,
        hub_strategy="all_checkpoints",
        **length_kw,
    )

    trainer = _make_sft_trainer(
        model,
        tokenizer,
        ds["train"],
        ds["validation"],
        sft,
    )

    trainer = train_on_responses_only(
        trainer,
        instruction_part=INSTRUCTION_PART,
        response_part=RESPONSE_PART,
    )

    resume = bool(glob.glob(os.path.join(args.output_dir, "checkpoint-*")))
    print(f"resume_from_checkpoint={resume}")
    trainer.train(resume_from_checkpoint=resume)

    trainer.save_model(args.output_dir)
    if hub_repo:
        trainer.push_to_hub()
    print(f"Adapter saved to {args.output_dir}" + (f" and pushed to {hub_repo}" if hub_repo else ""))


if __name__ == "__main__":
    main()
