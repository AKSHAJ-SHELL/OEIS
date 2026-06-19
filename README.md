# OEIS Neural-Symbolic Recurrence Discovery

Maps observed integer-sequence terms to executable recurrence generators, verified against OEIS b-files.

## Architecture

```
truncated terms -> LLM proposer (sample k) -> sandbox executor -> verifier -> ranked generators
```

## Setup (local)

```bash
cd OEIS
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Phases 0–2 workflow

### Phase 0 — Mirror (local only)

```bash
python -m data.rec_index crawl
python -m data.mirror fetch-bulk
python -m data.mirror fetch-candidates
python -m data.mirror stats
```

Do not crawl OEIS from Kaggle. Email OEIS editors before full candidate crawl.

### Phase 1 — Tier-A dataset

```bash
python -m data.self_consistency build-tier-a
python -m data.build_tasks export
```

Splits hold out **whole signature vectors** (not A-numbers) so dev/test measure coefficient generalization. `time_holdout` tags post-2025 sequences for contamination probes. ~200 noise records validate the verifier gate.

### Phase 2 — Train (pick one stack per artifact)

**MLX (Apple Silicon):**

```bash
bash model/train_mlx.sh
python -m eval.harness --backend mlx --adapter ./storage/checkpoints/mlx --seed 42 --split dev
python -m eval.harness --backend mlx --adapter ./storage/checkpoints/mlx --compare-base --split test
```

Reports pass@1, pass@k, per-order breakdown, date-holdout overlay, and noise false-positive rate.

**Kaggle CUDA:** upload `storage/processed/` as a Dataset, run `kaggle/oeis_discover_train.ipynb`.

## LoRA parity

| Parameter | MLX | CUDA |
|-----------|-----|------|
| Modules | 7 attn+MLP | 7 attn+MLP |
| Rank | 16 | 16 |
| Effective scale | `scale: 2.0` | `lora_alpha/r = 2.0` |
| LR | 1e-4 | 1e-4 |
| Completion-only | `--mask-prompt` | `train_on_responses_only()` |

Train and infer on the **same stack** per checkpoint. Do not cross-load adapters.

## Phase 2 metric caveat

Tier-A eval is **signature-recovery sanity check** only. Discovery bucket (Phase 3+) is the headline metric.
