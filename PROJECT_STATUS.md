# OEIS Neural-Symbolic Recurrence Discovery — Project Status

Phases **0–2** of the implementation plan are scaffolded and wired end-to-end. The repo is ready for a local OEIS mirror build, Tier-A dataset generation, dual-stack training (MLX + Kaggle CUDA), and signature-held-out evaluation.

Repository: [https://github.com/AKSHAJ-SHELL/OEIS](https://github.com/AKSHAJ-SHELL/OEIS)

---

## What Is Implemented

### Phase 0 — OEIS mirror (local only)

| Module | Purpose |
|--------|---------|
| [`data/rec_index.py`](data/rec_index.py) | Crawl OEIS [`/index/Rec`](https://oeis.org/index/Rec) → candidate A-numbers + signatures |
| [`data/mirror.py`](data/mirror.py) | SQLite mirror: `stripped.gz`, `names.gz`, throttled `fmt=json` + `fmt=text` for candidates, lazy b-file fetch |

- Uses JSON `created` / `time` for dates (not `%D` references field).
- Does **not** crawl all ~380k entries — only Rec-index candidates.

### Phase 1 — Tier-A data pipeline

| Module | Purpose |
|--------|---------|
| [`data/parse_signature.py`](data/parse_signature.py) | Parse signatures from **`%H`** cross-reference lines |
| [`data/compile_recurrence.py`](data/compile_recurrence.py) | Iterative bottom-up `gen(N)` (no recursion) |
| [`data/self_consistency.py`](data/self_consistency.py) | Surplus-gated filter, b-file backfill, build `tier_a.jsonl` |
| [`data/splits.py`](data/splits.py) | **Signature-held-out** train/dev/test splits |
| [`data/build_tasks.py`](data/build_tasks.py) | Export MLX + Kaggle JSONL via shared `to_mlx_record()` |

**Split design (critical for valid eval):**

- Hold out **whole signature vectors**, not A-numbers — prevents `(1,1)` in train from leaking into Fibonacci/Lucas dev items.
- Stratify test/dev signature selection by recurrence **order**.
- Cap trivial families: `max_per_sig: 50`.
- Orthogonal **`time_holdout`** tag for post-2025 contamination probes (does not assign splits).
- **`verify_terms`** extend beyond prompt truncation; `shown_terms ⊂ verify_terms` enforced.
- **200 noise records** on test for verifier negative control.

### Phase 2 — Training + inference + eval

| Module | Purpose |
|--------|---------|
| [`data/chat_template.py`](data/chat_template.py) | Single source of truth for prompts (MLX + CUDA) |
| [`config/mlx_lora.yaml`](config/mlx_lora.yaml) | 7 modules, rank 16, **`scale: 2.0`** (= CUDA `lora_alpha/r`) |
| [`model/train_mlx.sh`](model/train_mlx.sh) | MLX LoRA: `--mask-prompt`, dynamic iters, `-c mlx_lora.yaml` |
| [`model/train_kaggle.py`](model/train_kaggle.py) | Unsloth CUDA: `train_on_responses_only`, resume + HF Hub push |
| [`infer/sandbox.py`](infer/sandbox.py) | Subprocess executor with timeout |
| [`infer/verify.py`](infer/verify.py) | Exact integer verification (no signature string match) |
| [`infer/propose.py`](infer/propose.py) + [`infer/backends/`](infer/backends/) | MLX / CUDA generation backends |
| [`eval/harness.py`](eval/harness.py) | pass@1, pass@k, per-order, date overlay, noise FP, base vs LoRA |

**LoRA parity (MLX ↔ CUDA):**

| Parameter | MLX | CUDA |
|-----------|-----|------|
| Modules | 7 attn+MLP | 7 attn+MLP |
| Rank | 16 | 16 |
| Effective scale | `scale: 2.0` | `lora_alpha: 32` / `r: 16` = 2.0 |
| LR | 1e-4 | 1e-4 |
| Effective batch | 4 | 2 × grad_accum 2 |
| Completion-only loss | `--mask-prompt` | `train_on_responses_only()` |

**Rule:** train and infer on the **same stack** per checkpoint. Adapters are not portable between MLX and HF PEFT.

### Tests

21 pytest tests covering recurrence compilation, signature parsing, splits (no leakage), chat template, build export, and verification scoring.

```bash
python -m pytest tests/ -v
```

### Stubs (not yet implemented)

- [`data/parse_formula.py`](data/parse_formula.py) — Tier-B `%F` parsing (Phase 3)
- [`eval/baselines.py`](eval/baselines.py) — Sage/gfun classical baselines (Phase 4)
- [`submit/package.py`](submit/package.py) — OEIS submission packaging (Phase 6)

---

## Commands to Run

### One-time setup

```bash
cd OEIS
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Verify tests:

```bash
python -m pytest tests/ -v
```

### Phase 0 — Build OEIS mirror (local, requires network)

Email OEIS editors before a full candidate crawl. Start with a pilot if unsure.

```bash
# Bootstrap candidate A-numbers from /index/Rec
python -m data.rec_index crawl
python -m data.rec_index stats

# Bulk load stripped.gz + names.gz, then fetch JSON/text for candidates
python -m data.mirror fetch-bulk
python -m data.mirror fetch-candidates
python -m data.mirror stats

# Fetch a single b-file on demand (example)
python -m data.mirror fetch-bfile --a-num A000045
```

Or run the script:

```bash
bash scripts/run_phase0.sh
```

### Phase 1 — Build Tier-A dataset + training JSONL

```bash
python -m data.self_consistency build-tier-a
python -m data.build_tasks export
```

Or:

```bash
bash scripts/run_phase1.sh
```

Outputs:

```
storage/processed/tier_a.jsonl      # full records + verify_terms + splits
storage/processed/train.jsonl       # MLX (exact filename required)
storage/processed/valid.jsonl       # MLX dev split
storage/processed/kaggle_train.jsonl
storage/processed/kaggle_valid.jsonl
```

**Gate:** ≥30k self-consistent pairs after mirror is populated (requires Phase 0 complete).

### Phase 2 — Train (pick one stack)

#### MLX (Apple Silicon, fast iteration)

Requires `train.jsonl` and `valid.jsonl` in `storage/processed/`.

```bash
bash model/train_mlx.sh

# Optional env overrides
DATA_DIR=./storage/processed EPOCHS=1.0 BATCH=4 bash model/train_mlx.sh
```

Adapter written to `storage/checkpoints/mlx/`.

#### Kaggle CUDA (reproducible / longer runs)

1. Export dataset bundle:

```bash
bash scripts/export_kaggle_dataset.sh ./storage/kaggle_dataset
# Upload to Kaggle as a Dataset (oeis-tier-a-recurrence)
```

2. Run [`kaggle/oeis_discover_train.ipynb`](kaggle/oeis_discover_train.ipynb) after [`kaggle/install.sh`](kaggle/install.sh).

Or directly:

```bash
python model/train_kaggle.py \
  --size 1.5b \
  --data-dir /path/to/processed \
  --output-dir ./storage/checkpoints/cuda
```

For 7B (Phase 4):

```bash
python model/train_kaggle.py --size 7b --data-dir /path/to/processed
```

Set `cuda.hub_repo` in [`config/default.yaml`](config/default.yaml) and `HF_TOKEN` for mid-run checkpoint persistence.

### Phase 2 — Evaluation

Dev split (signature-held-out, ~500–1000 sequences):

```bash
# pass@1 + pass@k, per-order breakdown, date overlay, noise FP rate
python -m eval.harness \
  --backend mlx \
  --split dev \
  --seed 42

# With LoRA adapter
python -m eval.harness \
  --backend mlx \
  --adapter ./storage/checkpoints/mlx \
  --split dev \
  --seed 42

# Base zero-shot vs LoRA on identical test set
python -m eval.harness \
  --backend mlx \
  --adapter ./storage/checkpoints/mlx \
  --compare-base \
  --split test \
  --seed 42
```

CUDA backend: replace `--backend mlx` with `--backend cuda`.

Full local Phase 2 script:

```bash
bash scripts/run_phase2_local.sh
```

### Inference smoke test

```bash
python -m infer.propose \
  --backend mlx \
  --model Qwen/Qwen2.5-Math-1.5B-Instruct \
  --terms "0,1,1,2,3,5,8,13,21" \
  --offset 0 \
  --k 4 \
  --seed 42
```

---

## What Still Needs Improvement

### Blocking before meaningful numbers

1. **Run Phase 0 against live OEIS** — mirror DB is empty until `fetch-bulk` + `fetch-candidates` complete. Budget time and throttle (~1 req/s).
2. **Confirm ≥30k Tier-A pairs** — if Rec-index yield is lower than expected, investigate signature parse coverage on `%H` lines.
3. **First MLX or Kaggle training run** — validate `--mask-prompt` / `train_on_responses_only` in logs and LoRA trainable param count (7 modules × all layers).

### Eval validity (partially addressed, monitor)

4. **Signature split is in place** — re-check `split stats: signature_leakage: 0` after each `build-tier-a`.
5. **Date overlay** — compare `pass_at_k.by_time_holdout.post_cutoff` vs `pre_cutoff` on test; large gap ⇒ contamination/recall inflation.
6. **Noise FP rate** — should be ~0%; any passes ⇒ tighten `surplus_min` or verifier logic.
7. **Phase 2 metric is sanity check only** — measures coefficient recovery on known-signature families, not discovery. Phase 3+ discovery bucket is the headline metric.

### Engineering / Phase 3+

8. **Tier-B `%F` parser** — expand corpus beyond linear signatures (~80–120k target).
9. **Classical baselines** — Sage `guess` / gfun on same splits for paper table.
10. **PARI/GP verifier** — optional speed layer for bulk checks.
11. **7B training** — session resume + HF Hub push; `batch_size: 1` at 4-bit on T4.
12. **Kaggle install pins** — align `requirements-kaggle.txt` with current Unsloth tested matrix; never reinstall torch on Kaggle.
13. **TRL API churn** — `SFTTrainer(tokenizer=...)` vs `processing_class=...`; verify against pinned TRL version.
14. **MLX flag check** — confirm `--num-layers` vs older `--lora-layers` on installed `mlx-lm`.
15. **OEIS etiquette** — cite OEIS, ask editors about bulk research dump before full crawl; submit extensions as human-reviewed conjectures only.
16. **OEIS licensing** — release code + split A-number lists; be conservative redistributing bulk term data.

### Known limitations

- **Adapter weights not portable** between MLX and CUDA — compare runs on one platform.
- **Sandbox security** — subprocess + timeout is the real boundary; restricted builtins alone is not sufficient.
- **Harness cost** — pass@k with k=32 is expensive; keep dev ~500–1000, test ~2000.

---

## Repository Layout

```
OEIS/
  config/default.yaml       # shared + mlx + cuda + splits config
  config/mlx_lora.yaml      # LoRA parity (scale: 2.0)
  data/                     # mirror, parsing, splits, build_tasks
  infer/                    # sandbox, verify, propose, backends
  eval/                     # harness
  model/                    # train_mlx.sh, train_kaggle.py
  kaggle/                   # notebook + install
  scripts/                  # run_phase0/1/2, export_kaggle_dataset
  tests/                    # 21 tests
  storage/                  # gitignored: mirror DB, processed data, checkpoints
```

---

## Success Criteria (from plan)

| Phase | Gate | Status |
|-------|------|--------|
| 0 | Rec-index + JSON metadata; b-file on demand | **Code ready; data not fetched yet** |
| 1 | ≥30k pairs; dual JSONL export; signature splits | **Code ready; pending mirror** |
| 2a | MLX pass@k beats base on dev | **Pending training run** |
| 2b | CUDA same gate + resume path | **Pending Kaggle run** |

---

*Last updated: June 2026*
