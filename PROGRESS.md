# Progress

## What works

- **Data** (`data/`, built by `scripts/download.sh`): a content-addressed snapshot
  store of every problem's repository (`data/repo_env/store.py`); 457 SWE-bench
  Verified issues with entry tests (no gold patch stored); 1,659 SWE-smith training
  tasks with gold functions; Verified snapshots sanitized of later fixes
  (`eval/test/sanitize_store.py`).
- **Method** (`method/`): the paper's ReAct `jump` agent and GRPO trainer for
  Qwen2.5-7B-Instruct (LoRA), vLLM rollouts; `scripts/method.sh` and
  `scripts/run.sh` (full reference end to end, resumable).
- **Baselines** (`baseline/heuristics.py`): entry-test-only, BM25 over the entry test's
  call closure.
- **Evaluation** (`eval/train`, `eval/test`, independent copies): recall, precision,
  sample-F1, IoU at function and file level; fixed method list; failed runs score 0;
  scores files rewritten from scratch.
- **Results** (hidden test, function F1): GRPO 27.26, training-free 19.33, BM25 19.45,
  entry 0; more RL + self-consistency 30.83 (+3.6, paired CI excludes 0).

## Open

- Paper's secondary experiments (SWE-bench Pro, tool ablation, downstream repair) not
  run; full-parameter, full-scale GRPO not run.
- Training-seed noise ~2 F1, GPU decode nondeterminism ~1 F1.

See `HARDENING.md` for the hardening audit.
