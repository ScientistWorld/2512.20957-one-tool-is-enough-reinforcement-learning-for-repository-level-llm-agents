# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

Predictions and gold labels are sets. Metrics are computed per sample and averaged:

- Function recall: `|predicted_functions intersect gold_functions| / |gold_functions|`.
- Function precision: `|predicted_functions intersect gold_functions| / |predicted_functions|`.
- Function sample-F1: `2 * |intersection| / (|predicted_functions| + |gold_functions|)`.
- Function IoU: `|intersection| / |union|`.
- File-level metrics use the same formulas after dropping the `::function` suffix.
- Tool count is a constraint metric: lower is better because the evaluation is meant to preserve compact repository navigation rather than unrestricted retrieval.

Empty predictions receive zero on all set-overlap metrics.

## Baselines and Targets

Reference targets are in `scoring/reference.json`. The main comparable groups are:

- SWE-bench Verified with Qwen2.5-7B-Instruct.
- SWE-bench Pro with Qwen2.5-7B-Instruct for harder generalization.
- A tool-set ablation that compares compact and expanded tool sets.

The reusable local benchmark in `data/repo_nav_synth` is a scaled substitute for smoke tests and core reproduction under limited compute. Its scores should be interpreted as evidence that the environment and algorithm run correctly, not as the paper's full SWE-bench numbers.

## Evaluation Protocol

Methods must write predictions to a JSONL file with one object per sample containing `id`, `predictions`, and optional tool-use diagnostics. `scripts/evaluate.sh` reads that artifact and writes `scoring/scores.json`.

For fair comparison, evaluate on the same manifest, use the same entry point supplied for each sample, and report both function-level and file-level set metrics. Evaluation code in `eval/` must not import the proposed method implementation.
