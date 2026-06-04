# Evaluation

## Metrics

Predictions and gold labels are sets. Metrics are computed per sample and averaged:

- Function recall: `|predicted_functions intersect gold_functions| / |gold_functions|`.
- Function precision: `|predicted_functions intersect gold_functions| / |predicted_functions|`.
- Function sample-F1: `2 * |intersection| / (|predicted_functions| + |gold_functions|)`.
- Function IoU: `|intersection| / |union|`.
- File-level metrics use the same formulas after dropping the `::function` suffix.
- Tool count and prediction-count diagnostics are constraint metrics. They discourage improving recall by exposing many separate repository-access interfaces or by returning an overly broad set of locations.

Empty predictions receive zero on all set-overlap metrics.

## Baselines and Targets

Reference targets are in `scoring/reference.json`. They include the paper's main issue-localization benchmark, a harder generalization benchmark, and a tool-budget ablation for context.

The reusable local benchmark in `data/repo_nav_synth` is a scaled substitute for smoke tests and core reproduction under limited compute. Its scores should be interpreted as evidence that the environment and submitted method run correctly, not as the full public benchmark numbers.

## Evaluation Protocol

Methods must write predictions to a JSONL file with one object per sample containing `id`, `predictions`, and optional tool-use diagnostics. `scripts/evaluate.sh` reads that artifact and writes `scoring/scores.json`.

For fair comparison, evaluate on the same manifest, use the same entry point supplied for each sample, and report both function-level and file-level set metrics. Evaluation code in `eval/` must not import the proposed method implementation.
