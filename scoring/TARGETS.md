# Evaluation Targets

## Primary: swebench_verified_qwen25_7b
Tests issue-localization quality under the paper's main benchmark metric family. The current packaged reproduction uses a held-out synthetic Python split under this experiment key.
- **Metric**: `function_sample_f1` (higher is better)
- **Constraints**: `tool_count`, false-positive counts, false-negative counts, and mean predicted functions
- **Run**: generate predictions for the configured manifest and run `bash scripts/evaluate.sh`.

The experiment name follows the paper's Qwen2.5-7B reference table. The current local reproduction is explicitly scaled down to a smaller public checkpoint; solution-side documentation records the exact model.
