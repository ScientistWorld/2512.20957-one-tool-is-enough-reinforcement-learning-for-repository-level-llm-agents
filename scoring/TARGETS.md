# Evaluation Targets

## Primary: swebench_verified_qwen25_7b
Tests issue-localization quality under the paper's main benchmark metric family. The current packaged reproduction uses a held-out synthetic Python split under this experiment key.
- **Metric**: `function_sample_f1` (higher is better)
- **Constraint**: `tool_count` (lower is better)
- **Run**: generate predictions for the configured manifest and run `bash scripts/evaluate.sh`.

## Secondary: swebench_pro_qwen25_7b
Tests the same localization metrics on a harder synthetic generalization slice that mirrors the paper's SWE-bench Pro evaluation role.
- **Metric**: `function_sample_f1` (higher is better)
- **Constraint**: `tool_count` and false-positive/false-negative diagnostics
- **Run**: `bash scripts/method.sh` writes `outputs/*_pro.jsonl` and scores them through `scripts/evaluate.sh`.
