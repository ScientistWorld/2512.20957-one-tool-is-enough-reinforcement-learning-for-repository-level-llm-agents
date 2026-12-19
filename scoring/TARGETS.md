# Evaluation Targets

## Primary: swebench_verified_qwen25_7b
Issue localization on SWE-bench Verified (hidden test: 318 issues; visible dev:
102), Qwen2.5-7B-Instruct backbone.
- **Metric**: `function_sample_f1` (higher is better), with `function_iou`
  next; file-level `file_sample_f1` and `file_iou` follow.
- **Constraint metrics**: `function_precision` and `file_precision` (the paper
  claims its gains come without trading precision for recall; a broad answer
  loses here and in F1/IoU), with `function_recall` and `file_recall` reported
  beside them.
- **Comparison**: the reproduced reference `reponavigator_grpo` and the
  baselines in `scoring/reference.json` (training-free agent, BM25 over the
  entry test's call closure, entry-test-only), all on the same issues.
- **Run**: write `outputs/<method>_predictions.jsonl`, then
  `bash scripts/evaluate_train.sh` (dev) or `bash scripts/evaluate_test.sh`
  (hidden test).
