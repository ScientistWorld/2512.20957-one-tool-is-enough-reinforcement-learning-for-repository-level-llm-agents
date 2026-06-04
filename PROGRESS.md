# Progress

## What Works

- Paper analysis and briefing are complete.
- `method/` contains a scaled RepoNavigator implementation with:
  - a single Python symbol-definition `jump` tool,
  - ReAct-style parsing of `<tool_call>` JSON and final `\boxed{}` answers,
  - Dice plus tool-success reward accounting,
  - GRPO-style group baseline advantage updates for rollouts.
- Added and GPU-validated a Qwen2.5-1.5B-backed training-free RepoNavigator path that scores valid next-symbol jump actions with an LLM while preserving the one-tool repository-access constraint.
- GPU-validated the Qwen2.5-1.5B LoRA GRPO path that samples jump-tool actions, executes the one-tool environment, computes Dice plus tool-success rewards, and updates the LLM policy with group-relative advantages.
- `eval/` computes function-level and file-level recall, precision, sample-F1, and IoU from prediction artifacts without importing `method/`.
- `scripts/reproduce.sh` runs the local benchmark and writes paper-method scores to `scoring/scores.json`; the optional smoke baseline is kept in `scoring/baseline_scores.json` so the main score file only uses method keys present in `scoring/reference.json`.
- The packaged CPU job `1243cf2c-a0e` completed successfully in the compute container with `validate.py --compare` passing.
- The synthetic benchmark now has explicit train and held-out evaluation manifests. GRPO-style updates use `manifest_train.json`; scoring uses `manifest_eval.json`.
- The packaged CPU job `5d0abc34-e85` completed successfully and verified the held-out pipeline, optional baseline smoke score, reproduced method score, and package validation inside the compute container.
- The GPU job `1adac397-548` completed the Qwen training-free path and the Qwen LoRA GRPO path, including four GRPO update steps and Qwen prediction generation. The job exited with a validation error only because the smoke `entry_baseline` was merged into `scoring/scores.json` under a method name not present in `scoring/reference.json`; that score-contract issue has been fixed.

## Results

- Held-out local scaled benchmark, `swebench_verified_qwen25_7b` score entry:
  - `reponavigator_training_free`: function recall 40.00, function precision 20.00, function sample-F1 26.67, function IoU 20.00.
  - `reponavigator_grpo` from the Qwen LoRA GRPO run: function recall 40.00, function precision 20.00, function sample-F1 26.67, function IoU 20.00.
  - File-level metrics match the same pattern for each method on this benchmark.
  - `tool_count`: 1 for both methods.
- Optional local baseline smoke check:
  - `entry_baseline`: function sample-F1 0.00 and file sample-F1 0.00 on the same held-out samples.
- GPU validation:
  - Job `38ffa6a2-040` ran `scripts/run.sh` successfully with one GPU and `python validate.py --compare` passed.
- Paper reference target for the main Qwen2.5-7B SWE-bench Verified setting is function sample-F1 27.49 and function IoU 26.43. The Qwen LoRA GRPO run reaches function sample-F1 26.67 and function IoU 20.00 on the local synthetic benchmark while preserving the one-tool constraint. It does not improve over the training-free Qwen run on this small split, so this supports only the minimum core claim and not the paper's broader GRPO-improvement claims.

## Remaining

- Optional higher milestones: add SWE-bench data acquisition, scale the Qwen GRPO update, tune the local benchmark/training regime until GRPO improves over training-free Qwen, and reproduce the tool-set ablation.
- Current iteration: submitting a targeted Qwen LoRA GRPO retry with the same four-turn jump budget used by the training-free Qwen comparison, larger rollout groups, and rank-8 LoRA. This keeps the paper's one-tool GRPO procedure and only changes scale/hyperparameters within the reduced local benchmark.
- Tightened the benchmark packaging so method scripts read `manifest_eval_public.json` without gold labels, while `scripts/evaluate.sh` passes `labels_eval.json` only to `eval/`. The evaluator now fails on missing or extra prediction IDs instead of silently treating them as empty predictions.

## Issues

- The paper's smallest reported training run uses 8 A100-80G GPUs and 4k SWE-smith samples with 8 rollouts and 10k-token contexts, which exceeds this environment's 2-GPU limit and current budget.
- The local benchmark focuses on verifying method execution and a minimal nontrivial held-out issue-localization result. It is intentionally small and should not be treated as the paper's full SWE-bench evaluation.

## Deviations from Paper

- Data scale: the paper trains on filtered SWE-smith and evaluates on SWE-bench Verified / SWE-bench Pro. This first implementation uses a tracked synthetic Python issue-localization benchmark to make the environment runnable without massive repository downloads.
- Model scale: the paper uses Qwen2.5-Instruct 7B/14B/32B with GRPO. This implementation keeps a tiny symbolic GRPO policy for CPU smoke tests and adds Qwen2.5-1.5B-backed training-free and LoRA GRPO policies for GPU validation. The Qwen model is smaller than the paper's smallest reported 7B setting to fit the available budget.
- Tool implementation: the paper uses a Python language server such as Pyright. This implementation uses Python AST indexing for the same symbol-definition `jump` operation.
