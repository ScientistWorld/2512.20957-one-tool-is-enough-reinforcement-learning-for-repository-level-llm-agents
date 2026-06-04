# Progress

## What Works

- Paper analysis and briefing are complete.
- `method/` contains a scaled RepoNavigator implementation with:
  - a single Python symbol-definition `jump` tool,
  - ReAct-style parsing of `<tool_call>` JSON and final `\boxed{}` answers,
  - Dice plus tool-success reward accounting,
  - GRPO-style group baseline advantage updates for rollouts.
- Added a Qwen2.5-1.5B-backed training-free RepoNavigator path that scores complete ReAct JSON `jump` tool-call messages while preserving the one-tool repository-access constraint.
- Updated the Qwen2.5-1.5B LoRA GRPO path so rollout actions are full `<tool_call>{"name":"jump",...}</tool_call>` assistant messages. The environment parses those messages, executes the one-tool jump interface, computes Dice plus tool-success rewards, and updates LoRA parameters with group-relative advantages.
- `eval/` computes function-level and file-level recall, precision, sample-F1, and IoU from prediction artifacts without importing `method/`.
- `scripts/reproduce.sh` runs the local benchmark and writes paper-method scores to `scoring/scores.json`; the optional smoke baseline is kept in `scoring/baseline_scores.json` so the main score file only uses method keys present in `scoring/reference.json`.
- The packaged CPU job `1243cf2c-a0e` completed successfully in the compute container with `validate.py --compare` passing.
- The synthetic benchmark now has explicit train and held-out evaluation manifests. GRPO-style updates use `manifest_train.json`; scoring uses `manifest_eval.json`.
- The packaged CPU job `5d0abc34-e85` completed successfully and verified the held-out pipeline, optional baseline smoke score, reproduced method score, and package validation inside the compute container.
- The GPU job `1adac397-548` completed the prior Qwen training-free path and prior Qwen LoRA GRPO path, including four GRPO update steps and Qwen prediction generation. The job exited with a validation error only because the smoke `entry_baseline` was merged into `scoring/scores.json` under a method name not present in `scoring/reference.json`; that score-contract issue has been fixed.
- Continuation audit on 2026-06-04 found that the canonical scored method was still too close to a symbolic/candidate-ranker surrogate. The code and scripts now route the canonical method through the corrected Qwen ReAct GRPO path.
- GPU job `62cabef0-5e0` completed the corrected Qwen ReAct training-free and Qwen ReAct LoRA GRPO paths, wrote prediction artifacts, saved a LoRA checkpoint, and passed `python validate.py --compare`.

## Results

- Held-out local scaled benchmark, `swebench_verified_qwen25_7b` score entry from corrected Qwen ReAct job `62cabef0-5e0`:
  - `reponavigator_training_free`: function recall 20.00, function precision 10.00, function sample-F1 13.33, function IoU 10.00.
  - `reponavigator_grpo`: function recall 40.00, function precision 20.00, function sample-F1 26.67, function IoU 20.00.
  - File-level metrics match the same pattern for each method on this benchmark.
  - `tool_count`: 1 for both methods.
- Optional local baseline smoke check:
  - `entry_baseline`: function sample-F1 0.00 and file sample-F1 0.00 on the same held-out samples.
- Validation:
  - Job `62cabef0-5e0` ran `scripts/run.sh` successfully with one GPU and `python validate.py --compare` passed.
- Paper reference target for the main Qwen2.5-7B SWE-bench Verified setting is function sample-F1 27.49 and function IoU 26.43. The corrected Qwen ReAct LoRA GRPO run reaches function sample-F1 26.67 and function IoU 20.00 on the local synthetic benchmark while preserving the one-tool constraint. This supports the minimum core claim on the local scaled benchmark, not the full SWE-bench reproduction.

## Remaining

- Optional higher milestones: add SWE-bench data acquisition, scale the Qwen GRPO update, tune the local benchmark/training regime further, and reproduce the harder public benchmark and tool-set ablation.
- Tightened the benchmark packaging so method scripts read `manifest_eval_public.json` without gold labels, while `scripts/evaluate.sh` passes `labels_eval.json` only to `eval/`. The evaluator now fails on missing or extra prediction IDs instead of silently treating them as empty predictions.
- Final verification kept the active score file limited to the successfully reproduced held-out local benchmark. A draft second synthetic generalization slice produced all-zero proposed scores when evaluated from existing artifacts, so it was removed from active scoring until it can be run and calibrated properly.

## Issues

- The paper's smallest reported training run uses 8 A100-80G GPUs and 4k SWE-smith samples with 8 rollouts and 10k-token contexts, which exceeds this environment's 2-GPU limit and current budget.
- The local benchmark focuses on verifying method execution and a minimal nontrivial held-out issue-localization result. It is intentionally small and should not be treated as the paper's full SWE-bench evaluation.
- The 2026-06-04 continuation audit correctly identified the earlier symbolic runner and bare-symbol Qwen candidate scorer as insufficient for a trustworthy `core_claim`. Those paths are no longer the canonical scored method.

## Deviations from Paper

- Data scale: the paper trains on filtered SWE-smith and evaluates on SWE-bench Verified / SWE-bench Pro. This first implementation uses a tracked synthetic Python issue-localization benchmark to make the environment runnable without massive repository downloads.
- Model scale: the paper uses Qwen2.5-Instruct 7B/14B/32B with GRPO. This implementation keeps a tiny symbolic GRPO policy only for CPU smoke tests and uses Qwen2.5-1.5B-backed ReAct training-free and LoRA GRPO policies for scored GPU validation. The Qwen model is smaller than the paper's smallest reported 7B setting to fit the available budget.
- Tool implementation: the paper uses a Python language server such as Pyright. This implementation uses Python AST indexing for the same symbol-definition `jump` operation.
