# Progress

## What Works

- Paper analysis and briefing are complete.
- `method/` contains a scaled RepoNavigator implementation with:
  - a single Python symbol-definition `jump` tool,
  - ReAct-style parsing of `<tool_call>` JSON and final `\boxed{}` answers,
  - Dice plus tool-success reward accounting,
  - GRPO-style group baseline advantage updates for rollouts.
- Added and GPU-validated a Qwen2.5-1.5B-backed training-free RepoNavigator path that scores valid next-symbol jump actions with an LLM while preserving the one-tool repository-access constraint.
- Added a pending Qwen2.5-1.5B LoRA GRPO path that samples jump-tool actions, executes the one-tool environment, computes Dice plus tool-success rewards, and updates the LLM policy with group-relative advantages.
- `eval/` computes function-level and file-level recall, precision, sample-F1, and IoU from prediction artifacts without importing `method/`.
- `scripts/reproduce.sh` runs the local benchmark and writes `scoring/scores.json`; `scripts/run.sh` now additionally runs the Qwen training-free and Qwen GRPO paths when the local Qwen model is available.
- The packaged CPU job `1243cf2c-a0e` completed successfully in the compute container with `validate.py --compare` passing.
- The synthetic benchmark now has explicit train and held-out evaluation manifests. GRPO-style updates use `manifest_train.json`; scoring uses `manifest_eval.json`.
- The packaged CPU job `5d0abc34-e85` completed successfully and verified the held-out pipeline, optional baseline smoke score, reproduced method score, and package validation inside the compute container.

## Results

- Held-out local scaled benchmark, `swebench_verified_qwen25_7b` score entry:
  - `reponavigator_training_free`: function recall 40.00, function precision 20.00, function sample-F1 26.67, function IoU 20.00.
  - `reponavigator_grpo`: function recall 60.00, function precision 30.00, function sample-F1 40.00, function IoU 30.00.
  - File-level metrics match the same pattern for each method.
  - `tool_count`: 1 for both methods.
- Optional local baseline smoke check:
  - `entry_baseline`: function sample-F1 0.00 and file sample-F1 0.00 on the same held-out samples.
- GPU validation:
  - Job `38ffa6a2-040` ran `scripts/run.sh` successfully with one GPU and `python validate.py --compare` passed.
- Paper reference target for the main Qwen2.5-7B SWE-bench Verified setting is function sample-F1 27.49 and function IoU 26.43. The local numbers are on a similar metric scale after adding harder held-out distractor cases, but they are not directly comparable because this run uses a small synthetic benchmark.

## Remaining

- Run the newly added Qwen LoRA GRPO job and replace the current symbolic-policy `reponavigator_grpo` score with an RL-updated LLM score.
- Claim `core_claim` only if the Qwen GRPO run completes and supports the central one-tool RL localization claim on the held-out benchmark while preserving `tool_count = 1`.
- Optional higher milestones after that: add SWE-bench data acquisition, scale the Qwen GRPO update, and reproduce the tool-set ablation.

## Issues

- The paper's smallest reported training run uses 8 A100-80G GPUs and 4k SWE-smith samples with 8 rollouts and 10k-token contexts, which exceeds this environment's 2-GPU limit and current budget.
- The local benchmark focuses on verifying method execution and a minimal nontrivial held-out issue-localization result. It is intentionally small and should not be treated as the paper's full SWE-bench evaluation.

## Deviations from Paper

- Data scale: the paper trains on filtered SWE-smith and evaluates on SWE-bench Verified / SWE-bench Pro. This first implementation uses a tracked synthetic Python issue-localization benchmark to make the environment runnable without massive repository downloads.
- Model scale: the paper uses Qwen2.5-Instruct 7B/14B/32B with GRPO. This implementation keeps a tiny symbolic GRPO policy for CPU smoke tests and adds a Qwen2.5-1.5B-backed training-free policy for GPU validation. The Qwen model is smaller than the paper's smallest reported 7B setting to fit the available budget.
- Tool implementation: the paper uses a Python language server such as Pyright. This implementation uses Python AST indexing for the same symbol-definition `jump` operation.
