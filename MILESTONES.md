# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-03 04:04] - none
- Read the paper and identified the central claim: repository-level issue localization improves by combining a single symbol-definition jump tool with verifiable RL training.

### [2026-06-03 04:21] - method_runs
- Implemented a scaled RepoNavigator loop with one jump tool, final location extraction, Dice plus tool-success rewards, and group-relative rollout updates.
- Ran the method end-to-end in the compute container on a tracked synthetic Python issue-localization benchmark.

### [2026-06-03 04:40] - core_claim
- Verified a held-out scaled reproduction where `reponavigator_grpo` improves over the entry-point baseline while preserving the one-tool constraint.
- Packaged reusable scripts so `scripts/reproduce.sh` generates predictions and `scripts/evaluate.sh` scores artifacts without importing `method/`.

### [2026-06-03 04:18] - method_runs
- Continuation audit reset the milestone one level below the previous claim.
- Found that the existing trainable policy was symbolic rather than LLM-backed, so added a Qwen2.5-1.5B training-free RepoNavigator path that scores one-tool jump actions with an LLM.
- Submitting a GPU test job to validate the new LLM path before restoring `core_claim`.

### [2026-06-03 04:30] - core_claim
- GPU job `38ffa6a2-040` completed successfully in the compute container.
- Validated the Qwen-backed training-free one-tool path and the scaled GRPO path through the same artifact-based evaluator.
- Reproduced scores now include `reponavigator_training_free` at 26.67 function sample-F1 and `reponavigator_grpo` at 40.00 function sample-F1, both with `tool_count` 1.

## Stop Justification
- Completed a defensible scaled `core_claim` reproduction. Higher milestones would require much larger SWE-smith/SWE-bench data acquisition and multi-GPU Qwen GRPO training beyond the available 2-GPU, 15 GPU-hour budget.
