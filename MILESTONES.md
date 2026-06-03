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

## Stop Justification
- Not stopped: the current turn submits one more package-validation job after script and milestone cleanup.
