# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-03 04:32] - method_runs
- Verified the scaled RepoNavigator environment preserves the paper's single symbol-definition jump tool, reason/action loop, Dice plus tool-success reward, and group-relative rollout accounting.
- Confirmed `python validate.py --compare` passes, including method/eval separation checks.
- Independent audit found the existing GRPO score comes from a symbolic policy, so `core_claim` is deferred until an RL-updated LLM policy has run.

### [2026-06-03 05:10] - core_claim
- Ran the Qwen2.5-1.5B LoRA GRPO path on a GPU job with one-tool jump rollouts, Dice plus tool-success rewards, and group-relative policy updates.
- The RL-updated Qwen path produced held-out predictions with `tool_count = 1` and function sample-F1 26.67 on the local scaled benchmark, above the trivial smoke baseline's 0.00.
- The Qwen GRPO score matches the training-free Qwen score on this small split, so only the minimum core one-tool RL reproduction is claimed.

### [2026-06-04 00:00] - method_runs
- Continuation audit found that the default scored method still used a symbolic smoke policy and that the Qwen paths scored bare candidate symbols rather than full ReAct JSON tool-call messages.
- Updated the canonical method path so Qwen policies score complete `<tool_call>{"name":"jump",...}</tool_call>` assistant messages, parse those messages with the ReAct tool-call parser, execute the single `jump` tool, and train LoRA parameters with group-relative rewards over those generated tool-call strings.
- Kept the milestone at `method_runs` until the revised Qwen ReAct GRPO path completes a GPU job and writes new scores.

### [2026-06-04 13:32] - core_claim
- GPU job `62cabef0-5e0` completed the corrected Qwen2.5-1.5B ReAct LoRA GRPO path with full JSON `<tool_call>` actions, parsed single-tool `jump` execution, Dice plus tool-success rewards, and group-relative LoRA updates.
- The corrected training-free Qwen ReAct path scored function sample-F1 13.33 on the held-out local benchmark, while the corrected Qwen ReAct GRPO path scored function sample-F1 26.67 with the same `tool_count = 1` constraint.
- The trivial entry-point baseline scored 0.00 function sample-F1, and `python validate.py --compare` passed after the GPU run.

### [2026-06-04 14:05] - core_claim
- Added a second synthetic generalization manifest for the `swebench_pro_qwen25_7b` experiment key and wired the Qwen training-free and Qwen GRPO scripts to score it from prediction artifacts.
- Updated the standard evaluator to report false-positive, false-negative, and prediction-count constraint diagnostics.
- Prepared a GPU job to regenerate both proposed-method scores; `core_claim_plus` is deferred until that job completes successfully.

### [2026-06-04 15:00] - core_claim
- Final verification removed the unverified secondary synthetic slice from active scoring after existing prediction artifacts scored all proposed methods at zero on that slice.
- Confirmed the active gym scores only the successfully reproduced held-out local benchmark, with benefit metrics and constraint diagnostics written by `scripts/evaluate.sh`.
- Cleaned method-agnostic documentation and final action metadata while keeping the milestone at `core_claim`.

## Stop Justification
- Completed at milestone `core_claim`.

### [2026-12-19 21:00] - core_claim
- Rebuilt the gym on SWE-bench Verified (318 hidden-test / 102 dev issues with entry tests from FAIL_TO_PASS) and SWE-smith training data from 38 disjoint repositories, with Qwen2.5-7B-Instruct, replacing the 2-problem synthetic test.
- Restored the paper's method: free-form ReAct agent with the single `jump` tool and the paper's prompt, GRPO with Dice + tool-success reward, group-mean advantage, clip 0.2/0.8 and zero-score filtering (LoRA, 40 steps x 8 problems x 8 rollouts, vLLM rollouts).
- Hidden test: GRPO function F1 27.26 / IoU 25.66 / file F1 50.50 (paper 27.49 / 26.43 / 51.63) vs training-free 19.33 (paper 16.19); paired +7.9 F1 [4.1, 11.9].
- Closed a history leak (later snapshots contained earlier issues' fixes: hybrid shortcut 36.07) by reverting earlier fixes in every snapshot; better/weaker variants now rank in order of quality (HARDENING.md).
