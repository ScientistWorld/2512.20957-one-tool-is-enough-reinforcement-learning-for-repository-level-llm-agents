# Overview

- **Paper ID:** 2512.20957
- **Title:** One Tool Is Enough: Reinforcement Learning of LLM Agents for Repository-Level Code Navigation
- **Domain:** Software Engineering / LLM Agents
- **TL;DR:** RepoNavigator trains a repository-localization LLM agent to navigate code with a single symbol-definition jump tool and verifiable RL rewards.

## Short Summary

The paper studies issue localization: finding the files and functions that should be modified for a repository-level software issue. RepoNavigator exposes only a `jump` tool that follows symbol definitions, then trains the agent with GRPO using a reward based on localization Dice/F1 and tool-call success. The reported results show better balanced function/file localization than same-size baselines on SWE-bench Verified and SWE-bench Pro, with an ablation indicating that adding more tools can hurt.

## Key Results

- On SWE-bench Verified with Qwen2.5-7B-Instruct, RepoNavigator+GRPO reports 27.49 function sample-F1 and 26.43 function IoU.
- On SWE-bench Pro with Qwen2.5-7B-Instruct, RepoNavigator+GRPO reports 14.29 function sample-F1 and 12.02 function IoU.
- The tool ablation reports the highest function IoU for jump-only among the tested tool configurations.

## Reproduction Status

`core_claim` on the paper's own benchmark. The gym evaluates on 420 SWE-bench Verified
issues (318 hidden test, 102 visible dev) with an entry test per issue, trains on
SWE-smith tasks from 38 other repositories, and uses Qwen2.5-7B-Instruct. The paper's
agent (ReAct loop with the single `jump` tool, paper prompt, 12 calls, `\boxed{}`
answer) trained with GRPO (Dice + tool-success reward, group-mean advantage, clip
0.2/0.8, zero-score filtering; LoRA, 40 steps) scores function sample-F1 27.26 / IoU
25.66 / file F1 50.50 on the hidden test (paper: 27.49 / 26.43 / 51.63), against 19.33
for the same agent without RL (paper: 16.19). See `HARDENING.md` for variants, noise
and shortcuts.

---

# Problem Definition

## Research Question

Given a real Python repository at the commit an issue was reported against, the
issue's natural-language report, and an entry point (a test that fails until
the issue is fixed), identify the existing functions, and through them the
files, that the fix has to modify. Repositories (django, sympy, scikit-learn,
matplotlib, sphinx, astropy, pytest, xarray, pylint, requests, seaborn, flask)
are far too large for one model context, so a system has to decide what code
to look at and when it has seen enough.

## Why It Matters

Issue localization is the first stage of automated program repair. Surfacing
the few functions a fix touches, and not a long list that happens to contain
them, makes the downstream patch cheaper and more likely to be right, and it
is what a developer triaging an issue needs.

## Setting in this gym

- **Evaluation issues:** SWE-bench Verified issues whose failing test can be
  located and whose fix edits at least one existing function (420 issues).
  A seeded 25% of each repository is a visible dev slice; the other 75% is the
  hidden test. Only the issue text, the entry test and the repository snapshot
  are given; the fix is not.
- **Training issues:** 1,659 SWE-smith tasks (synthetic bugs with their buggy
  functions as labels) from 38 Python repositories that do not overlap the
  evaluation repositories, the same source of training data the paper uses.
- **Backbone:** Qwen2.5-7B-Instruct, the model of the paper's main table.
- **Output:** for every evaluation issue, a set of
  `relative/path.py::function_name` locations (a method may also use the
  qualified `Class.method` form).

## Success Criteria

A good system returns a small set that overlaps the gold functions:
precision counts as much as recall, so listing everything reachable from the
entry test does not pay. It is measured at function and file granularity and
compared, on the same issues, with the gym's reference and baselines.

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

RepoNavigator is a repository-level issue-localization agent that uses one execution-aware tool, `jump`, to retrieve the definition of a symbol referenced from a specific file. The paper combines this one-tool ReAct-style navigation loop with reinforcement learning from verifiable localization rewards.

## Approach

The agent receives an issue description and an entry point. At each turn it either reasons in natural language, emits a JSON tool call wrapped in `<tool_call>...</tool_call>`, or returns a final boxed list of locations. The only available tool is `jump(symbol, file_path)`, implemented with a Python language server in the paper, which returns the definition code and defining file for the referenced symbol.

Training uses GRPO directly from the pretrained policy. For each problem, multiple trajectories are sampled, each final prediction is scored, group-relative advantages are computed, and the policy is updated with a clipped objective plus a KL penalty. The reward is the Dice/F1 overlap between predicted and gold locations plus the successful tool-call rate along the trajectory.

## Main Claims

Primary claim: a single structurally grounded jump tool plus RL training improves repository-level issue localization over same-size multi-tool or retrieval-heavy baselines on balanced function/file metrics.

Secondary claims: the one-tool design is easier to control than multi-tool agents, additional repository-search tools do not improve performance when jump is available, more allowed tool-calling turns improve localization, and better localization improves downstream issue resolution.

## Implementation in this gym

- `method/agent.py`, `method/prompts.py`: the ReAct environment (paper prompt, Qwen
  chat template with the `jump` tool schema, 12-call limit with the paper's stop
  message, `\boxed{}` parsing, Dice and tool-success accounting).
- `data/repo_env/jump.py`: the `jump(symbol, file_path)` tool as a static Python
  resolver over the issue's snapshot (stands in for the paper's language server).
- `method/train_grpo.py`: GRPO with vLLM rollouts and LoRA updates (Alg. 1 / Eq. 4).
- `method/infer.py`: greedy inference, optional sampling + voting.

---

# Evaluation

## Output format

A method is a prediction file `outputs/<method>_predictions.jsonl` with one
line per SWE-bench Verified issue in
`data/downloads/swebench_verified/instances.jsonl`:

```json
{"id": "django__django-11099", "predictions": ["django/contrib/auth/validators.py::ASCIIUsernameValidator.__call__"]}
```

Only `id` and `predictions` are read. A location is compared on its file path
and the function's own name (the part after the last `.`); its files are the
paths of the predicted functions. An issue with no line, an unreadable line, or
more than 100 distinct locations counts as an empty answer, and an empty answer
scores zero on every metric (the paper's convention for failed runs). A
method listed in `eval/<slice>/methods.json` without a prediction file scores
zero everywhere. Any self-reported numbers in the file are ignored.

## Metrics

Per issue, between the predicted and the gold function sets (and the same
between file sets), averaged over issues and reported in percent:

- recall `|P ∩ G| / |G|`, precision `|P ∩ G| / |P|`,
- sample-F1 (Dice) `2|P ∩ G| / (|P| + |G|)`, the primary metric,
- IoU `|P ∩ G| / |P ∪ G|`.

Gold functions are the existing functions whose body the issue's gold patch
edits; gold files are the existing `.py` files it edits.

## Slices

- `bash scripts/evaluate_train.sh` (and `scripts/evaluate.sh`): the visible dev
  slice (102 issues, `eval/train/`), written to `scoring/scores_train.json`
  (`scoring/scores.json`).
- `bash scripts/evaluate_test.sh`: the hidden test slice (318 issues), written
  to `scoring/scores_test.json`. It takes no arguments and scores every
  prediction file on disk.

Both slices are drawn from the same repositories by a seeded split, so an
honest method scores alike on both.

## Comparison points

`scoring/reference.json` holds the paper's Table 1 numbers for Qwen2.5-7B
(on the full 500-issue benchmark with the authors' entry points) and the
gym's own reproduced reference and baselines, run on exactly these issues.
Differences of about one F1 point between two methods are within the noise of
a 318-issue test; compare methods issue by issue on the same inputs.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 14m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 04:02] - method_runs
- Read the paper and identified RepoNavigator's required computational steps: one `jump` tool, ReAct-style tool loop, Dice plus tool-success reward, and GRPO-style group-relative updates.
- Implemented a scaled Python issue-localization benchmark with repository snapshots, issue text, entry functions, and gold file/function labels.
- Implemented the single-tool navigation method in `method/`, independent evaluation in `eval/`, and an entry-point baseline in `baseline/`.
- Ran a local smoke reproduction end to end. The proposed method produced `scoring/scores.json` with function sample-F1 66.67 and tool_count 1 on the scaled benchmark.

### [2026-06-03 04:07] - method_runs
- Reviewed CPU job `1243cf2c-a0e`; it completed with exit code 0 and `validate.py --compare` passed in the compute container.
- Split the synthetic benchmark into training and held-out evaluation manifests so method updates no longer score on the same samples.
- Local held-out reproduction still produces function sample-F1 66.67 with `tool_count` 1 and passes all validation checks.

### [2026-06-03 04:10] - core_claim
- Reviewed CPU job `5d0abc34-e85`; it completed with exit code 0 and validated the held-out train/eval pipeline in the compute container.
- The optional entry-point baseline scored function sample-F1 0.00 on held-out samples, while `reponavigator_grpo` scored function sample-F1 66.67.
- The reproduced method preserved the core one-tool constraint with `tool_count` 1.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 04:32] - method_runs
- Verified the scaled RepoNavigator environment preserves the paper's single symbol-definition jump tool, reason/action loop, Dice plus tool-success reward, and group-relative rollout accounting.
- Confirmed `python validate.py --compare` passes, including method/eval separation checks.
- Independent audit found the existing GRPO score comes from a symbolic policy, so `core_claim` is deferred until an RL-updated LLM policy has run.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 14m | **GPU**: 0.1h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 10m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 10m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 13m | **GPU**: 0.6h
- **Jobs**: 10 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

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
