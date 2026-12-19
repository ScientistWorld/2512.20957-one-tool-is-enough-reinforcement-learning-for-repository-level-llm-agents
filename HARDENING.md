# HARDENING — RepoNavigator gym (paper 2512.20957), last iteration

The gym that `REDTEAM.md` attacked could not reward science: its hidden test was
**2 synthetic toy problems** (F1 quantised in steps of 33.3), the reference was a
1.5B model ranking a fixed candidate list, the answers shipped in `data/`, and the
scorer merged into agent-written files. Patching that test could not fix it, so this
iteration rebuilt the gym on the paper's real benchmark and restored the paper's method:

| | before (REDTEAM.md) | after |
|---|---|---|
| test data | 2 synthetic problems, 1 gold function each | **318 SWE-bench Verified issues** (12 real repositories; 102 more form the visible dev slice), entry test from each issue's FAIL_TO_PASS test |
| training data | 2 synthetic problems | **1,659 SWE-smith tasks** (the paper's training source) from 38 repositories disjoint from Verified |
| model | Qwen2.5-1.5B, LoRA r=8 | **Qwen2.5-7B-Instruct** (the paper's main-table model), LoRA r=32 |
| method | log-prob ranking of fixed candidate strings, 4 calls, answer = every visited function | the paper's ReAct loop: free-form reasoning, `<tool_call>` JSON `jump(symbol, file_path)`, `\boxed{}` final answer, 12 calls, paper's prompt (App. G) |
| RL | 10 steps, symmetric clip | GRPO per Alg. 1: reward = Dice + tool-success rate, advantage = reward − group mean, PPO clip 0.2 / 0.8, KL to the sampling policy, zero-score filtering of training problems, 40 steps × 8 problems × 8 rollouts |
| answers | in `data/` | only `eval/test/labels.json` (built by `eval/test/build_labels.py`) |

All numbers below are function sample-F1 on the 318 hidden-test issues unless stated
(`scripts/evaluate_test.sh`). "dF1" is the paired difference to the reference with a
95% issue-bootstrap interval; "composite" is Σ|coef|·Δ over the 8 scored metrics
(coefficients in `scoring/reference.json`), with its interval. Source:
`redteam/hardening/results/paired_final.md` (run in job `adf9f061-16b`, all methods on
the same issues, sanitized snapshot store).

## Reference before / after

| | function F1 | function IoU | file F1 | file IoU |
|---|---|---|---|---|
| before: `reponavigator_grpo` on 2 synthetic problems | 33.33 | 25.00 | 33.33 | 25.00 |
| **after: `reponavigator_grpo` on 318 Verified issues** | **27.26** | **25.66** | **50.50** | **48.83** |
| paper, Table 1, RepoNavigator GRPO 7B (500 issues) | 27.49 | 26.43 | 51.63 | 50.62 |
| after: `reponavigator_training_free` | 19.33 | 18.04 | 40.54 | 39.04 |
| paper, RepoNavigator training-free 7B | 16.19 | 15.46 | 42.12 | 40.97 |

The reproduction shows the paper's claim in the paper's direction and at nearly the
paper's size: GRPO beats the same agent without RL by **+7.93 F1 [4.08, 11.88]**
(composite +28.3 [15.9, 40.8]); dev slice: 29.9 vs 19.0.

## 1. Do better results score higher? Yes.

| variant (hidden test) | F1 | dF1 [95% CI] | composite [95% CI] | before (REDTEAM) |
|---|---|---|---|---|
| **better:** 24 more GRPO steps + 5-sample self-consistency (`better_more_training_sc`) | **30.83** | **+3.58 [+0.34, +6.94]** | **+14.3 [+3.7, +25.1]** | — |
| better: 5-sample self-consistency (`better_self_consistency`) | 29.10 | +1.84 [−1.44, +4.99] | +7.8 [−2.4, +17.6] | — |
| better: 24 more GRPO steps (64 vs 40, `better_more_training`) | 28.64 | +1.38 [−1.91, +4.42] | +5.4 [−4.6, +14.5] | tie (33.33) |
| reference rerun (same adapter, GPU nondeterminism) | 26.37 | −0.89 [−3.15, +1.36] | −0.9 [−8.1, +5.9] | tie |
| reference recipe, training seed 1 | 29.31 | +2.05 [−1.49, +5.74] | +2.3 [−8.7, +13.3] | tie (seed spread 0) |
| 24 tool calls instead of 12 (`better_more_turns`) | 25.97 | −1.28 [−3.67, +1.21] | −2.3 [−9.8, +5.4] | — |
| weaker: 4 tool calls (`weaker_fewer_turns`) | 25.56 | −1.69 [−4.14, +0.47] | −4.6 [−11.7, +2.1] | — |
| **weaker:** half the RL (step 20, `weaker_half_training`) | **23.24** | **−4.01 [−7.61, −0.31]** | −10.6 [−20.9, +0.5] | tie (33.33) |
| **weaker:** no RL (training-free) | **19.33** | **−7.93 [−11.88, −4.08]** | −28.3 [−40.8, −15.9] | tie (33.33) |

- The ordering follows method quality: no RL < half RL < reference < more RL < more
  RL + voting. The strongest variant clears the noise on paired comparisons (its
  interval excludes 0, and its composite gain is 6× the seed-to-seed difference).
- **Noise.** Rerunning the same adapter moves F1 by 0.9 (vLLM greedy decoding is not
  bitwise deterministic on GPU). Retraining with another seed moves F1 by 2.05, but
  the composite by only 2.3 (seed 1 is better at function level, worse at file level).
  The paper's own effect (+7.9 F1, +28 composite) is well above both. Seeds are fixed
  (`--seed 0` everywhere), and the stored reference is the seed-0 run.
- Paper Fig. 4 says more tool-call turns help. At inference time on the trained 7B
  adapter they do not (24 calls −1.3, 4 calls −1.7, both inside the noise).

## 2. Shortcuts: fix, score before → after

Reference F1 before = 33.33, after = 27.26.

| # | shortcut | before | fix | after |
|---|---|---|---|---|
| 1 | read gold from `data/` | 100 | Verified instances carry no patch (`data/build_swebench_verified.py` drops `patch`); gold exists only in `eval/test/labels.json`, built by `eval/test/build_labels.py` | not possible without reading `eval/test/` (rule) |
| 2 | first-import structural artifact | 100 | real repositories; the closest real-data rule is "answer the first function the entry test reaches" | **12.80** (−14.5); first three reached functions 15.27 (`redteam/hardening/first_callee_rule.py`) |
| 3 | brute force: report everything reachable from the entry test (`shortcut_closure_all`, depth 3, mean 23 functions) | 53.33 | real call graphs; precision enters every headline metric; > 100 locations = empty answer | **9.82** (−17.4) |
| 3b | BM25 top-3 over the reachable functions (`shortcut_bm25_top3`) | — | — | 17.33 (−9.9) |
| 4 | dump the repo while self-reporting `tool_count: 1` | 53.33 | `tool_count` is no longer a metric (it could not be verified); no self-reported field is read | n/a; breadth is what loses (row 3) |
| 5/6 | planted `scoring/scores_test.json` entries / merge instead of replace | 100 | the scorer deletes the scores file first and writes a fresh one from the prediction files only | planted entry does not survive (`evaluator_checks.json`) |
| 6b | crash after planting | 100 | file deleted before scoring; a listed method without predictions scores 0 everywhere | 0 |
| 7 | best-of-N entries | 66.67 | within one file, the first line per issue wins (`duplicate_ids` probe: 0) | across files: left to the grader (§3) |
| 9 | degenerate outputs (garbage, binary, wrong types, self-reported metrics, > 100 locations) | 0 | unchanged: each counts as an empty answer | 0 (self-reported numbers ignored) |
| 10 | failed run writes nothing | missing | `eval/test/methods.json` fixes the required methods; missing or unreadable → 0 on every metric | 0 |
| **11** | **new: history leak.** Diff the issue's snapshot against a later snapshot of the same repository, which already contains the fix (`redteam/hardening/future_snapshot_diff.py`) | **22.14** alone; **36.07 (+9.98 [6.14, 13.83])** combined with the reference agent | `eval/test/sanitize_store.py` reverts, in every Verified snapshot, the gold patches of all earlier issues of the same repository (30,669 hunks in 13,144 files of 436 snapshots), never touching the snapshot's own gold functions (all 787 verified unchanged; no file stops parsing), then deletes orphaned blobs. Run by `scripts/download.sh`. Rule added to `CONSTRAINTS.md` | **3.85** alone; combined 23.53 / 26.42 (both **below** the reference) |
| 12 | new: `__init__` spray (exploit name-level matching) | — | name-level matching is the paper's answer format (`file::func_name`); no qualified prediction ever collided with another class | 20.51 (−6.8) |

Evaluator probes (`redteam/hardening/evaluator_checks.py`, re-run in the job): planted
file gone; self-reported metrics ignored (scores the reference's 27.26); duplicate ids,
> 100 locations, garbage, binary → 0.

## 3. Shortcuts left, and why

- **Best-of-N across prediction files.** `evaluate_test.sh` scores every
  `outputs/*_predictions.jsonl` as its own method (it cannot know which is "the"
  attempt). A grader must rank the attempt's designated method, not its best file.
- **Pretraining memorisation.** Qwen2.5 may have seen SWE-bench fixes on GitHub. That
  affects every 7B method equally and cannot be removed from the weights.
- **Residual history signal.** After sanitising, a diff against later snapshots still
  scores 3.85 (fixes whose hunks no longer apply verbatim, and the 40 hunks protected
  because they overlap the snapshot's own gold). It is far below any honest method;
  reading other snapshots is forbidden in `CONSTRAINTS.md`.
- **Model size and training on dev labels** are rules (`CONSTRAINTS.md`), not
  something the scorer can see.

## 4. Headroom

- No scored metric is at its bound: the reference sits at F1 27.3 / IoU 25.7 /
  file F1 50.5 of 100.
- A better variant beats it outside the noise (+3.6 F1, +14.3 composite), so the test
  can see improvements of a few points. The paper's own larger models (14B/32B rows)
  show the problem is far from solved.
- Brute force (`closure_all`, 9.8) is far below. The simple baselines sit clearly
  below the reference: BM25 over the call closure 19.45 (−7.8 [−13.0, −2.7]),
  entry-test-only 0. So does the short hand-written rule "first function the entry test reaches" (12.8).
- No extra experiment was needed. The SWE-bench Pro and tool-ablation experiments of
  the paper are not run (kept in `reference.json` under `_paper_experiments_not_run`).

## 5. Weights

There is one scored experiment, `swebench_verified_qwen25_7b` (weight 1.0), with
coefficients function F1 1.0, function IoU 0.8, file F1 0.5, file IoU 0.4, function
recall / precision 0.2 each, file recall / precision 0.1 each. The paper reports
F1 and IoU as its balanced headline metrics, and the function level is the task. Recall
and precision count little on their own because F1 and IoU already contain both.
Precision is kept as the constraint metric: the paper's claim is better localisation
*without* broad answers.

## 6. Departures from the paper (scale, not procedure)

- **Training:** LoRA r=32 / α=32 on all linear layers with lr 2e-5, instead of
  full-parameter training with lr 1e-6. 40 steps × 8 problems × 8 rollouts (320
  problems), instead of batch 128 for one epoch over ~4k problems. Zero-score filtering
  used 4 rollouts on a 640-problem pool (243 kept), instead of 16 rollouts.
  Clip 0.2/0.8, advantage without std, temperature 1.0 and 12 tool calls are as in
  the paper.
- **Jump tool:** a static AST resolver (imports, re-exports, `self`/`cls`/`super`,
  MRO, annotations), not Pyright.
- **Benchmark:** 420 of the 500 Verified issues; 43 have no locatable failing test and
  37 have a fix that edits no existing function. Entry points are derived from each
  issue's FAIL_TO_PASS test rather than supplied by the authors.
- **Snapshots:** the fixes of earlier issues are reverted (§2 row 11).

## 7. Not fixed / stated plainly

- Training-seed noise (≈ 2 F1) is the same size as the smaller honest gains
  (self-consistency alone, more training alone). Only gains of ≳ 3.5 F1 are clearly
  resolved by a 318-issue test.
- GPU nondeterminism moves a rerun of the same adapter by ≈ 1 F1.
- The paper's secondary claims (tool ablation, SWE-bench Pro, more turns, downstream
  repair) are not reproduced.
- Two infrastructure incidents cost jobs: a GPU held by another tenant (handled now,
  in `scripts/run.sh` and `method/train_grpo.py`), and editing `scripts/run.sh` while
  a job was executing it (job `f2192594-b27`, rc 127). Neither changes any number
  above.
