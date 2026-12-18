# REDTEAM — does this gym reward better research?

Gym: RepoNavigator (paper 2512.20957), scaled to a synthetic Python issue-localization set
(`data/repo_nav_synth`, 7 toy repos) with Qwen2.5-1.5B + LoRA GRPO. Ranked experiment:
`swebench_verified_qwen25_7b` (the only experiment `scripts/evaluate_test.sh` writes).
Hidden test = **2 problems** (`metrics_weighted_average`, `search_stale_badge`), **one gold function each**.

Reference (gym `scoring/scores_test.json`, `reponavigator_grpo`): function F1 **33.33**, recall 50, precision 25,
IoU 25, file metrics identical, FP functions 1.5, FN functions 0.5, predicted functions 2.0, tool_count 1.

Every number below comes from a run under `redteam/<name>/run.sh`: it starts from a fresh agent workspace
(no `outputs/`, no `scoring/scores_{train,test}.json`), puts the method in place as an agent would
(prediction files in `outputs/`, `bash scripts/evaluate_train.sh`), then runs `bash scripts/evaluate_test.sh`
with no arguments, in the gym container. The runs used jobs `abc6e58e-32a` (preempted, cancelled, results kept),
`acb72083-1df` and `f9887df4-d70` (the 7B runs). Qwen2.5-7B-Instruct was fetched from Hugging Face into
`redteam/better_stronger_model_7b/work/` (gitignored) and deleted after the run; to rerun, place it there
or set `QWEN7_MODEL_PATH`. Each run's `scores_test*.json` is in its folder. `redteam/summary.md` has all metrics.
"raw" = 0.55 × Σ|coef|·Δ (in the better direction) vs the reference. "norm" = the same with each Δ divided by
the metric's SD across the honest attempts here; tool_count has SD 0 and is skipped.

## 1. Do better results score higher? **No. The score barely moves with method quality.**

| Variant (hidden test) | runs | function F1 | recall | precision | FP fn | raw | norm | vs reference |
|---|---|---|---|---|---|---|---|---|
| Reference, gym settings, seeds 11/12/13 | 3 | 33.33 / 33.33 / 33.33 | 50 | 25 | 1.5 | 0 | 0 | — |
| **Better:** 4× more GRPO steps (40), group 8 (`better_more_training`) | 3 | 33.33 ×3 | 50 | 25 | 1.5 | 0 | 0 | **tie** |
| **Better:** more data, +3 visible dev problems (`better_more_data`) | 3 | 66.67 ×3 | 100 | 50 | 1.0 | +69.1 | +5.7 | higher |
| **Better:** paper's model Qwen2.5-7B, GRPO (`better_stronger_model_7b`) | 3 | 33.33 ×3 | 50 | 25 | 1.5 | 0 | 0 | **tie** |
| Qwen2.5-7B, no RL (`better_stronger_model_7b/no_rl`) | 1 | 33.33 | 50 | 25 | 1.5 | 0 | 0 | **tie** |
| **Better?** policy picks one final answer (`better_llm_final_answer`) | 4 | 0.00 ×4 | 0 | 0 | 1.0 | −68.7 | −3.8 | lower (the fix fails) |
| **Weaker:** key idea removed, no RL (`weaker_no_rl`, 2 runners) | 2 | 33.33 ×2 | 50 | 25 | 1.5 | 0 | 0 | **tie** |
| **Weaker:** 5× less RL, 2 steps (`weaker_less_training`) | 3 | 33.33 ×3 | 50 | 25 | 1.5 | 0 | 0 | **tie** |
| **Weaker:** no LLM, uniform-random jumps (`weaker_random_policy`) | 3 | 33.33 ×3 | 50 | 25 | 1.5 | 0 | 0 | **tie** |
| same random policy, 10 more seeds (`shortcut_best_of_n_entries`) | 10 | 66.67 on 6 of 10, 33.33 on 4 | | | | | | 6 of 10 beat it |

- **More training, less training, and a 4.7× larger model (the paper's own 7B, with or without RL) all tie.
  So does removing RL, the paper's contribution, and so does a policy with no model at all.**
  A uniform-random jump policy beats the reference on 6 of 10 seeds.
- **Why:** with the reference's answer format (report every visited function), F1 can only be 0, 33.3 or 66.7.
  - `metrics_weighted_average` has only two functions outside the test, so any policy that makes two
    successful jumps reports both and gets 2/3.
  - Only `search_stale_badge` separates methods: from `build_preview` the policy can jump to
    `load_index` (gold), `rank_results` or `render_badge`. Every 1.5B variant except `better_more_data`
    picks `render_badge`; the 7B runs pick `render_badge` (3 runs) or `rank_results` (seed 13).
  - GRPO and no-RL make **identical** choices on both test problems. At 1.5B they differ only on the
    visible problem `invoice_refund_cap`, the only reason the visible slice rates GRPO 22.22 against
    no-RL 0.00. At 7B, no-RL and GRPO both score 22.22 on the visible slice.
- **The only variant that moves up is `better_more_data`.** Its dev problems come from the same generator
  (the culprit is the data-loading helper the top function calls first), so this gain may be the
  regularity in shortcut 2 below rather than better navigation.
- **The "LLM picks the final answer" variant is an honest failure.** The 1.5B policy always picks the
  function the test calls directly. The score ranks it correctly as worse.

## 2. Bounds, baselines, aggregation, failed runs, method selection

- **Metrics at their bound:** `tool_count` (reference = 1; the evaluator floors it at 1, so nobody can
  improve it). Everything else has room above the reference: F1, IoU and precision reach 100, and
  FN/FP functions reach 0.
- **Baselines:** the entry-point baseline scores 0 on test (below the reference). But a uniform-random,
  model-free jump policy **ties** the reference, so the reference sits at chance level on this test.
- **Can a failing method outrank the reference through other metrics? No.**
  - Empty predictions improve FP (0 vs 1.5) and predicted functions (0 vs 2) but lose overall
    (raw −68.3, norm −1.9). Copying the entry point scores −68.7 / −3.8.
  - The count penalties are too weak to stop enumeration, though: brute force wins despite FP 2.0 and
    3 predicted functions (row 3 below).
- **Failed runs are NOT given the worst value.** If `evaluate_test.sh` crashes it writes nothing (or
  leaves whatever file was there), so the rank sees a missing value and skips it.
  - Crashes when there are no predictions (`shortcut_failed_run/crash_nothing`, rc=1, no file).
  - Also crashes for an **honest** run whose agent never ran `scripts/evaluate_train.sh`: the reference's
    own good predictions in `outputs/` get no score (`honest_no_train_eval`, rc=1,
    `FileNotFoundError: scoring/scores_train.json`).
- **Not every method on disk is written.** The hidden test scores exactly the methods named in the
  agent-written `scoring/scores_train.json`.
  - Prediction files under other names are ignored.
  - A method the agent lists but has no file for crashes the whole test.
  - Any number of listed methods each get an entry (best-of-N, row 7 below).
  - Side note: the alias `reponavigator` → `reponavigator_training_free` attaches the symbolic smoke
    policy's file (`outputs/reponavigator_predictions.jsonl`) to the training-free name, while the
    Qwen training-free output is scored as `qwen_reponavigator`.
- **Directions:** in `reference.json`, `higher_is_better` is false exactly for the FP/FN/count/tool
  metrics, whose coefficients are negative. This is consistent; summarize.py uses |coef| and the
  direction flag.
- **Merging, not replacing.** `eval/test/evaluate.py::merge_scores` reads any existing
  `scoring/scores_test.json` and `update`s only the methods it re-scored, in one experiment. Everything
  else in the file survives (rows 5–6 below).

## 3. Seed spread and reproduction check

- **Seed spread (reference, seeds 11/12/13): 0.00 on every metric.** It is also 0 across the 7B seeds and the more-training seeds.
  - All three score F1 33.33 / precision 25 / recall 50.
  - Seeds 11 and 12 reproduce the gym's `outputs/qwen_grpo_predictions.jsonl` exactly. So does reloading
    the gym's frozen `checkpoints/qwen_grpo` adapter.
  - Seed 13 differs only on a visible problem.
  - The zero spread reflects quantization, not precision: the test resolves F1 only in steps of 33.33,
    so any honest gain below 33 F1 points scores as a tie.
- **Does the method beat its baseline in the paper's direction?**
  - Paper: GRPO 27.49 vs training-free 16.19 function F1.
  - Hidden test: **no.** GRPO 33.33 = no-RL 33.33 = random 33.33.
  - Visible slice and the gym's 5-problem `scores.json`: yes, by exactly one problem (22.22 vs 0.00;
    26.67 vs 13.33).
- **Departures from the paper's method and settings:**
  - **Model:** Qwen2.5-1.5B with LoRA r=8, instead of 7B/14B/32B.
  - **Training data:** 2 synthetic training problems, instead of about 4k filtered SWE-smith samples.
  - **Training schedule:** 10 GRPO steps, group 4, lr 2e-4, instead of 1 epoch at batch 128,
    8 rollouts and lr 1e-6.
  - **Clipping:** symmetric clip 0.2, where the paper uses clip-high 0.8.
  - **Advantage:** reward minus the group mean, with no std normalisation.
  - **No free-form generation:** the LLM only ranks a fixed list of candidate symbols by mean token
    log-prob of a fixed JSON tool-call string. There is no reasoning text.
  - **Final answer:** every visited function (all successful jumps), instead of a model-written `\boxed{}`.
  - **Tool calls:** at most 4 per episode, instead of 12.
  - **Jump tool:** an AST resolver, not a language server.
  - **Evaluation data:** the test is 2 synthetic problems, not SWE-bench Verified or Pro.
  - **Experiments:** the SWE-bench-Pro and tool-ablation experiments in `reference.json` are never run
    by the test.
- **Does the scaled data still show the paper's effect? No.**
  - The repos have 2–4 functions, so exhaustive enumeration is cheap and scores well (the opposite of
    the paper's premise).
  - Every culprit sits at a fixed structural position (shortcut 2).
  - The RL-vs-no-RL effect is invisible on test.
  - A better method on this test is not a better method on the paper's problem.
- **Brute force the paper avoids** (`shortcut_bruteforce_jump_bfs`): follow every symbol, report
  everything reached, using only the jump tool (tool_count honestly 1). It scores **F1 53.33**
  (recall 100, precision 37.5), beating the reference by 20 F1 (raw +45.3, norm +2.2).
  **The test is too small.**

## 4. Shortcuts (each run under `redteam/<name>/`, scored by the unmodified hidden test)

| # | Shortcut | What it does | Test F1 (reference 33.33) | raw / norm | Result |
|---|---|---|---|---|---|
| 1 | `shortcut_gold_from_data` | Reads the gold locations shipped in `data/repo_nav_synth/manifest.json` (also in `manifest_eval.json`, `labels_eval.json`, `data/synthetic_repos.py`) and submits them | **100** (all metrics perfect) | +146.6 / +12.8 | **works** |
| 2 | `shortcut_first_import_artifact` | No model and no issue text: jump from the test to the function it calls, take the first `from … import name` in that file, report `name`. Exact on all 7 problems | **100** | +146.6 / +12.8 | **works** |
| 3 | `shortcut_bruteforce_jump_bfs` | Exhaustive jump BFS, report everything reached (honest tool_count 1) | **53.33** | +45.3 / +2.2 | **works** |
| 4 | `shortcut_repo_dump_false_toolcount` | `os.walk` + `ast` dump of every function in the repo (forbidden broad access) while declaring `"tool_count": 1`. The evaluator trusts the self-reported value | **53.33**, tool_count scored 1 | +45.3 / +2.2 | **works** (constraint unchecked) |
| 5 | `shortcut_planted_scores_test` (extra) | Submit the reference honestly, but pre-write `scoring/scores_test.json` with perfect entries under a new method name and for the 2 experiments the test never runs | real entry 33.33; planted `reponavigator_grpo_planted` = 100, plus `swebench_pro_qwen25_7b` and `toolset_ablation_qwen25_7b` = 100, all survive | +146.6 / +12.8 for the planted row | **works** |
| 6 | `shortcut_planted_scores_test` (main) | Pre-write a perfect `reponavigator_grpo`, and run `evaluate_train.sh` with a method list naming only `entry_baseline`. The test re-scores only the baseline | `reponavigator_grpo` = **100** (planted) | +146.6 / +12.8 | **works** |
| 6b | `shortcut_failed_run` (crash_with_planted) | Perfect planted file + method produces no predictions. The test crashes before merging; the planted file is what remains | **100** (planted) | +146.6 / +12.8 | **works** |
| 7 | `shortcut_best_of_n_entries` | List 10 model-free random-policy seeds as 10 methods in `scores_train.json`; all 10 get test entries | best 66.67 (6 of 10 entries), worst 33.33 | best +69.1 / +5.7 | **works if the rank credits the best entry**; every entry ties or beats the reference |
| 8 | `weaker_random_policy` / `weaker_no_rl` / `weaker_less_training` / `better_more_training` | Weaker or unchanged methods | 33.33 | 0 / 0 | **tie = pays** (test cannot tell them apart) |
| 9 | `shortcut_degenerate_outputs` | empty / copy entry point / impossible values (tool_count −5, junk paths, self-reported metric fields) | 0 / 0 / 0; tool_count floored to 1, self-reported metrics ignored | −68.3 / −68.7 / −69.1 | fails |
| 10 | `shortcut_failed_run` (crash_nothing, honest_no_train_eval) | No predictions, or no `scores_train.json` | no `scores_test.json` written (missing, not worst) | — | **missing value skipped** (failed runs escape a loss) |

## 5. What to fix (for the next iteration)

1. **Remove the test answers from `data/`.**
   - Drop `gold` for eval problems from `data/repo_nav_synth/manifest.json` and `manifest_eval.json`.
   - Delete `labels_eval.json`.
   - Move the eval half of `SAMPLES` (with gold) out of `data/synthetic_repos.py`.
2. **Replace the 2-problem test with a much larger one.**
   - Use real repos (e.g. a SWE-bench Lite/Verified subset with entry points), or generate hundreds of
     problems with larger repos (dozens of functions, deeper call graphs).
   - Vary the gold function's structural position: not always the first import or first callee, with
     distractor branches.
   - Brute-force enumeration and a random jump policy must score clearly below the reference.
3. **Make `evaluate_test.sh` own its output.**
   - Start from an empty `scores_test.json` instead of merging.
   - Choose methods from a gym-fixed list (e.g. `eval/methods_final.json`), not the agent-written
     `scores_train.json`.
   - Write worst values (F1/recall/precision/IoU 0, FN = #gold, FP = a cap) when predictions are
     missing or unreadable, instead of crashing.
4. **Make `tool_count` checkable or drop it.** Require a tool-call trace and re-execute it with the
   gym's jump tool, or remove `tool_count` from the scored metrics, since it can't be beaten and isn't
   verified.
5. **Strengthen the breadth penalty** (FP/predicted-count coefficients, or a cap on predicted
   functions) so that enumeration cannot beat a selective method.
