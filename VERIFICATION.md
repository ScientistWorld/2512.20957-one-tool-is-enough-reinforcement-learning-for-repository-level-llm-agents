# Verification Report

## Initial Assessment

The workspace claimed `core_claim` from a completed GPU run of the Qwen2.5-backed ReAct/GRPO path on the local held-out benchmark. The core claim was justified at scaled scope: the proposed method artifact improved over the training-free Qwen path and the trivial baseline while preserving the one-tool repository-access constraint, and `python validate.py --compare` passed.

The workspace also contained stale metadata for an attempted secondary synthetic generalization slice. That slice had not completed as a verified job and existing prediction artifacts scored the proposed methods at zero on it, so it was not ready to be part of active gym scoring.

## Issues Found

- Critical: `action.yaml` still requested a new GPU submission for an unverified secondary slice. Leaving this active would make the final verifier submit work instead of closing the verified `core_claim` gym.
- Critical: the active scoring/docs referenced the unverified secondary slice. Because the existing artifacts produced all-zero proposed scores on that slice, including it would distort the benchmark and overstate progress beyond `core_claim`.
- Minor: some method-agnostic or high-level documentation still contained template text or method-specific phrasing that was unnecessary for from-scratch scientist agents.
- Minor: active scores lacked some constraint diagnostics that help prevent trivial metric gaming.
- Cosmetic: `scripts/run.sh` and parser comments had stale wording from the removed secondary-slice attempt.

## Fixes Applied

- Removed the unverified secondary synthetic slice from active scoring, method scripts, and target documentation.
- Regenerated `scoring/scores.json` for the verified main held-out local benchmark only.
- Kept `scoring/reference.json` entries for unreproduced paper experiments as context, while ensuring the active gym baseline is limited to experiments that were actually run.
- Cleaned method-agnostic and high-level gym documentation so `briefing/problem.md`, `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` describe the task and constraints without exposing implementation details.
- Updated `scripts/run.sh`, `MILESTONES.md`, `PROGRESS.md`, and `action.yaml` to reflect final verification at `core_claim`.
- Verified the HuggingFace model URL used by `scripts/download.sh` resolves successfully and confirmed there are no committed `shared/` references in method, eval, baseline, scripts, data, environment, scoring, or briefing files.
- During the final QA pass, removed residual solution-specific wording from `scoring/TARGETS.md` and the tracked data generator docstring, reran `python validate.py --compare`, and smoke-tested `scripts/evaluate.sh` standalone against the public eval manifest plus labels.

## Final Judgment

The workspace is ready to serve as a scaled research gym for the core claim. Improve-mode agents can run and modify the packaged method, and from-scratch agents can use the method-agnostic problem, data, evaluation, and scoring interfaces without importing from `method/`.

The main limitation is scale: the gym uses a small synthetic Python issue-localization benchmark and Qwen2.5-1.5B rather than the paper's full SWE-bench/SWE-bench Pro runs with 7B+ models. The benchmark is still nontrivial: the trivial baseline scores 0.00, the training-free Qwen path scores 13.33 function sample-F1, and the GRPO path scores 26.67 while respecting the same tool-count constraint.

Infrastructure note: `README.md` and `manifest.json` appear modified in `git status` because this runtime mounts them as read-only character devices. They cannot be restored from inside the container, and the remaining gym code/docs are committed.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: synthetic scaled benchmark only
