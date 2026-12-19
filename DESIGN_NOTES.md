# Design Notes (final gym)

## Data and answers
- Evaluation inputs: `data/downloads/swebench_verified/instances.jsonl` (issue text,
  entry test file + function, repository, creation date; no patch, no hints).
- Gold: `eval/test/labels.json` (hidden test) and `eval/train/labels.json` (dev), built
  once by `eval/test/build_labels.py` from the public dataset's gold patches (changed
  lines mapped onto enclosing existing functions in the base snapshot).
- Snapshots: one SQLite store (`data/downloads/repo_store.sqlite`) of every `.py` file
  at each issue's base commit (with its test patch applied so the entry test exists),
  and at each SWE-smith task's buggy state. `eval/test/sanitize_store.py` then reverts,
  in every Verified snapshot, the gold patches of earlier issues of the same
  repository, so no snapshot reveals another issue's fix.

## Scoring
- `eval/test/evaluate.py` and `eval/train/evaluate.py` are self-contained copies
  (no shared code). Each reads only `id` and `predictions` from
  `outputs/*_predictions.jsonl`, scores every file plus the methods in its
  `methods.json` (missing → 0), deletes and rewrites its scores file, and never
  imports `method/`.
- An issue without a line, unreadable, or with > 100 locations is an empty answer (0).
- Locations compare on (path, function's own name), the paper's `file::func_name`
  answer format.

## Checked
- `python validate.py` passes (import separation, train/test independence, no
  `shared/` references, no hardcoded methods).
- `redteam/hardening/evaluator_checks.py`: planted files, self-reported metrics,
  duplicate ids, huge lists, garbage and binary files.
- All 787 dev/test gold functions are byte-identical before and after sanitizing; no
  sanitized file stops parsing.
