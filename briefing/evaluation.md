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
