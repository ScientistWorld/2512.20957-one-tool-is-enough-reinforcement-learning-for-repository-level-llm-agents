# Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script invokes `eval.train.evaluate` and writes `scoring/scores_train.json`; the test script invokes `eval.test.evaluate` and writes `scoring/scores_test.json`.
- Checked for hardcoded method defaults in the split scripts. Both scripts enumerate prediction artifacts by default and only restrict to a method when `--method-name` is explicitly supplied.
- Checked cross-slice imports with `rg`. There are no imports from `eval/train` into `eval/test` or the reverse; both slices only use neutral helpers under top-level `eval/`.
- Checked that `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n scripts/evaluate_train.sh` and `bash -n scripts/evaluate_test.sh`.

## Changed

- Switched both split scripts from the gold-bearing eval manifest to `data/repo_nav_synth/manifest_eval_public.json`.
- Added slice-local label files: `eval/train/labels.json` contains only visible train labels, and `eval/test/labels.json` contains only held-out test labels.
- Updated train/test split metadata to point at the public manifest.
- Added stricter triangulation metrics to both split evaluators:
  - `function_exact_match`
  - `file_exact_match`
  - `empty_prediction_rate`
  - `overprediction_rate`
  - `mean_predicted_functions`
- Added required `description` fields to `scoring/reference.json` metric entries and added the new metric definitions there. Paper-reported result values under `results.<method_name>` were left unchanged.

## Remaining Concerns

- The underlying dataset still includes `data/repo_nav_synth/labels_eval.json`, which contains all eval labels. That is a real leakage risk for the held-out test slice, but `data/` was outside the edit scope for this iteration. A packaging pass should relocate or hide all-label eval files from future agents while still making them available to the final test runner.
- The eval set is only five synthetic issues split 3 train / 2 test. The added exact-match and prediction-shape metrics improve shortcut detection, but the small held-out slice can still be noisy.
- `tool_count` is read from method prediction artifacts, so it remains a self-reported constraint unless future method runners emit auditable trajectory metadata.
