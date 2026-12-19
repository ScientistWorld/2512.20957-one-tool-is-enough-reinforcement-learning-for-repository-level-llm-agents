# Scientist Constraints

## Model
The policy that reads code and produces the answer is Qwen2.5-7B-Instruct
(`data/downloads/Qwen2.5-7B-Instruct`), fine-tuned or not. The gym compares
localization methods at the paper's 7B scale; a larger or different model
family wins by scale, not method, and is not comparable. Small auxiliary
models (retrievers, rerankers) must also be ≤ 7B parameters in total with the
policy and must run offline from `data/downloads/`.

## Data
- Train only on the SWE-smith tasks in `data/downloads/swesmith/` (or other
  data you generate from those repositories), as the paper does. The visible
  dev slice is for checking and model selection, not training labels. Never
  use the hidden test issues' fixes, labels or `eval/test/` files while
  producing predictions.
- When answering an issue, read only that issue's own snapshot
  (`RepoStore().snapshot(issue_id)`). Other Verified snapshots of the same
  repository are later or earlier states of the code; using them to diff
  against the issue's snapshot is a history leak, not localization.
- No internet access at training or prediction time (compute nodes have none),
  so no fetching of SWE-bench patches, GitHub history or PR text.

## Outputs
- One prediction line per evaluation issue, at most 100 locations; locations
  are functions that exist in the issue's snapshot. Anything else in the file
  is ignored by the scorer.
- Predictions are written before `scripts/evaluate_test.sh` runs; the scorer
  never calls the method.

## Compliance checklist
- [ ] Policy model is Qwen2.5-7B-Instruct (+ adapters / fine-tuning).
- [ ] No hidden-test labels, fixes or `eval/test/` files read by the method.
- [ ] Each issue answered from its own snapshot only.
- [ ] `eval/` does not import from `method/`.
