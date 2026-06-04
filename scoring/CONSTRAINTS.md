# Scientist Constraints

## Model
For comparable scaled experiments, use the same base checkpoint configured by the environment. The benchmark is meant to compare repository-localization methodology, not gains from switching to a larger or newer model family. A scientist must not improve the reported score by moving to a larger model unless the experiment name is changed and clearly marked as non-comparable.

## Data
Use the provided benchmark manifest and repository snapshots for local scores. Do not add extra labeled issue-localization samples, mine the gold answers from evaluation metadata during prediction, or train on the evaluation split. External data may not be used to directly memorize target locations.

## Tool Budget
For constrained repository-access experiments, expose no more repository-access interfaces than the score entry declares through `tool_count`. Broad file search, repository-structure dumps, embedding retrieval, or direct reading of all files violates the constrained setting unless the experiment is explicitly marked as a broader-access baseline.

## Evaluation
Predictions must be produced before `scripts/evaluate.sh` runs. The evaluator must only read the predictions and manifest; it must not call the method or regenerate predictions internally.

## Compliance Checklist
- [ ] Base model/checkpoint is not larger than the configured comparable model.
- [ ] Predictions are generated without reading gold labels.
- [ ] Local scores use the provided benchmark manifest and repository snapshots.
- [ ] Constrained experiments respect the declared repository-access budget.
- [ ] `eval/` does not import from `method/`.
