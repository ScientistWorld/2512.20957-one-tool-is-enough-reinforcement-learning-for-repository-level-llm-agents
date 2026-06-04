#!/usr/bin/env python3
"""Evaluate the held-out test slice from method prediction artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.localization import parse_locations
from eval.metrics import localization_metrics, summarize_metrics

SLICE = "test"
DEFAULT_SPLIT = Path(__file__).with_name("split.json")


def load_manifest(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {sample["id"]: sample for sample in data["samples"]}


def load_split(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("slice") != SLICE:
        raise ValueError(f"split file {path} is not marked as slice={SLICE!r}")
    sample_ids = data.get("sample_ids")
    if not isinstance(sample_ids, list) or not sample_ids:
        raise ValueError("split file must contain a non-empty sample_ids list")
    return [str(sample_id) for sample_id in sample_ids]


def load_labels(path: Path | None, manifest: dict[str, dict]) -> dict[str, list[str]]:
    if path is not None:
        data = json.loads(path.read_text(encoding="utf-8"))
        labels = data.get("labels", data)
        if not isinstance(labels, dict):
            raise ValueError("labels file must contain an object or {'labels': object}")
        return {str(sample_id): list(gold) for sample_id, gold in labels.items()}
    labels = {}
    for sample_id, sample in manifest.items():
        if "gold" not in sample:
            raise ValueError(
                "manifest does not contain gold labels; pass --labels with an eval label file"
            )
        labels[sample_id] = list(sample["gold"])
    return labels


def load_predictions(path: Path) -> dict[str, dict]:
    predictions: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            predictions[str(item["id"])] = item
    return predictions


def infer_method_name(path: Path) -> str:
    name = path.stem
    for suffix in ("_predictions", "-predictions"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    aliases = {
        "reponavigator": "reponavigator_training_free",
        "qwen_grpo": "reponavigator_grpo",
    }
    return aliases.get(name, name)


def load_train_methods(path: Path, experiment: str) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    experiments = data.get("experiments", data)
    if experiment not in experiments:
        raise ValueError(f"experiment {experiment!r} not found in {path}")
    exp_data = experiments[experiment]
    methods = exp_data.get("results", exp_data)
    names = [name for name in methods if not str(name).startswith("_")]
    if not names:
        raise ValueError(f"no train methods found for experiment {experiment!r} in {path}")
    return names


def prediction_index(predictions: Path) -> dict[str, Path]:
    if predictions.is_file():
        return {infer_method_name(predictions): predictions}
    if not predictions.is_dir():
        raise FileNotFoundError(f"predictions path does not exist: {predictions}")
    files = sorted(predictions.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no prediction JSONL files found under {predictions}")
    index = {}
    for path in files:
        index[infer_method_name(path)] = path
    return index


def select_predictions(
    predictions: Path,
    method_name: str | None,
    train_methods: list[str],
) -> list[tuple[str, Path]]:
    if predictions.is_file():
        name = method_name or infer_method_name(predictions)
        if name not in train_methods:
            raise ValueError(f"method {name!r} was not present in train scores")
        if method_name is None and len(train_methods) != 1:
            raise ValueError(
                "a single prediction file can only be used without --method-name "
                "when the train scores contain one method"
            )
        return [(name, predictions)]
    index = prediction_index(predictions)
    if method_name:
        if method_name not in train_methods:
            raise ValueError(f"method {method_name!r} was not present in train scores")
        candidates = [
            index.get(method_name),
            predictions / f"{method_name}.jsonl" if predictions.is_dir() else None,
            predictions / f"{method_name}_predictions.jsonl" if predictions.is_dir() else None,
        ]
        for candidate in candidates:
            if candidate is not None and candidate.exists():
                return [(method_name, candidate)]
        raise FileNotFoundError(f"could not find predictions for method {method_name!r}")
    missing = [name for name in train_methods if name not in index]
    if missing:
        raise FileNotFoundError(f"missing prediction files for train-scored methods: {missing}")
    return [(name, index[name]) for name in train_methods]


def flatten(
    summary: dict[str, dict[str, float]],
    tool_count: int,
    diagnostics: dict[str, float],
) -> dict[str, float]:
    return {
        "function_recall": 100.0 * summary["function"]["recall"],
        "function_precision": 100.0 * summary["function"]["precision"],
        "function_sample_f1": 100.0 * summary["function"]["sample_f1"],
        "function_iou": 100.0 * summary["function"]["iou"],
        "file_recall": 100.0 * summary["file"]["recall"],
        "file_precision": 100.0 * summary["file"]["precision"],
        "file_sample_f1": 100.0 * summary["file"]["sample_f1"],
        "file_iou": 100.0 * summary["file"]["iou"],
        "tool_count": float(tool_count),
        "mean_false_positive_functions": diagnostics["mean_false_positive_functions"],
        "mean_false_negative_functions": diagnostics["mean_false_negative_functions"],
        "mean_false_positive_files": diagnostics["mean_false_positive_files"],
        "mean_false_negative_files": diagnostics["mean_false_negative_files"],
        "mean_predicted_functions": diagnostics["mean_predicted_functions"],
    }


def evaluate_one(
    manifest: dict[str, dict],
    labels: dict[str, list[str]],
    split_ids: list[str],
    predictions_path: Path,
) -> dict[str, float]:
    predictions = load_predictions(predictions_path)
    missing = sorted(set(split_ids) - set(predictions))
    if missing:
        raise ValueError(f"{predictions_path} is missing {SLICE} prediction IDs: {missing}")

    per_sample = []
    predicted_function_total = 0
    false_positive_functions = 0
    false_negative_functions = 0
    false_positive_files = 0
    false_negative_files = 0
    tool_count = 1
    for sample_id in split_ids:
        item = predictions[sample_id]
        raw_predictions = item.get("predictions", [])
        if isinstance(raw_predictions, str):
            pred_locations = parse_locations(raw_predictions)
        else:
            pred_locations = parse_locations(",".join(raw_predictions))
        gold_locations = parse_locations(",".join(labels[sample_id]))
        pred_function_set = set(pred_locations)
        gold_function_set = set(gold_locations)
        pred_files = {file_path for file_path, _ in pred_locations}
        gold_files = {file_path for file_path, _ in gold_locations}
        per_sample.append(localization_metrics(pred_locations, gold_locations))
        predicted_function_total += len(pred_locations)
        false_positive_functions += len(pred_function_set - gold_function_set)
        false_negative_functions += len(gold_function_set - pred_function_set)
        false_positive_files += len(pred_files - gold_files)
        false_negative_files += len(gold_files - pred_files)
        tool_count = max(tool_count, int(item.get("tool_count", tool_count)))
    sample_count = len(split_ids)
    diagnostics = {
        "mean_false_positive_functions": false_positive_functions / sample_count,
        "mean_false_negative_functions": false_negative_functions / sample_count,
        "mean_false_positive_files": false_positive_files / sample_count,
        "mean_false_negative_files": false_negative_files / sample_count,
        "mean_predicted_functions": predicted_function_total / sample_count,
    }
    return flatten(summarize_metrics(per_sample), tool_count, diagnostics)


def merge_scores(
    path: Path,
    experiment: str,
    method_metrics: dict[str, dict[str, float]],
) -> None:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = {"slice": SLICE, "experiments": {}}
    if data.get("slice", SLICE) != SLICE:
        raise ValueError(f"refusing to merge {SLICE} scores into {data.get('slice')!r} file")
    data["slice"] = SLICE
    experiment_data = data.setdefault("experiments", {}).setdefault(experiment, {})
    experiment_data["slice"] = SLICE
    experiment_data.setdefault("results", {}).update(method_metrics)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--method-name")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--labels")
    parser.add_argument("--split", default=str(DEFAULT_SPLIT))
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    args = parser.parse_args()

    train_methods = load_train_methods(Path(args.train_scores), args.experiment)
    selected = select_predictions(Path(args.predictions), args.method_name, train_methods)
    manifest = load_manifest(Path(args.manifest))
    split_ids = load_split(Path(args.split))
    missing_manifest = sorted(set(split_ids) - set(manifest))
    if missing_manifest:
        raise ValueError(f"split IDs missing from manifest: {missing_manifest}")
    labels = load_labels(Path(args.labels) if args.labels else None, manifest)
    missing_labels = sorted(set(split_ids) - set(labels))
    if missing_labels:
        raise ValueError(f"split IDs missing from labels: {missing_labels}")

    results = {
        method_name: evaluate_one(manifest, labels, split_ids, path)
        for method_name, path in selected
    }
    expected = set(train_methods) if args.method_name is None else {args.method_name}
    if set(results) != expected:
        raise ValueError("test results do not match selected train method set")
    merge_scores(Path(args.scores), args.experiment, results)
    print(json.dumps({SLICE: results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
