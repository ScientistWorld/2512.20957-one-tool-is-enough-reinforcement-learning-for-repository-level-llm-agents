#!/usr/bin/env python3
"""CLI evaluator for repository issue-localization predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .localization import parse_locations
from .metrics import localization_metrics, summarize_metrics


def load_manifest(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {sample["id"]: sample for sample in data["samples"]}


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
            predictions[item["id"]] = item
    return predictions


def flatten(summary: dict[str, dict[str, float]], tool_count: int) -> dict[str, float]:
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
    }


def merge_scores(path: Path, experiment: str, method_name: str, metrics: dict[str, float]) -> None:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = {"experiments": {}}
    data.setdefault("experiments", {}).setdefault(experiment, {}).setdefault("results", {})
    data["experiments"][experiment]["results"][method_name] = metrics
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--method-name", required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--scores", default="scoring/scores.json")
    parser.add_argument("--labels")
    args = parser.parse_args()

    manifest = load_manifest(Path(args.manifest))
    labels = load_labels(Path(args.labels) if args.labels else None, manifest)
    predictions = load_predictions(Path(args.predictions))
    manifest_ids = set(manifest)
    prediction_ids = set(predictions)
    label_ids = set(labels)
    if prediction_ids != manifest_ids:
        missing = sorted(manifest_ids - prediction_ids)
        extra = sorted(prediction_ids - manifest_ids)
        raise ValueError(f"prediction IDs must match manifest IDs exactly; missing={missing}, extra={extra}")
    if label_ids != manifest_ids:
        missing = sorted(manifest_ids - label_ids)
        extra = sorted(label_ids - manifest_ids)
        raise ValueError(f"label IDs must match manifest IDs exactly; missing={missing}, extra={extra}")
    per_sample = []
    total_tool_calls = 0
    tool_count = 1

    for sample_id, sample in manifest.items():
        item = predictions[sample_id]
        raw_predictions = item.get("predictions", [])
        if isinstance(raw_predictions, str):
            pred_locations = parse_locations(raw_predictions)
        else:
            pred_locations = parse_locations(",".join(raw_predictions))
        gold_locations = parse_locations(",".join(labels[sample_id]))
        per_sample.append(localization_metrics(pred_locations, gold_locations))
        total_tool_calls += int(item.get("tool_calls", 0))
        tool_count = max(tool_count, int(item.get("tool_count", tool_count)))

    summary = summarize_metrics(per_sample)
    metrics = flatten(summary, tool_count)
    merge_scores(Path(args.scores), args.experiment, args.method_name, metrics)
    print(json.dumps({args.method_name: metrics}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
