"""File-level and function-level localization metrics."""

from __future__ import annotations

from collections.abc import Iterable

from .localization import Location, files_from_locations, normalize_locations


def set_scores(prediction: set[object], target: set[object]) -> dict[str, float]:
    if not prediction:
        return {"recall": 0.0, "precision": 0.0, "sample_f1": 0.0, "iou": 0.0}
    if not target:
        return {"recall": 0.0, "precision": 0.0, "sample_f1": 0.0, "iou": 0.0}

    intersection = len(prediction & target)
    recall = intersection / len(target)
    precision = intersection / len(prediction)
    sample_f1 = 0.0 if recall + precision == 0 else 2 * recall * precision / (recall + precision)
    union = len(prediction | target)
    iou = intersection / union if union else 0.0
    return {
        "recall": recall,
        "precision": precision,
        "sample_f1": sample_f1,
        "iou": iou,
    }


def localization_metrics(
    prediction: set[Location] | list[Location],
    target: set[Location] | list[Location],
) -> dict[str, dict[str, float]]:
    pred_functions = normalize_locations(prediction)
    target_functions = normalize_locations(target)
    pred_files = files_from_locations(pred_functions)
    target_files = files_from_locations(target_functions)
    return {
        "function": set_scores(set(pred_functions), set(target_functions)),
        "file": set_scores(set(pred_files), set(target_files)),
    }


def summarize_metrics(samples: Iterable[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    samples = list(samples)
    if not samples:
        return {
            "function": {"recall": 0.0, "precision": 0.0, "sample_f1": 0.0, "iou": 0.0},
            "file": {"recall": 0.0, "precision": 0.0, "sample_f1": 0.0, "iou": 0.0},
        }
    summary: dict[str, dict[str, float]] = {}
    for level in ("function", "file"):
        summary[level] = {}
        for metric in ("recall", "precision", "sample_f1", "iou"):
            summary[level][metric] = sum(sample[level][metric] for sample in samples) / len(samples)
    return summary
