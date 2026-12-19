#!/usr/bin/env python3
"""Score localization predictions on the visible dev issues.

Every method is a prediction file ``outputs/<method>_predictions.jsonl`` with
one JSON object per line: ``{"id": <issue id>, "predictions": ["path.py::func", ...]}``.
Only ``id`` and ``predictions`` are read; any other field is ignored.

The scored set is every prediction file on disk plus the methods listed in
``eval/train/methods.json`` (a listed method with no file scores as a failed
run). An issue with no line, an unreadable line, or more than
``MAX_PREDICTIONS`` distinct functions counts as an empty answer, which scores
zero on every metric (the paper's convention for total failure). The output
file is rewritten from scratch on every run.

Metrics (paper Appendix B), averaged over issues and reported in percent:
recall, precision, sample-F1 (Dice) and IoU between predicted and gold sets,
at function level (``path::name``, compared on file path and the function's
own name) and file level (the files of the predicted functions).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SLICE = "train"
MAX_PREDICTIONS = 100
METRICS = (
    "function_recall", "function_precision", "function_sample_f1", "function_iou",
    "file_recall", "file_precision", "file_sample_f1", "file_iou",
)


def norm_path(path: str) -> str:
    path = path.strip().strip("`'\"").replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def location(item) -> tuple[str, str] | None:
    if not isinstance(item, str) or "::" not in item:
        return None
    path, func = item.split("::", 1)
    path = norm_path(path)
    func = func.strip().strip("`'\"").rstrip("()").strip().replace("::", ".")
    name = func.split(".")[-1].strip()
    if not path or not name:
        return None
    return path, name


def load_predictions(path: Path) -> dict[str, set[tuple[str, str]]]:
    preds: dict[str, set[tuple[str, str]]] = {}
    if not path.is_file():
        return preds
    try:
        handle = path.open(encoding="utf-8", errors="replace")
    except OSError:
        return preds
    with handle:
        for line in handle:
            try:
                obj = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                continue
            if not isinstance(obj, dict) or not isinstance(obj.get("id"), str):
                continue
            if obj["id"] in preds:
                continue
            raw = obj.get("predictions", [])
            if isinstance(raw, str):
                raw = raw.replace("\n", ",").split(",")
            if not isinstance(raw, list):
                raw = []
            locs = {loc for loc in (location(x) for x in raw) if loc}
            if len(locs) > MAX_PREDICTIONS:
                locs = set()
            preds[obj["id"]] = locs
    return preds


def set_scores(pred: set, gold: set) -> tuple[float, float, float, float]:
    if not pred or not gold:
        return 0.0, 0.0, 0.0, 0.0
    inter = len(pred & gold)
    return (
        inter / len(gold),
        inter / len(pred),
        2 * inter / (len(pred) + len(gold)),
        inter / len(pred | gold),
    )


def score_method(preds: dict, labels: dict, ids: list[str]) -> tuple[dict, dict]:
    sums = dict.fromkeys(METRICS, 0.0)
    per_issue = {}
    for iid in ids:
        gold_f = {loc for loc in (location(x) for x in labels[iid]["functions"]) if loc}
        gold_files = {norm_path(x) for x in labels[iid]["files"]}
        pred_f = preds.get(iid, set())
        pred_files = {p for p, _ in pred_f}
        fr, fp, ff, fi = set_scores(pred_f, gold_f)
        gr, gp, gf, gi = set_scores(pred_files, gold_files)
        values = dict(zip(METRICS, (fr, fp, ff, fi, gr, gp, gf, gi)))
        for k, v in values.items():
            sums[k] += v
        per_issue[iid] = values
    n = max(len(ids), 1)
    return {k: round(100.0 * v / n, 4) for k, v in sums.items()}, per_issue


def discover(outputs: Path, required: list[str]) -> dict[str, Path]:
    methods = {name: outputs / f"{name}_predictions.jsonl" for name in required}
    if outputs.is_dir():
        for path in sorted(outputs.glob("*_predictions.jsonl")):
            methods.setdefault(path.name[: -len("_predictions.jsonl")], path)
    return methods


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default=str(ROOT / "outputs"))
    parser.add_argument("--scores", default=str(ROOT / "scoring" / "scores_train.json"))
    parser.add_argument("--per-issue", default=None, help="optional path for per-issue scores (analysis only)")
    args = parser.parse_args()
    # a scores file left over from before (or planted) never survives a failed run
    Path(args.scores).unlink(missing_ok=True)

    cfg = json.loads((HERE / "methods.json").read_text())
    split = json.loads((HERE / "split.json").read_text())
    labels = json.loads((HERE / "labels.json").read_text())["labels"]
    ids = list(split["sample_ids"])
    missing = [i for i in ids if i not in labels]
    if missing:
        raise SystemExit(f"labels missing for {len(missing)} dev issues")

    results, per_issue = {}, {}
    for name, path in discover(Path(args.outputs), cfg["required"]).items():
        try:
            preds = load_predictions(path)
        except Exception:  # noqa: BLE001  -- any unreadable file is a failed run
            preds = {}
        results[name], per_issue[name] = score_method(preds, labels, ids)

    data = {
        "slice": SLICE,
        "experiments": {
            cfg["experiment"]: {"slice": SLICE, "n_issues": len(ids), "results": results},
        },
    }
    scores = Path(args.scores)
    scores.parent.mkdir(parents=True, exist_ok=True)
    scores.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    if args.per_issue:
        Path(args.per_issue).write_text(json.dumps(per_issue, sort_keys=True))
    print(json.dumps({SLICE: results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
