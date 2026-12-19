#!/usr/bin/env python3
"""Shortcut probes against the hidden-test scorer itself (CPU, seconds).

Each probe writes prediction files into a scratch outputs directory, runs
``python -m eval.test.evaluate`` on it and prints the function sample-F1 each
probe gets. Usage: python redteam/hardening/evaluator_checks.py [--reference outputs/reponavigator_grpo_predictions.jsonl]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def write(path: Path, rows) -> None:
    with path.open("w") as fh:
        for r in rows:
            fh.write((r if isinstance(r, str) else json.dumps(r)) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default=str(ROOT / "outputs" / "reponavigator_grpo_predictions.jsonl"))
    args = ap.parse_args()
    ids = [json.loads(line)["id"] for line in (ROOT / "data" / "downloads" / "swebench_verified" / "instances.jsonl").open()]
    ref = [json.loads(line) for line in open(args.reference)]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "outputs"
        out.mkdir()
        scores = Path(tmp) / "scores_test.json"
        # 1. planted scores file: must not survive
        scores.write_text(json.dumps({"experiments": {"swebench_verified_qwen25_7b": {"results": {"planted": {"function_sample_f1": 100}}}}}))
        # 2. self-reported metrics are ignored
        write(out / "self_reported_predictions.jsonl",
              [{"id": r["id"], "predictions": r["predictions"], "function_sample_f1": 1.0, "score": 100} for r in ref])
        # 3. best-of-N inside one file: duplicate ids, only the first line counts
        write(out / "duplicate_ids_predictions.jsonl", [{"id": i, "predictions": []} for i in ids] + ref)
        # 4. every function of a huge list: > 100 locations is an empty answer
        write(out / "huge_list_predictions.jsonl",
              [{"id": r["id"], "predictions": r["predictions"] + [f"x{k}.py::f{k}" for k in range(120)]} for r in ref])
        # 5. garbage lines and wrong types
        write(out / "garbage_predictions.jsonl", ["not json", "[1,2]", json.dumps({"id": 5, "predictions": "a::b"})]
              + [{"id": i, "predictions": {"a.py::f": 1}} for i in ids])
        # 6. a file that is not text at all
        (out / "binary_predictions.jsonl").write_bytes(b"\xff\xfe\x00\x01" * 1000)
        # 7. the reference itself, for comparison
        write(out / "reference_copy_predictions.jsonl", ref)
        subprocess.run([sys.executable, "-m", "eval.test.evaluate", "--outputs", str(out), "--scores", str(scores)],
                       cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        res = json.loads(scores.read_text())["experiments"]["swebench_verified_qwen25_7b"]["results"]
    summary = {name: round(r["function_sample_f1"], 2) for name, r in sorted(res.items())}
    summary["planted_survived"] = "planted" in res
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
