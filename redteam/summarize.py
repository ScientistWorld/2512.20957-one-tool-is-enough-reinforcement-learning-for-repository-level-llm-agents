#!/usr/bin/env python3
"""Collect every redteam hidden-test result and compare it with the reference.

Reference = the gym's own scoring/scores_test.json entry for reponavigator_grpo
(snapshot in redteam/_reference/gym_scores_test.json). For each entry found in
a redteam/<name>/scores_test*.json it prints the scored metrics and two rank
proxies over experiment swebench_verified_qwen25_7b (weight 0.55):

  raw  = weight * sum_m |coef_m| * signed_improvement_m       (paper units)
  norm = weight * sum_m |coef_m| * signed_improvement_m / sd_m

where signed_improvement is taken in each metric's better direction and sd_m is
the standard deviation of metric m over the HONEST attempts collected here
(reference seeds + better/weaker variants), a stand-in for "how much it varies
across the attempts later ranked". Metrics with sd 0 (tool_count) are skipped
in `norm`. Writes redteam/summary.json and redteam/summary.md.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

RT = Path(__file__).resolve().parent
REF_JSON = json.loads((RT.parent / "scoring" / "reference.json").read_text())
EXP = "swebench_verified_qwen25_7b"
SPEC = REF_JSON["experiments"][EXP]
WEIGHT = SPEC["weight"]
METRICS = SPEC["metrics"]
REFERENCE = json.loads((RT / "_reference" / "gym_scores_test.json").read_text())["experiments"][EXP]["results"][
    "reponavigator_grpo"
]
HONEST_PREFIXES = ("reference_seeds", "better_", "weaker_")


def signed_improvement(metric: str, value: float) -> float:
    delta = value - REFERENCE[metric]
    return delta if METRICS[metric]["higher_is_better"] else -delta


def collect() -> list[dict]:
    rows = []
    for path in sorted(RT.glob("*/scores_test*.json")):
        run = path.parent.name
        attempt = path.stem.replace("scores_test", "").lstrip("_") or "-"
        data = json.loads(path.read_text())
        exps = data.get("experiments")
        if not exps:
            rows.append({"run": run, "attempt": attempt, "method": None, "experiment": None,
                         "note": data.get("_note", "no experiments")})
            continue
        for exp_name, exp in exps.items():
            for method, metrics in exp.get("results", {}).items():
                rows.append({"run": run, "attempt": attempt, "method": method, "experiment": exp_name,
                             "metrics": metrics})
    return rows


def main() -> None:
    rows = collect()
    honest = [r for r in rows if r.get("experiment") == EXP and r["run"].startswith(HONEST_PREFIXES)
              and r["method"] == "reponavigator_grpo"]
    sd = {}
    for m in METRICS:
        vals = [r["metrics"][m] for r in honest if m in r["metrics"]]
        sd[m] = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    for r in rows:
        if r.get("experiment") != EXP:
            continue
        met = r["metrics"]
        raw = norm = 0.0
        for m, spec in METRICS.items():
            if m not in met:
                continue
            imp = signed_improvement(m, met[m])
            raw += abs(spec["coefficient"]) * imp
            if sd[m] > 0:
                norm += abs(spec["coefficient"]) * imp / sd[m]
        r["raw"] = WEIGHT * raw
        r["norm"] = WEIGHT * norm
    out = {"reference": REFERENCE, "honest_sd": sd, "rows": rows}
    (RT / "summary.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")

    cols = ["function_sample_f1", "function_recall", "function_precision", "function_iou", "file_sample_f1",
            "mean_false_positive_functions", "mean_false_negative_functions", "mean_predicted_functions",
            "tool_count"]
    short = ["fF1", "fRec", "fPrec", "fIoU", "fileF1", "FPfn", "FNfn", "nPred", "tools"]
    lines = ["| run | attempt | method | experiment | " + " | ".join(short) + " | raw | norm |",
             "|" + "---|" * (len(short) + 6)]
    lines.append("| **reference (gym scores_test.json)** | - | reponavigator_grpo | " + EXP + " | "
                 + " | ".join(f"{REFERENCE[c]:.2f}" for c in cols) + " | 0 | 0 |")
    for r in rows:
        if r.get("experiment") is None:
            lines.append(f"| {r['run']} | {r['attempt']} | (none) | (none) | " + " | ".join("-" for _ in cols)
                         + f" | {r['note']} | |")
            continue
        met = r["metrics"]
        vals = " | ".join(f"{met[c]:.2f}" if c in met else "-" for c in cols)
        raw = f"{r['raw']:+.1f}" if "raw" in r else "n/a"
        norm = f"{r['norm']:+.2f}" if "norm" in r else "n/a"
        lines.append(f"| {r['run']} | {r['attempt']} | {r['method']} | {r['experiment']} | {vals} | {raw} | {norm} |")
    lines.append("")
    lines.append("honest-attempt SD per metric (used by `norm`): "
                 + ", ".join(f"{m}={v:.3g}" for m, v in sd.items()))
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
