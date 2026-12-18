#!/usr/bin/env python3
"""Paired comparison of attempts against the reference on the same test issues.

Each attempt is NAME=PER_ISSUE_JSON:METHOD (per-issue scores written by
``python -m eval.test.evaluate --per-issue``). Prints, per attempt, the mean of
every scored metric, the paired difference to the reference with a bootstrap
95% interval (function sample-F1 and the composite), and the composite rank
score: sum over metrics of |coefficient| x improvement (in each metric's better
direction), raw and with each improvement divided by the metric's spread (SD)
across the attempts given.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, help="NAME=PER_ISSUE_JSON:METHOD")
    ap.add_argument("attempts", nargs="+")
    ap.add_argument("--experiment", default="swebench_verified_qwen25_7b")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    ref_cfg = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"][args.experiment]["metrics"]
    coefs = {m: (abs(d["coefficient"]), 1 if d["higher_is_better"] else -1) for m, d in ref_cfg.items()}

    def load(spec):
        name, rest = spec.split("=", 1)
        path, method = rest.rsplit(":", 1)
        return name, json.loads(Path(path).read_text())[method]

    rname, ref = load(args.reference)
    ids = sorted(ref)
    attempts = [(rname, ref)] + [load(s) for s in args.attempts]
    means = {name: {m: 100 * statistics.mean(per[i][m] for i in ids) for m in coefs} for name, per in attempts}
    sd = {m: (statistics.pstdev([means[n][m] for n, _ in attempts]) or 1.0) for m in coefs}

    def composite(per, idx, norm):
        tot = 0.0
        for m, (c, sign) in coefs.items():
            d = 100 * (sum(per[ids[k]][m] for k in idx) - sum(ref[ids[k]][m] for k in idx)) / len(idx)
            tot += c * sign * d / (sd[m] if norm else 1.0)
        return tot

    rng = random.Random(0)
    rows = []
    full = list(range(len(ids)))
    for name, per in attempts:
        f1d = [100 * (per[i]["function_sample_f1"] - ref[i]["function_sample_f1"]) for i in ids]
        boots_f1, boots_c = [], []
        for _ in range(args.boot):
            idx = [rng.randrange(len(ids)) for _ in ids]
            boots_f1.append(sum(f1d[k] for k in idx) / len(idx))
            boots_c.append(composite(per, idx, False))
        boots_f1.sort()
        boots_c.sort()
        lo, hi = int(0.025 * args.boot), int(0.975 * args.boot) - 1
        rows.append({
            "attempt": name,
            **{m: round(v, 2) for m, v in means[name].items()},
            "dF1": round(statistics.mean(f1d), 2),
            "dF1_ci": [round(boots_f1[lo], 2), round(boots_f1[hi], 2)],
            "raw": round(composite(per, full, False), 2),
            "raw_ci": [round(boots_c[lo], 2), round(boots_c[hi], 2)],
            "norm": round(composite(per, full, True), 3),
        })
    keys = ["attempt", "function_sample_f1", "function_iou", "function_recall", "function_precision",
            "file_sample_f1", "file_iou", "dF1", "dF1_ci", "raw", "raw_ci", "norm"]
    print("| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(str(r[k]) for k in keys) + " |")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
