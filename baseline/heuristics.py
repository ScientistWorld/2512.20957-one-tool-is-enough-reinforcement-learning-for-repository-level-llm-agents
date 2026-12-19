#!/usr/bin/env python3
"""Model-free localization baselines.

* ``entry``        -- answer with the entry test function itself.
* ``bm25_closure`` -- follow every symbol from the entry test with the jump
  tool (breadth-first, depth <= 3), then rank the reachable non-test
  functions by BM25 similarity to the issue text and answer the top one.
* ``closure_all``  -- the exhaustive traversal: answer every reachable
  non-test function (the brute force a navigation agent is meant to avoid).

Usage: python -m baseline.heuristics --method bm25_closure --output outputs/bm25_closure_predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

from data.repo_env.jump import JumpTool
from data.repo_env.problems import load_problems
from data.repo_env.store import RepoStore

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*")
CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def is_test_path(path: str) -> bool:
    parts = path.split("/")
    name = parts[-1]
    return any(p in ("tests", "test", "testing") for p in parts[:-1]) or name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"


def tokens(text: str) -> list[str]:
    out = []
    for word in TOKEN_RE.findall(text):
        for part in word.split("_"):
            for sub in CAMEL_RE.findall(part):
                if len(sub) > 1:
                    out.append(sub.lower())
    return out


def closure(tool: JumpTool, entry_file: str, entry_function: str, max_depth: int = 3, max_nodes: int = 400):
    start = (entry_file, entry_function)
    seen = {start}
    frontier = [start]
    found: list[tuple[str, str]] = []
    for _ in range(max_depth):
        nxt = []
        for path, qual in frontier:
            for p, q, kind in tool.references(path, qual):
                if q is None:
                    continue
                targets = [(p, q)]
                if kind == "class":
                    init = f"{q}.__init__"
                    targets = [(p, init)] if tool.function_source(p, init) else []
                for t in targets:
                    if t in seen:
                        continue
                    seen.add(t)
                    nxt.append(t)
                    if not is_test_path(t[0]):
                        found.append(t)
                    if len(seen) >= max_nodes:
                        return found
        frontier = nxt
        if not frontier:
            break
    return found


def bm25_rank(query: list[str], docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    n = len(docs)
    if n == 0:
        return []
    avgdl = sum(len(d) for d in docs) / n or 1.0
    df = Counter()
    for d in docs:
        df.update(set(d))
    q = Counter(query)
    scores = []
    for d in docs:
        tf = Counter(d)
        s = 0.0
        for term, qf in q.items():
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            f = tf[term]
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avgdl))
        scores.append(s)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["entry", "bm25_closure", "closure_all"], required=True)
    parser.add_argument("--problems", default="swebench_verified")
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    store = RepoStore()
    problems = load_problems(args.problems)
    if args.limit:
        problems = problems[: args.limit]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sizes = []
    part = out.with_name(out.name + ".part")  # renamed when complete, so a killed run leaves no partial file
    with part.open("w", encoding="utf-8") as fh:
        for prob in problems:
            if args.method == "entry":
                preds = [f"{prob['entry_file']}::{prob['entry_function']}"]
            else:
                tool = JumpTool(store.snapshot(prob["id"]))
                reach = closure(tool, prob["entry_file"], prob["entry_function"])
                sizes.append(len(reach))
                if args.method == "closure_all":
                    preds = [f"{p}::{q}" for p, q in reach]
                else:
                    docs = [tokens(q + " " + p + " " + (tool.function_source(p, q) or "")) for p, q in reach]
                    scores = bm25_rank(tokens(prob["problem_statement"]), docs)
                    ranked = sorted(range(len(reach)), key=lambda i: -scores[i])
                    preds = [f"{reach[i][0]}::{reach[i][1]}" for i in ranked[: args.top_k]]
            fh.write(json.dumps({"id": prob["id"], "predictions": preds}) + "\n")
    part.replace(out)
    info = {"method": args.method, "problems": len(problems), "seconds": round(time.time() - t0, 1)}
    if sizes:
        info["mean_closure"] = sum(sizes) / len(sizes)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
