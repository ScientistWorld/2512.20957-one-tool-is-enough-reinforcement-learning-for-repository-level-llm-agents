#!/usr/bin/env python3
"""One-off builder of the gold locations and the dev/test split (already run).

Fetches SWE-bench Verified's gold patches, maps every changed line onto the
function that encloses it in the issue's base snapshot, and writes:

  eval/test/labels.json   gold for the hidden test issues
  eval/test/split.json    hidden test issue ids
  eval/train/labels.json  gold for the visible dev issues
  eval/train/split.json   visible dev issue ids

Gold functions are existing functions whose body the gold patch edits
(``path::Qualified.name``); gold files are the existing ``.py`` files it edits.
Issues with no gold function are dropped. The split is a seeded random 25/75
split stratified by repository. This is the only code that can regenerate the
test answers; it is kept here, next to them.
"""

from __future__ import annotations

import ast
import json
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.repo_env.store import RepoStore  # noqa: E402

ROWS_URL = (
    "https://datasets-server.huggingface.co/rows?dataset=princeton-nlp%2FSWE-bench_Verified"
    "&config=default&split=test&offset={off}&length=100"
)
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
DEV_FRACTION = 0.25
SEED = 20251224


def fetch_patches() -> dict[str, str]:
    out: dict[str, str] = {}
    off = 0
    while True:
        for attempt in range(5):
            try:
                with urllib.request.urlopen(ROWS_URL.format(off=off), timeout=120) as resp:
                    data = json.loads(resp.read())
                break
            except Exception:  # noqa: BLE001
                if attempt == 4:
                    raise
                time.sleep(5)
        batch = [r["row"] for r in data["rows"]]
        for r in batch:
            out[r["instance_id"]] = r["patch"]
        off += len(batch)
        if not batch or off >= data["num_rows_total"]:
            return out


def parse(patch: str):
    files = []
    cur = None
    hunk = None
    lines = patch.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            old = line[4:].strip()
            new = lines[i + 1][4:].strip()
            cur = {"old": None if old == "/dev/null" else old[2:], "new": None if new == "/dev/null" else new[2:], "hunks": []}
            files.append(cur)
            hunk = None
            i += 2
            continue
        m = HUNK_RE.match(line)
        if m and cur is not None:
            hunk = {"os": int(m.group(1)), "ns": int(m.group(3)), "lines": []}
            cur["hunks"].append(hunk)
        elif hunk is not None and line[:1] in (" ", "-", "+"):
            hunk["lines"].append((line[0], line[1:]))
        i += 1
    return files


def spans(source: str):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    out = []

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start = min([child.lineno] + [d.lineno for d in child.decorator_list])
                q = ".".join(prefix + [child.name])
                out.append((start, child.end_lineno, q))
                visit(child, prefix + [child.name])
            elif isinstance(child, ast.ClassDef):
                visit(child, prefix + [child.name])
            else:
                visit(child, prefix)

    visit(tree, [])
    return out


def innermost(sp, line, strict_end=False):
    best = None
    for s, e, q in sp:
        if s <= line and (line < e if strict_end else line <= e):
            if best is None or (e - s) < (best[1] - best[0]):
                best = (s, e, q)
    return best[2] if best else None


def apply(old: str, f) -> str:
    src = old.split("\n")
    out = []
    pos = 0
    for h in f["hunks"]:
        old_block = [t for tag, t in h["lines"] if tag in " -"]
        new_block = [t for tag, t in h["lines"] if tag in " +"]
        start = max(h["os"] - 1, 0)
        found = None
        for delta in range(0, 400):
            for cand in ((start,) if delta == 0 else (start - delta, start + delta)):
                if cand >= pos and src[cand : cand + len(old_block)] == old_block:
                    found = cand
                    break
            if found is not None:
                break
        if found is None:
            raise ValueError("hunk does not apply")
        out.extend(src[pos:found])
        out.extend(new_block)
        pos = found + len(old_block)
    out.extend(src[pos:])
    return "\n".join(out)


def gold_for(snapshot, patch: str):
    funcs: set[str] = set()
    files: set[str] = set()
    for f in parse(patch):
        path = f["old"]
        if not path or not path.endswith(".py") or f["new"] != path or not snapshot.exists(path):
            continue
        old_src = snapshot.read(path)
        files.add(path)
        old_sp = spans(old_src)
        old_names = {q for _, _, q in old_sp}
        try:
            new_sp = spans(apply(old_src, f))
        except ValueError:
            new_sp = []
        for h in f["hunks"]:
            o, n = h["os"], h["ns"]
            prev = o - 1
            for tag, _ in h["lines"]:
                if tag == " ":
                    prev = o
                    o += 1
                    n += 1
                elif tag == "-":
                    q = innermost(old_sp, o)
                    if q:
                        funcs.add(f"{path}::{q}")
                    prev = o
                    o += 1
                else:
                    q = innermost(old_sp, prev, strict_end=True) if prev >= 1 else None
                    if q:
                        funcs.add(f"{path}::{q}")
                    q2 = innermost(new_sp, n)
                    if q2 and q2 in old_names:
                        funcs.add(f"{path}::{q2}")
                    n += 1
    return sorted(funcs), sorted(files)


def main() -> None:
    store = RepoStore()
    inst_path = ROOT / "data" / "downloads" / "swebench_verified" / "instances.jsonl"
    instances = [json.loads(line) for line in inst_path.open()]
    patches = fetch_patches()
    labels = {}
    for inst in instances:
        snap = store.snapshot(inst["id"])
        funcs, files = gold_for(snap, patches[inst["id"]])
        if funcs:
            labels[inst["id"]] = {"functions": funcs, "files": files, "repo": inst["repo"]}
    by_repo: dict[str, list[str]] = {}
    for iid, lab in sorted(labels.items()):
        by_repo.setdefault(lab["repo"], []).append(iid)
    rng = random.Random(SEED)
    dev, test = [], []
    for repo, ids in sorted(by_repo.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        k = int(round(DEV_FRACTION * len(ids)))
        dev += ids[:k]
        test += ids[k:]
    dev.sort()
    test.sort()
    strip = lambda ids: {i: {"functions": labels[i]["functions"], "files": labels[i]["files"]} for i in ids}  # noqa: E731
    here = Path(__file__).resolve().parent
    (here / "labels.json").write_text(json.dumps({"labels": strip(test)}, indent=1, sort_keys=True) + "\n")
    (here / "split.json").write_text(json.dumps({
        "slice": "test",
        "description": "Hidden test issues: SWE-bench Verified issues with an entry test and at least one gold function, 75% of each repository (seeded).",
        "sample_ids": test,
    }, indent=1) + "\n")
    train_dir = here.parent / "train"
    (train_dir / "labels.json").write_text(json.dumps({"labels": strip(dev)}, indent=1, sort_keys=True) + "\n")
    (train_dir / "split.json").write_text(json.dumps({
        "slice": "train",
        "description": "Visible dev issues: SWE-bench Verified issues with an entry test and at least one gold function, 25% of each repository (seeded).",
        "sample_ids": dev,
    }, indent=1) + "\n")
    print(f"labelled {len(labels)} of {len(instances)}; dev {len(dev)}, test {len(test)}")


if __name__ == "__main__":
    main()
