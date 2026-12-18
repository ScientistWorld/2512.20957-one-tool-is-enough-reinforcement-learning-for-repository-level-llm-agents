#!/usr/bin/env python3
"""Build the training problems from SWE-smith (the paper's training source).

SWE-smith (Yang et al., 2025) injects bugs into real Python repositories and
writes an issue for each bug. For a fixed list of Python repositories that do
not appear in SWE-bench Verified, this script downloads each repository's
mirror at its pinned commit, applies every sampled bug patch to get the buggy
snapshot, and records the issue, an entry test (a failing test that exists in
the repository) and the gold locations (functions the bug touched).

Outputs (all rebuildable, under data/downloads/):
  repo_store.sqlite                  buggy snapshots, one per problem id
  swesmith/instances.jsonl           {id, repo, problem_statement, entry_file,
                                      entry_function, gold_functions, gold_files}

Usage: python data/build_swesmith.py [--per-repo 45]
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import random
import re
import sys
import tarfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.repo_env.patches import PatchError, apply_file_patch, parse_patch, touched_functions  # noqa: E402
from data.repo_env.store import DEFAULT_STORE, StoreWriter, git_blob_sha  # noqa: E402

DATASET = "SWE-bench/SWE-smith"
FILTER_URL = "https://datasets-server.huggingface.co/filter"
OUT_DIR = ROOT / "data" / "downloads" / "swesmith"

# Python repositories, none of which is a SWE-bench Verified repository.
REPOS = [
    "pallets__jinja.ada0a9a6", "pallets__click.fde47b4b", "pydantic__pydantic.acb0f10f",
    "sqlfluff__sqlfluff.50a1c4b6", "conan-io__conan.86f29e13", "seperman__deepdiff.ed252022",
    "oauthlib__oauthlib.1fd52536", "paramiko__paramiko.23f92003", "pydata__patsy.a5d16484",
    "tobymao__sqlglot.036601ba", "python-trio__trio.cfbbe2c1", "kayak__pypika.1c9646f0",
    "mahmoud__boltons.3bfcfdd0", "encode__starlette.db5063c2", "getmoto__moto.694ce1f4",
    "iterative__dvc.1d6ea681", "facebookresearch__hydra.0f03eb60", "marshmallow-code__marshmallow.9716fc62",
    "pyparsing__pyparsing.533adf47", "tornadoweb__tornado.d5ac65c1", "arrow-py__arrow.1d70d009",
    "pygments__pygments.27649ebb", "python-openxml__python-docx.0cf6d71f", "scanny__python-pptx.278b47b1",
    "cantools__cantools.0c6a7871", "pydicom__pydicom.7d361b3d", "sunpy__sunpy.f8edfd5c",
    "Project-MONAI__MONAI.a09c1f08", "dask__dask.5f61e423", "scrapy__scrapy.35212ec5",
    "graphql-python__graphene.82903263", "PyCQA__flake8.cf1542ce", "python-jsonschema__jsonschema.93e0caa5",
    "andialbrecht__sqlparse.e57923b3", "benoitc__gunicorn.bacbf8aa", "joke2k__faker.8b401a7d",
    "pdfminer__pdfminer.six.1a8bd2f7", "lepture__mistune.bf54ef67", "mozilla__bleach.73871d76",
]


def http_json(url: str) -> dict:
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=180) as resp:
                return json.loads(resp.read())
        except Exception:  # noqa: BLE001
            if attempt == 5:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def fetch_repo_rows(repo: str, limit: int) -> list[dict]:
    rows: list[dict] = []
    off = 0
    while len(rows) < limit:
        q = urllib.parse.urlencode({
            "dataset": DATASET, "config": "default", "split": "train",
            "where": f"\"repo\"='swesmith/{repo}'", "offset": off, "length": 100,
        })
        data = http_json(f"{FILTER_URL}?{q}")
        batch = data.get("rows", [])
        for r in batch:
            row = r["row"]
            rows.append({
                "instance_id": row["instance_id"],
                "patch": row["patch"],
                "problem_statement": row["problem_statement"],
                "FAIL_TO_PASS": list(row["FAIL_TO_PASS"])[:50],
            })
        off += len(batch)
        if not batch or off >= data.get("num_rows_total", 0):
            break
    return rows


def fetch_repo_files(repo: str) -> dict[str, bytes]:
    url = f"https://codeload.github.com/swesmith/{repo}/tar.gz/HEAD"
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=600) as resp:
                raw = resp.read()
            break
        except Exception:  # noqa: BLE001
            if attempt == 5:
                raise
            time.sleep(10 * (attempt + 1))
    files: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile() or not member.name.endswith(".py"):
                continue
            rel = member.name.split("/", 1)[1] if "/" in member.name else member.name
            fh = tar.extractfile(member)
            if fh is not None:
                files[rel] = fh.read()
    return files


def find_function(source: str, func: str, cls: str | None) -> str | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in tree.body:
        if cls is None and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func:
            return func
        if isinstance(node, ast.ClassDef) and (cls is None or node.name == cls):
            for st in node.body:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name == func:
                    return f"{node.name}.{func}"
    return None


def resolve_entry(test_name: str, texts: dict[str, str]):
    if "::" not in test_name:
        return None
    path, rest = test_name.split("::", 1)
    parts = [re.sub(r"\[.*$", "", p) for p in rest.split("::")]
    func = parts[-1]
    cls = parts[-2] if len(parts) > 1 else None
    if path not in texts:
        return None
    q = find_function(texts[path], func, cls)
    return (path, q) if q else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-repo", type=int, default=45)
    parser.add_argument("--fetch-limit", type=int, default=300)
    parser.add_argument("--store", default=str(DEFAULT_STORE))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "instances.jsonl"
    if out_path.exists():
        print(f"{out_path} exists; nothing to do")
        return
    rng = random.Random(args.seed)
    writer = StoreWriter(args.store)
    instances: list[dict] = []
    for repo in REPOS:
        rows = fetch_repo_rows(repo, args.fetch_limit)
        rows = [r for r in rows if (r["problem_statement"] or "").strip()]
        rng.shuffle(rows)
        files = fetch_repo_files(repo)
        texts = {p: b.decode("utf-8", errors="replace") for p, b in files.items()}
        base = {p: writer.put_blob(b, git_blob_sha(b)) for p, b in files.items()}
        kept = 0
        for r in rows:
            if kept >= args.per_repo:
                break
            try:
                fps = [fp for fp in parse_patch(r["patch"]) if fp.path.endswith(".py")]
                if not fps:
                    continue
                snap = dict(base)
                new_texts: dict[str, str] = {}
                gold_funcs: set[str] = set()
                gold_files: set[str] = set()
                for fp in fps:
                    old = texts.get(fp.old_path) if fp.old_path else None
                    new = apply_file_patch(old, fp)
                    if new is None or fp.old_path != fp.new_path:
                        raise PatchError("file add/delete/rename")
                    data = new.encode("utf-8")
                    snap[fp.new_path] = writer.put_blob(data, git_blob_sha(data))
                    new_texts[fp.new_path] = new
                    gold_files.add(fp.new_path)
                    # the agent sees the buggy file (new side); a fix edits the same functions
                    for q in touched_functions(fp, old, new):
                        gold_funcs.add(f"{fp.new_path}::{q}")
            except PatchError:
                continue
            if not gold_funcs:
                continue
            view = dict(texts)
            view.update(new_texts)
            entry = None
            for test in r["FAIL_TO_PASS"]:
                entry = resolve_entry(test, view)
                if entry:
                    break
            if entry is None or entry[0] in gold_files:
                continue
            writer.put_snapshot(r["instance_id"], snap)
            instances.append({
                "id": r["instance_id"],
                "repo": repo,
                "problem_statement": r["problem_statement"],
                "entry_file": entry[0],
                "entry_function": entry[1],
                "gold_functions": sorted(gold_funcs),
                "gold_files": sorted(gold_files),
            })
            kept += 1
        writer.commit()
        print(f"{repo}: kept {kept} (from {len(rows)} rows, {len(files)} py files)", flush=True)
    writer.close()
    instances.sort(key=lambda x: x["id"])
    with out_path.open("w", encoding="utf-8") as fh:
        for inst in instances:
            fh.write(json.dumps(inst, sort_keys=True) + "\n")
    print(f"wrote {len(instances)} training problems")


if __name__ == "__main__":
    main()
