#!/usr/bin/env python3
"""Build the SWE-bench Verified localization inputs.

For each of the 500 SWE-bench Verified issues this writes, to
``data/downloads/swebench_verified/instances.jsonl``, the problem inputs only:
issue text, repository, and an entry point (the test file and test function
the issue's failing test lives in, as in the paper's Appendix B). The
snapshot of the repository's Python files at the issue's base commit, with
the issue's test changes applied so that the entry test exists, goes into the
shared snapshot store ``data/downloads/repo_store.sqlite``.

The gold patch is never written anywhere by this script. Bare clones used to
read the base commits are deleted at the end (their history contains the
fixes).

Usage: python data/build_swebench_verified.py [--keep-clones]
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.repo_env.patches import PatchError, apply_file_patch, parse_patch  # noqa: E402
from data.repo_env.store import DEFAULT_STORE, StoreWriter, git_blob_sha  # noqa: E402

DATASET = "princeton-nlp/SWE-bench_Verified"
ROWS_URL = "https://datasets-server.huggingface.co/rows?dataset={ds}&config=default&split=test&offset={off}&length=100"
OUT_DIR = ROOT / "data" / "downloads" / "swebench_verified"
CLONE_DIR = ROOT / "data" / "downloads" / "_build" / "clones"
KEEP_FIELDS = ("instance_id", "repo", "base_commit", "problem_statement", "created_at", "version", "FAIL_TO_PASS", "test_patch")


def fetch_rows() -> list[dict]:
    rows: list[dict] = []
    off = 0
    while True:
        url = ROWS_URL.format(ds=DATASET.replace("/", "%2F"), off=off)
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=120) as resp:
                    data = json.loads(resp.read())
                break
            except Exception:  # noqa: BLE001
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        batch = [r["row"] for r in data["rows"]]
        # keep only the inputs; the gold patch and hints are dropped immediately
        rows.extend({k: r[k] for k in KEEP_FIELDS} for r in batch)
        off += len(batch)
        if not batch or off >= data.get("num_rows_total", 0):
            break
    return rows


def ensure_clone(repo: str) -> Path:
    CLONE_DIR.mkdir(parents=True, exist_ok=True)
    path = CLONE_DIR / (repo.replace("/", "_") + ".git")
    if not path.exists():
        tmp = path.with_suffix(".part")
        if tmp.exists():
            shutil.rmtree(tmp)
        subprocess.run(["git", "clone", "--bare", "--quiet", f"https://github.com/{repo}.git", str(tmp)], check=True)
        tmp.rename(path)
    return path


class GitReader:
    def __init__(self, git_dir: Path) -> None:
        self.git_dir = git_dir
        self.proc = subprocess.Popen(
            ["git", "--git-dir", str(git_dir), "cat-file", "--batch"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )

    def ls_py(self, commit: str) -> dict[str, str]:
        out = subprocess.run(
            ["git", "--git-dir", str(self.git_dir), "ls-tree", "-r", "-z", commit],
            check=True, stdout=subprocess.PIPE,
        ).stdout.decode("utf-8", errors="replace")
        files = {}
        for entry in out.split("\0"):
            if not entry:
                continue
            meta, path = entry.split("\t", 1)
            mode, kind, sha = meta.split()
            if kind == "blob" and path.endswith(".py") and mode != "120000":
                files[path] = sha
        return files

    def blob(self, sha: str) -> bytes:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write((sha + "\n").encode())
        self.proc.stdin.flush()
        header = self.proc.stdout.readline().decode().split()
        size = int(header[2])
        data = self.proc.stdout.read(size)
        self.proc.stdout.read(1)
        return data

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait()


# ----------------------------------------------------------------- entry points
DJANGO_RE = re.compile(r"^(\w+) \(([\w.]+)\)")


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


def resolve_entry(test_name: str, files: dict[str, str], read, patched_paths: list[str]):
    """Map one FAIL_TO_PASS test id to (file, qualified function) in the snapshot."""
    test_name = test_name.strip()
    if "::" in test_name:
        path, rest = test_name.split("::", 1)
        parts = [re.sub(r"\[.*$", "", p) for p in rest.split("::")]
        func = parts[-1]
        cls = parts[-2] if len(parts) > 1 else None
        if path in files:
            q = find_function(read(path), func, cls)
            if q:
                return path, q
        return None
    m = DJANGO_RE.match(test_name)
    if m:
        func, dotted = m.group(1), m.group(2)
        module, cls = dotted.rsplit(".", 1) if "." in dotted else (dotted, None)
        mod_path = module.replace(".", "/")
        for cand in (f"tests/{mod_path}.py", f"tests/{mod_path}/__init__.py", f"{mod_path}.py"):
            if cand in files:
                q = find_function(read(cand), func, cls)
                if q:
                    return cand, q
        return None
    func = re.sub(r"\[.*$", "", test_name)
    if not func.isidentifier():
        return None
    for path in patched_paths:
        if path in files:
            q = find_function(read(path), func, None)
            if q:
                return path, q
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-clones", action="store_true")
    parser.add_argument("--store", default=str(DEFAULT_STORE))
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "instances.jsonl"
    if out_path.exists():
        print(f"{out_path} exists; nothing to do")
        return

    rows = fetch_rows()
    print(f"fetched {len(rows)} SWE-bench Verified rows")
    writer = StoreWriter(args.store)
    by_repo: dict[str, list[dict]] = {}
    for r in rows:
        by_repo.setdefault(r["repo"], []).append(r)

    instances = []
    skipped: dict[str, str] = {}
    for repo, items in sorted(by_repo.items()):
        git_dir = ensure_clone(repo)
        reader = GitReader(git_dir)
        for r in items:
            iid = r["instance_id"]
            files = reader.ls_py(r["base_commit"])
            contents: dict[str, str] = {}

            def read(path: str) -> str:
                if path not in contents:
                    sha = files[path]
                    if writer.has_blob(sha):
                        contents[path] = writer.read_blob(sha).decode("utf-8", errors="replace")
                    else:
                        data = reader.blob(sha)
                        writer.put_blob(data, sha)
                        contents[path] = data.decode("utf-8", errors="replace")
                return contents[path]

            for path, sha in files.items():
                if not writer.has_blob(sha):
                    writer.put_blob(reader.blob(sha), sha)
            # add the issue's test changes so the entry test exists
            patched_paths = []
            try:
                for fp in parse_patch(r["test_patch"]):
                    if not fp.path.endswith(".py"):
                        continue
                    old = read(fp.old_path) if fp.old_path and fp.old_path in files else None
                    new = apply_file_patch(old, fp)
                    if fp.old_path and fp.old_path != fp.new_path:
                        files.pop(fp.old_path, None)
                    if new is None:
                        files.pop(fp.path, None)
                        continue
                    data = new.encode("utf-8")
                    sha = writer.put_blob(data, git_blob_sha(data))
                    files[fp.new_path] = sha
                    contents[fp.new_path] = new
                    patched_paths.append(fp.new_path)
            except PatchError as exc:
                skipped[iid] = f"test patch: {exc}"
                continue
            entry = None
            for test in json.loads(r["FAIL_TO_PASS"]):
                entry = resolve_entry(test, files, read, patched_paths)
                if entry:
                    break
            if entry is None:
                skipped[iid] = "no resolvable entry test"
                continue
            writer.put_snapshot(iid, files)
            instances.append({
                "id": iid,
                "repo": r["repo"],
                "created_at": r["created_at"],
                "version": r["version"],
                "problem_statement": r["problem_statement"],
                "entry_file": entry[0],
                "entry_function": entry[1],
            })
        reader.close()
        writer.commit()
        print(f"{repo}: {sum(1 for i in instances if i['repo'] == repo)} / {len(items)} usable", flush=True)

    writer.close()
    instances.sort(key=lambda x: x["id"])
    with out_path.open("w", encoding="utf-8") as fh:
        for inst in instances:
            fh.write(json.dumps(inst, sort_keys=True) + "\n")
    (OUT_DIR / "skipped.json").write_text(json.dumps(skipped, indent=1, sort_keys=True))
    print(f"wrote {len(instances)} instances, skipped {len(skipped)}")
    if not args.keep_clones:
        shutil.rmtree(CLONE_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
