"""Content-addressed store of Python-only repository snapshots.

One SQLite file holds every snapshot the gym uses:

* ``blobs(sha, z)``: zlib-compressed file contents keyed by their git blob sha.
* ``files(snapshot, path, sha)``: which blob sits at which path in which snapshot.

A snapshot id is the instance id of a localization problem. Only ``.py`` files
are stored. ``Snapshot`` gives read access; ``materialize`` writes a snapshot
to a directory for tools that need a real file tree.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
import zlib
from functools import lru_cache
from pathlib import Path

DEFAULT_STORE = Path(
    os.environ.get("REPO_STORE", Path(__file__).resolve().parents[1] / "downloads" / "repo_store.sqlite")
)


def git_blob_sha(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data).hexdigest()


class RepoStore:
    """Read-only access to the snapshot store (thread-safe, one connection per thread)."""

    def __init__(self, path: str | Path = DEFAULT_STORE) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(
                f"repository store not found at {self.path}; run scripts/download.sh"
            )
        self._local = threading.local()

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            uri = f"file:{self.path}?mode=ro&immutable=1"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            self._local.conn = conn
        return conn

    def snapshot_ids(self) -> list[str]:
        rows = self._conn().execute("SELECT DISTINCT snapshot FROM files").fetchall()
        return sorted(r[0] for r in rows)

    def has_snapshot(self, snapshot: str) -> bool:
        row = self._conn().execute(
            "SELECT 1 FROM files WHERE snapshot=? LIMIT 1", (snapshot,)
        ).fetchone()
        return row is not None

    def tree(self, snapshot: str) -> dict[str, str]:
        rows = self._conn().execute(
            "SELECT path, sha FROM files WHERE snapshot=?", (snapshot,)
        ).fetchall()
        if not rows:
            raise KeyError(f"unknown snapshot {snapshot!r}")
        return {path: sha for path, sha in rows}

    def blob(self, sha: str) -> str:
        return _blob_text(self, sha)

    def snapshot(self, snapshot: str) -> "Snapshot":
        return Snapshot(self, snapshot)


@lru_cache(maxsize=20000)
def _blob_text_cached(store_path: str, sha: str, data: bytes) -> str:
    return zlib.decompress(data).decode("utf-8", errors="replace")


def _blob_text(store: RepoStore, sha: str) -> str:
    row = store._conn().execute("SELECT z FROM blobs WHERE sha=?", (sha,)).fetchone()
    if row is None:
        raise KeyError(f"missing blob {sha}")
    return _blob_text_cached(str(store.path), sha, bytes(row[0]))


class Snapshot:
    """A repository at one point in time (Python files only)."""

    def __init__(self, store: RepoStore, snapshot_id: str) -> None:
        self.store = store
        self.id = snapshot_id
        self.files = store.tree(snapshot_id)

    def paths(self) -> list[str]:
        return sorted(self.files)

    def exists(self, path: str) -> bool:
        return normalize_path(path) in self.files

    def sha(self, path: str) -> str:
        return self.files[normalize_path(path)]

    def read(self, path: str) -> str:
        return self.store.blob(self.files[normalize_path(path)])

    def materialize(self, dest: str | Path) -> Path:
        dest = Path(dest)
        for path, sha in self.files.items():
            target = dest / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(self.store.blob(sha), encoding="utf-8")
        return dest


def normalize_path(path: str) -> str:
    path = path.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


class StoreWriter:
    """Append-only writer used by the data build scripts."""

    def __init__(self, path: str | Path = DEFAULT_STORE) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute("PRAGMA journal_mode=OFF")
        self.conn.execute("PRAGMA synchronous=OFF")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS blobs (sha TEXT PRIMARY KEY, z BLOB NOT NULL)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS files (snapshot TEXT NOT NULL, path TEXT NOT NULL, "
            "sha TEXT NOT NULL, PRIMARY KEY (snapshot, path))"
        )
        self._known: set[str] = {r[0] for r in self.conn.execute("SELECT sha FROM blobs")}

    def has_blob(self, sha: str) -> bool:
        return sha in self._known

    def put_blob(self, data: bytes, sha: str | None = None) -> str:
        sha = sha or git_blob_sha(data)
        if sha not in self._known:
            self.conn.execute(
                "INSERT OR IGNORE INTO blobs (sha, z) VALUES (?, ?)", (sha, zlib.compress(data, 6))
            )
            self._known.add(sha)
        return sha

    def has_snapshot(self, snapshot: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM files WHERE snapshot=? LIMIT 1", (snapshot,)
        ).fetchone()
        return row is not None

    def put_snapshot(self, snapshot: str, files: dict[str, str]) -> None:
        self.conn.execute("DELETE FROM files WHERE snapshot=?", (snapshot,))
        self.conn.executemany(
            "INSERT INTO files (snapshot, path, sha) VALUES (?, ?, ?)",
            [(snapshot, path, sha) for path, sha in sorted(files.items())],
        )

    def read_blob(self, sha: str) -> bytes:
        row = self.conn.execute("SELECT z FROM blobs WHERE sha=?", (sha,)).fetchone()
        if row is None:
            raise KeyError(sha)
        return zlib.decompress(row[0])

    def commit(self) -> None:
        self.conn.commit()

    def close(self) -> None:
        self.conn.commit()
        self.conn.execute("CREATE INDEX IF NOT EXISTS files_snapshot ON files(snapshot)")
        self.conn.commit()
        self.conn.close()
