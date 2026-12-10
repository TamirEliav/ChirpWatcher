"""A bird's Perch embeddings in one SQLite file: ``<bird output>/embeddings.sqlite``.

One row per recording: its window starts (float32) and embeddings (float16, windows x dims), the
model that made them, and a sequence number that grows with every write (so a reader can take
just what is new since it last looked). Re-embedding a recording replaces its row. Saves are
transactions, so a killed process never leaves a half-written file; reports can read while the
watcher writes (WAL).

Before 0.14 the embeddings were many small ``embeddings/*.npz`` files (one per save, later files
winning). They are converted into the database the first time it is opened, checked against the
files, and the files are then removed. Copy the bird with its watcher stopped (as for its main
database), or copy ``embeddings.sqlite`` with its ``-wal``/``-shm`` files.
"""
from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path

import numpy as np

FILE = "embeddings.sqlite"
OLD = "embeddings"  # the folder of .npz files used before

SCHEMA = """
CREATE TABLE IF NOT EXISTS emb (
    path TEXT PRIMARY KEY,
    seq INTEGER NOT NULL,
    model TEXT,
    n INTEGER NOT NULL,
    dim INTEGER NOT NULL,
    start BLOB NOT NULL,
    emb BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS emb_seq ON emb(seq);
"""


def _arrays(row) -> tuple[np.ndarray, np.ndarray]:
    n, dim, s, e = row
    return (np.frombuffer(s, np.float32, n),
            np.frombuffer(e, np.float16, n * dim).reshape(n, dim) if dim else np.zeros((n, 0), np.float16))


class Embeddings:
    """The bird's embeddings database. Converts old .npz files on opening."""

    def __init__(self, output_dir: Path, say=print):
        from chirpwatcher import guard
        self.output_dir = Path(output_dir)
        self.path = guard.refuse(self.output_dir / FILE, what="keep the embeddings in")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(self.path), timeout=60)
        # small pages: each recording's embeddings (a few KB) waste little space (a new file only)
        self.con.execute("PRAGMA page_size=1024")
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute("PRAGMA synchronous=NORMAL")
        self.con.executescript(SCHEMA)
        self.con.commit()
        if any((self.output_dir / OLD).glob("*.npz")):
            _convert(self, say)

    # ---------------------------------------------------------------- write --
    def put(self, items, model: str | None = None) -> None:
        """Save (path, starts, embeddings) of recordings, replacing what they had."""
        items = list(items)
        if not items:
            return
        with self.con:
            self.con.execute("BEGIN IMMEDIATE")
            seq = self.max_seq()
            rows = []
            for p, s, e in items:
                s = np.ascontiguousarray(s, np.float32)
                e = np.ascontiguousarray(e, np.float16)
                if e.ndim != 2 or len(e) != len(s):
                    raise ValueError(f"embeddings of {p}: {e.shape} for {len(s)} windows")
                seq += 1
                rows.append((str(p), seq, model, len(s), int(e.shape[1]), s.tobytes(), e.tobytes()))
            self.con.executemany("INSERT OR REPLACE INTO emb(path, seq, model, n, dim, start, emb) "
                                 "VALUES (?,?,?,?,?,?,?)", rows)

    # ----------------------------------------------------------------- read --
    def max_seq(self) -> int:
        return int(self.con.execute("SELECT COALESCE(MAX(seq), 0) FROM emb").fetchone()[0])

    def paths(self) -> set[str]:
        return {p for (p,) in self.con.execute("SELECT path FROM emb")}

    def __len__(self) -> int:
        return int(self.con.execute("SELECT COUNT(*) FROM emb").fetchone()[0])

    def get(self, path: str):
        r = self.con.execute("SELECT n, dim, start, emb FROM emb WHERE path=?", (str(path),)).fetchone()
        return _arrays(r) if r else None

    def get_many(self, paths) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        paths = list(dict.fromkeys(map(str, paths)))
        out = {}
        for i in range(0, len(paths), 500):
            chunk = paths[i:i + 500]
            q = "SELECT path, n, dim, start, emb FROM emb WHERE path IN (%s)" % ",".join("?" * len(chunk))
            for p, *r in self.con.execute(q, chunk):
                out[p] = _arrays(r)
        return out

    def load_all(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """path -> (window starts, embeddings) of every recording."""
        return {p: _arrays(r) for p, *r in self.con.execute("SELECT path, n, dim, start, emb FROM emb")}

    def since(self, seq: int):
        """(seq, path, starts, embeddings) saved after `seq`, oldest first."""
        for q, p, *r in self.con.execute("SELECT seq, path, n, dim, start, emb FROM emb WHERE seq > ? "
                                         "ORDER BY seq", (int(seq),)):
            yield q, p, *_arrays(r)

    def close(self):
        self.con.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_embeddings(output_dir: Path, say=print) -> Embeddings:
    return Embeddings(output_dir, say)


# ------------------------------------------------------------- conversion --
def _npz_groups(f: Path):
    """(path, starts, embeddings, model) per recording in one old .npz file, order kept."""
    with np.load(f, allow_pickle=False) as z:
        paths, starts, emb = z["path"], z["start"], z["embedding"]
        model = str(z["model"]) if "model" in z.files else None
    order = np.argsort(paths, kind="stable")
    paths, starts, emb = paths[order], starts[order], emb[order]
    bounds = np.flatnonzero(np.r_[True, paths[1:] != paths[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        yield str(paths[a]), starts[a:b], emb[a:b], model


def _lock(folder: Path):
    """Only one process converts; the others wait for it."""
    from chirpwatcher.runtime import pid_alive
    p = folder / ".converting"
    while True:
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as fh:
                fh.write(str(os.getpid()))
            return p
        except FileExistsError:
            try:
                pid = int(p.read_text() or 0)
            except (OSError, ValueError):
                pid = 0
            if not pid or not pid_alive(pid):
                try:
                    p.unlink()
                except OSError:
                    pass
                continue
            time.sleep(1)
            if not any(folder.glob("*.npz")):
                return None  # the other process finished it


def _convert(db: Embeddings, say=print) -> int:
    """Move the old embeddings/*.npz files into the database (later files win, as before), check
    every recording against the files, then remove the files. Returns recordings converted."""
    folder = db.output_dir / OLD
    lock = _lock(folder)
    if lock is None:
        return 0
    try:
        files = sorted(folder.glob("*.npz"))
        if not files:
            return 0
        t0 = time.time()
        say(f"[embeddings] {db.output_dir.name}: moving {len(files):,} embedding files into {FILE} (once)")
        latest: dict[str, str] = {}  # path -> file it comes from (the last one)
        bad = []
        for f in files:  # in order: a later file replaces what an earlier one had, as before
            try:
                groups = list(_npz_groups(f))
            except Exception as err:
                bad.append(f"{f.name}: {type(err).__name__}: {err}")
                continue
            db.put([(p, s, e) for p, s, e, _ in groups], groups[0][3] if groups else None)
            for p, *_ in groups:
                latest[p] = f.name
        # check: every recording as the last file that had it
        n = 0
        for f in files:
            if any(b.startswith(f.name + ":") for b in bad):
                continue
            want = {p: (s, e) for p, s, e, _ in _npz_groups(f) if latest.get(p) == f.name}
            got = db.get_many(want)
            for p, (s, e) in want.items():
                g = got.get(p)
                if g is None or not (np.array_equal(g[0], s.astype(np.float32))
                                     and np.array_equal(g[1], e.astype(np.float16))):
                    raise RuntimeError(f"[embeddings] check failed for {p} (from {f.name}); the .npz files are kept")
                n += 1
        if bad:
            say(f"[embeddings] {len(bad)} unreadable files kept in {folder}: " + "; ".join(bad[:3]))
        for f in files:
            if not any(b.startswith(f.name + ":") for b in bad):
                f.unlink()
        say(f"[embeddings] {db.output_dir.name}: {n:,} recordings in {FILE}, checked; "
            f"{len(files) - len(bad):,} files removed ({time.time() - t0:.0f} s)")
        return n
    finally:
        try:
            lock.unlink()
            folder.rmdir()  # only if empty
        except OSError:
            pass

