"""SQLite store of per-file and per-window results.

One row per WAV in ``files``; one row per analysis window in ``windows``.
Stages are tracked with ``t1_done`` / ``t2_done`` so restarts never redo work.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path        TEXT PRIMARY KEY,
    source      TEXT,
    rec_time    TEXT,          -- ISO local wall-clock onset
    name_fmt    TEXT,
    size        INTEGER,
    mtime       REAL,
    duration    REAL,
    samplerate  INTEGER,
    channels    INTEGER,
    t1_done     INTEGER DEFAULT 0,
    peak_dbfs   REAL, rms_dbfs REAL, floor_db REAL, band_snr_db REAL,
    sound_sec   REAL, sound_frac REAL, n_syllables INTEGER, entropy REAL, clipped INTEGER,
    t2_done     INTEGER DEFAULT 0,
    t2_skipped  INTEGER DEFAULT 0, -- 1 = gated out by tier 1 (too little sound)
    t2_model    TEXT,
    n_windows   INTEGER,
    song_score_max REAL,
    song_windows   INTEGER,
    song_sec       REAL,           -- sound seconds inside song windows
    is_song        INTEGER,
    error       TEXT,
    updated_at  TEXT DEFAULT (datetime('now', 'localtime'))
);
CREATE INDEX IF NOT EXISTS idx_files_time ON files(rec_time);
CREATE INDEX IF NOT EXISTS idx_files_pending ON files(t1_done, t2_done);

CREATE TABLE IF NOT EXISTS windows (
    path    TEXT,
    idx     INTEGER,
    start   REAL,
    score   REAL,
    sound_sec REAL,
    PRIMARY KEY (path, idx)
);
"""


class Store:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(db_path), timeout=30)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.executescript(SCHEMA)

    def close(self):
        self.con.close()

    # ---- discovery -------------------------------------------------------
    def known(self) -> dict[str, tuple[int, float]]:
        return {p: (s, m) for p, s, m in self.con.execute("SELECT path, size, mtime FROM files")}

    def upsert_meta(self, rows: list[dict]):
        if not rows:
            return
        self.con.executemany(
            """INSERT INTO files (path, source, rec_time, name_fmt, size, mtime, duration, samplerate, channels, error)
               VALUES (:path, :source, :rec_time, :name_fmt, :size, :mtime, :duration, :samplerate, :channels, :error)
               ON CONFLICT(path) DO UPDATE SET
                 source=excluded.source, rec_time=excluded.rec_time, name_fmt=excluded.name_fmt,
                 size=excluded.size, mtime=excluded.mtime, duration=excluded.duration,
                 samplerate=excluded.samplerate, channels=excluded.channels, error=excluded.error,
                 t1_done=0, t2_done=0, updated_at=datetime('now','localtime')""",
            rows,
        )
        self.con.commit()

    def remove(self, paths: list[str]):
        self.con.executemany("DELETE FROM files WHERE path=?", [(p,) for p in paths])
        self.con.executemany("DELETE FROM windows WHERE path=?", [(p,) for p in paths])
        self.con.commit()

    # ---- processing ------------------------------------------------------
    def pending(self, need_t2: bool, limit: int | None = None) -> list[tuple[str, int, int]]:
        cond = "t1_done=0" + (" OR t2_done=0" if need_t2 else "")
        q = f"SELECT path, t1_done, t2_done FROM files WHERE error IS NULL AND ({cond}) ORDER BY rec_time"
        if limit:
            q += f" LIMIT {int(limit)}"
        return list(self.con.execute(q))

    def get_row(self, path: str) -> dict:
        cur = self.con.execute("SELECT * FROM files WHERE path=?", (path,))
        cols = [c[0] for c in cur.description]
        r = cur.fetchone()
        return dict(zip(cols, r)) if r else {}

    def save_t1(self, path: str, row: dict):
        sets = ", ".join(f"{k}=:{k}" for k in row)
        self.con.execute(f"UPDATE files SET {sets}, t1_done=1, updated_at=datetime('now','localtime') WHERE path=:path",
                         {**row, "path": path})

    def save_t2(self, path: str, row: dict, windows: list[tuple[int, float, float, float]]):
        sets = ", ".join(f"{k}=:{k}" for k in row)
        self.con.execute(f"UPDATE files SET {sets}, t2_done=1, updated_at=datetime('now','localtime') WHERE path=:path",
                         {**row, "path": path})
        self.con.execute("DELETE FROM windows WHERE path=?", (path,))
        self.con.executemany("INSERT INTO windows (path, idx, start, score, sound_sec) VALUES (?,?,?,?,?)",
                             [(path, *w) for w in windows])

    def set_error(self, path: str, msg: str):
        self.con.execute("UPDATE files SET error=? WHERE path=?", (msg[:500], path))

    def reset_t2(self):
        self.con.execute("UPDATE files SET t2_done=0, t2_skipped=0")
        self.con.execute("DELETE FROM windows")
        self.con.commit()

    def commit(self):
        self.con.commit()

    # ---- reporting -------------------------------------------------------
    def files_df(self) -> pd.DataFrame:
        df = pd.read_sql_query("SELECT * FROM files", self.con)
        df["rec_time"] = pd.to_datetime(df["rec_time"], format="ISO8601", errors="coerce")
        return df

    def windows_df(self, paths: list[str] | None = None) -> pd.DataFrame:
        if paths is None:
            return pd.read_sql_query("SELECT * FROM windows", self.con)
        out = []
        for i in range(0, len(paths), 900):
            chunk = paths[i:i + 900]
            q = f"SELECT * FROM windows WHERE path IN ({','.join('?' * len(chunk))})"
            out.append(pd.read_sql_query(q, self.con, params=chunk))
        return pd.concat(out) if out else pd.DataFrame(columns=["path", "idx", "start", "score", "sound_sec"])
