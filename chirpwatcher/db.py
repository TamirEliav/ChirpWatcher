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
    vocal_score_max REAL,          -- species score: any vocalization (calls or song)
    vocal_windows   INTEGER,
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
    vocal   REAL,
    PRIMARY KEY (path, idx)
);

-- Folders whose recordings are somewhere else now (see locate.py): old folder -> new place.
CREATE TABLE IF NOT EXISTS moved (
    old     TEXT PRIMARY KEY,
    new     TEXT
);

-- Song bouts: runs of song sound (see features.song_bouts); times from file start.
CREATE TABLE IF NOT EXISTS bouts (
    path    TEXT,
    idx     INTEGER,
    onset   REAL,
    offset  REAL,
    score   REAL,
    PRIMARY KEY (path, idx)
);

-- Perch scores of single sound events, masked (refine.py): kept so bouts can be re-cut without Perch.
CREATE TABLE IF NOT EXISTS event_scores (
    path    TEXT,
    s       REAL,               -- event start / end (s from file start, 4 decimals)
    e       REAL,
    score   REAL,
    key     TEXT,               -- refine.score_key: model, reference, masking
    PRIMARY KEY (path, s, e, key)
);
"""

# Columns added after the first release: (table, column, type).
MIGRATIONS = [
    ("files", "vocal_score_max", "REAL"),
    ("files", "vocal_windows", "INTEGER"),
    ("windows", "vocal", "REAL"),
    ("files", "song_bouts", "INTEGER"),     # number of song bouts (renditions) in the file
    ("files", "song_bout_sec", "REAL"),     # summed bout durations = song time
    ("bouts", "cont", "INTEGER DEFAULT 0"), # 1 = continues the previous file's last bout (joins.py)
    ("bouts", "raw_onset", "REAL"),         # the bout's edges from the first pass (before refine.py)
    ("bouts", "raw_offset", "REAL"),
    ("files", "refined", "TEXT"),           # refine.state_key of the file's bouts (NULL: first pass only)
]


class Store:
    def __init__(self, db_path: Path):
        from chirpwatcher import guard
        guard.refuse(db_path, what="keep the database in")
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self.con = sqlite3.connect(str(db_path), timeout=30)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.executescript(SCHEMA)
        for table, col, typ in MIGRATIONS:
            cols = {r[1] for r in self.con.execute(f"PRAGMA table_info({table})")}
            if col not in cols:
                self.con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
        self.con.commit()
        from chirpwatcher import locate
        for old, new in self.moves():  # this bird's recordings that moved: every reader finds them
            locate.add(old, new)

    # ---- recordings that moved (locate.py) ---------------------------------
    def moves(self) -> list[tuple[str, str]]:
        return [(o, n) for o, n in self.con.execute("SELECT old, new FROM moved")]

    def add_move(self, old: str, new: str):
        self.con.execute("INSERT OR REPLACE INTO moved (old, new) VALUES (?, ?)", (str(old), str(new)))
        self.con.commit()

    def paths(self) -> list[str]:
        return [p for (p,) in self.con.execute("SELECT path FROM files")]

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
        self.con.executemany("DELETE FROM bouts WHERE path=?", [(p,) for p in paths])
        self.con.executemany("DELETE FROM event_scores WHERE path=?", [(p,) for p in paths])
        self.con.commit()

    # ---- processing ------------------------------------------------------
    def pending(self, need_t2: bool, limit: int | None = None) -> list[tuple[str, int, int, str]]:
        """Unprocessed files, newest first, so the most recent recordings show up
        in reports right away even while an old backlog is being worked through."""
        cond = "t1_done=0" + (" OR t2_done=0" if need_t2 else "")
        q = (f"SELECT path, t1_done, t2_done, source FROM files WHERE error IS NULL AND ({cond}) "
             "ORDER BY rec_time DESC")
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

    def save_t2(self, path: str, row: dict, windows: list[tuple[int, float, float, float, float]],
                bouts: list[tuple[float, float, float]] | None = None):
        sets = ", ".join(f"{k}=:{k}" for k in row)
        self.con.execute(f"UPDATE files SET {sets}, t2_done=1, updated_at=datetime('now','localtime') WHERE path=:path",
                         {**row, "path": path})
        self.con.execute("DELETE FROM windows WHERE path=?", (path,))
        self.con.executemany("INSERT INTO windows (path, idx, start, score, sound_sec, vocal) VALUES (?,?,?,?,?,?)",
                             [(path, *w) for w in windows])
        self.save_bouts(path, bouts)

    def save_bouts(self, path: str, bouts: list[tuple] | None, refined: str | None = None):
        """Replace a file's bouts; None leaves song_bouts unknown (NULL). A bout is (onset, offset,
        score) from the first pass, or (onset, offset, score, raw_onset, raw_offset) refined with
        the settings `refined` (refine.state_key)."""
        self.con.execute("DELETE FROM bouts WHERE path=?", (path,))
        if bouts is None:
            self.con.execute("UPDATE files SET song_bouts=NULL, song_bout_sec=NULL, refined=NULL WHERE path=?", (path,))
            return
        rows = [(path, i, b[0], b[1], b[2], *(b[3:5] if len(b) >= 5 else (b[0], b[1]))) for i, b in enumerate(bouts)]
        self.con.executemany("INSERT INTO bouts (path, idx, onset, offset, score, raw_onset, raw_offset) "
                             "VALUES (?,?,?,?,?,?,?)", rows)
        self.con.execute("UPDATE files SET song_bouts=?, song_bout_sec=?, refined=? WHERE path=?",
                         (len(bouts), float(sum(b[1] - b[0] for b in bouts)), refined, path))
        if refined is not None:  # the day's pages show the new bouts (watcher: days updated since)
            self.con.execute("UPDATE files SET updated_at=datetime('now','localtime') WHERE path=?", (path,))

    def event_scores(self, path: str, key: str) -> dict:
        return {(s, e): v for s, e, v in self.con.execute(
            "SELECT s, e, score FROM event_scores WHERE path=? AND key=?", (path, key))}

    def save_event_scores(self, rows: list[tuple[str, float, float, float, str]]):
        self.con.executemany("INSERT OR REPLACE INTO event_scores (path, s, e, score, key) VALUES (?,?,?,?,?)", rows)

    def set_error(self, path: str, msg: str):
        self.con.execute("UPDATE files SET error=? WHERE path=?", (msg[:500], path))

    def requeue_t2(self, paths: list[str]):
        """Send these files back to Perch (their tier-1 results stay)."""
        for p in paths:
            self.con.execute("UPDATE files SET t2_done=0, t2_skipped=0, t2_model=NULL, n_windows=NULL, "
                             "song_score_max=NULL, song_windows=NULL, song_sec=NULL, is_song=NULL, "
                             "vocal_score_max=NULL, vocal_windows=NULL, song_bouts=NULL, song_bout_sec=NULL, refined=NULL "
                             "WHERE path=?", (p,))
            self.con.execute("DELETE FROM windows WHERE path=?", (p,))
            self.con.execute("DELETE FROM bouts WHERE path=?", (p,))
            self.con.execute("DELETE FROM event_scores WHERE path=?", (p,))
        self.con.commit()

    def reset_t2(self):
        self.con.execute("UPDATE files SET t2_done=0, t2_skipped=0, t2_model=NULL, n_windows=NULL, "
                         "song_score_max=NULL, song_windows=NULL, song_sec=NULL, is_song=NULL, "
                         "vocal_score_max=NULL, vocal_windows=NULL, song_bouts=NULL, song_bout_sec=NULL, refined=NULL")
        self.con.execute("DELETE FROM windows")
        self.con.execute("DELETE FROM bouts")
        self.con.execute("DELETE FROM event_scores")
        self.con.commit()

    def rethreshold(self, threshold: float) -> int:
        """Recompute song flags from stored window scores (no Perch run).
        Song time is the sum of per-window sound, exact for non-overlapping windows."""
        n = self.con.execute(
            """UPDATE files SET
                 song_windows = (SELECT COUNT(*) FROM windows w WHERE w.path=files.path AND w.score >= :t),
                 song_sec = (SELECT COALESCE(SUM(sound_sec), 0) FROM windows w
                             WHERE w.path=files.path AND w.score >= :t),
                 is_song = (SELECT COUNT(*) > 0 FROM windows w WHERE w.path=files.path AND w.score >= :t)
               WHERE t2_done=1 AND t2_skipped=0 AND is_song IS NOT NULL""", {"t": threshold}).rowcount
        self.con.commit()
        return n

    def commit(self):
        self.con.commit()

    # ---- reporting -------------------------------------------------------
    def files_df(self) -> pd.DataFrame:
        df = pd.read_sql_query("SELECT * FROM files", self.con)
        df["rec_time"] = pd.to_datetime(df["rec_time"], format="ISO8601", errors="coerce")
        return df

    def bouts_df(self, paths: list[str] | None = None, joined: bool = False) -> pd.DataFrame:
        """Bouts joined with their file's recording time; adds absolute onset 'time'.
        joined: one row per bout, a bout that runs into the next recording(s) as one row
        (see joins.collapse; with `paths`, only pieces of those files are read)."""
        q = "SELECT b.*, f.rec_time, f.source FROM bouts b JOIN files f ON f.path = b.path"
        if paths is None:
            df = pd.read_sql_query(q, self.con)
        else:
            parts = []
            for i in range(0, len(paths), 900):
                chunk = paths[i:i + 900]
                parts.append(pd.read_sql_query(q + f" WHERE b.path IN ({','.join('?' * len(chunk))})",
                                               self.con, params=chunk))
            df = pd.concat(parts) if parts else pd.DataFrame(
                columns=["path", "idx", "onset", "offset", "score", "rec_time", "source"])
        df["rec_time"] = pd.to_datetime(df["rec_time"], format="ISO8601", errors="coerce")
        df["time"] = df["rec_time"] + pd.to_timedelta(df["onset"].astype(float), unit="s")
        df["dur"] = df["offset"].astype(float) - df["onset"].astype(float)
        if joined:
            from chirpwatcher.joins import collapse
            df = collapse(df)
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
