"""Song bouts that run across back-to-back recordings.

A recorder that writes a continuous stream in pieces (e.g. 60 s files) cuts a song that crosses
the end of a file into two bouts, because every file is analysed on its own. With
``song.join_files`` on, a file's last bout and the next file's first bout are one bout when

* the next file (same source) starts within ``song.join_files_max_gap_seconds`` of the end of
  the file (before or after it: clocks and file lengths are not exact), and
* the silence across the boundary (end of the first bout to the end of its file, the time
  between the files, and the start of the next file to its first bout) is shorter than
  ``song.bout_gap_seconds``: the rule that joins song inside a file.

The pieces stay in ``bouts``, one row per file (the syllables and per-file views use them);
``bouts.cont = 1`` marks a piece that continues the bout of the previous file, and
``files.song_bouts`` counts only the bouts that start in the file, so summed counts are joined
counts (song time is unchanged: the pieces' durations add up). ``collapse`` turns pieces into
one row per bout. ``link`` is cheap and idempotent: it runs after every analysis pass, after
`chirpwatcher bouts` and before the reports are written, so a settings change takes effect there.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd


def settings(cfg) -> tuple[bool, float, float]:
    s = cfg["song"]
    return (bool(s.get("join_files", True)), float(s.get("join_files_max_gap_seconds", 0.1)),
            float(s["bout_gap_seconds"]))


def _time(v) -> dt.datetime | None:
    try:
        return dt.datetime.fromisoformat(str(v))
    except (TypeError, ValueError):
        return None


def wanted(files: list[tuple], ends: dict, on: bool, max_gap: float, gap: float) -> set[str]:
    """Paths whose first bout continues the previous file's last bout.
    files: (path, source, rec_time, duration); ends: path -> (first onset, last offset)."""
    if not on:
        return set()
    rows = sorted(((str(s or ""), t, float(d), p) for p, s, r, d in files
                   if d is not None and (t := _time(r)) is not None), key=lambda x: x[:2])
    out = set()
    for (s1, t1, d1, p1), (s2, t2, _, p2) in zip(rows, rows[1:]):
        if s1 != s2 or p1 not in ends or p2 not in ends:
            continue
        between = (t2 - t1).total_seconds() - d1  # < 0: the files overlap a little
        if abs(between) > max_gap:
            continue
        silence = (d1 - ends[p1][1]) + max(between, 0.0) + ends[p2][0]
        if silence < gap:
            out.add(p2)
    return out


def link(cfg, store) -> int:
    """Set bouts.cont (and files.song_bouts) from the current bouts and settings; returns how many
    files changed. Changed files get a new updated_at, so the watcher rewrites their day's page."""
    con = store.con
    on, max_gap, gap = settings(cfg)
    ends = {p: (a, o) for p, a, o in con.execute("SELECT path, MIN(onset), MAX(offset) FROM bouts GROUP BY path")}
    files = con.execute("SELECT path, source, rec_time, duration FROM files WHERE rec_time IS NOT NULL").fetchall()
    want = wanted(files, ends, on, max_gap, gap)
    have = {p for (p,) in con.execute("SELECT DISTINCT path FROM bouts WHERE cont = 1")}
    change = (want - have) | (have - want)
    for p in change:
        c = int(p in want)
        con.execute("UPDATE bouts SET cont = CASE WHEN idx = (SELECT MIN(idx) FROM bouts WHERE path = ?) "
                    "THEN ? ELSE 0 END WHERE path = ?", (p, c, p))
        con.execute("UPDATE files SET song_bouts = (SELECT COUNT(*) FROM bouts WHERE path = ?) - ?, "
                    "updated_at = datetime('now','localtime') WHERE path = ?", (p, c, p))
    if change:
        con.commit()
    return len(change)


def collapse(b: pd.DataFrame) -> pd.DataFrame:
    """One row per bout from store.bouts_df() pieces. A joined bout keeps its first piece's path,
    onset, rec_time and time; its offset (seconds from the start of that file) and dur reach the
    end of its last piece; score is the best of the pieces. Adds n_files and parts: ((path,
    seconds from the start of the first file to the start of this one), ...) in order."""
    if b.empty:
        return b.assign(n_files=pd.Series(dtype=int), parts=pd.Series(dtype=object))
    cont = b["cont"].fillna(0).astype(int).to_numpy() if "cont" in b else None
    if cont is None or not cont.any():
        return b.assign(n_files=1, parts=[((p, 0.0),) for p in b["path"]])
    b = (b.assign(_src=b["source"].fillna("").astype(str)).sort_values(["_src", "time"], kind="stable")
         .reset_index(drop=True))
    starts = np.array(b["cont"].fillna(0).astype(int) == 0, dtype=bool)
    src = b["_src"].to_numpy()
    starts[0] = True
    starts[1:] |= src[1:] != src[:-1]
    first = np.flatnonzero(starts)
    last = np.r_[first[1:], len(b)] - 1
    path, rt = b["path"].astype(str).to_numpy(), b["rec_time"]
    end = rt + pd.to_timedelta(b["offset"].astype(float), unit="s")
    score = b["score"].astype(float).to_numpy()
    out = b.iloc[first].drop(columns="_src").reset_index(drop=True)
    joined = last > first
    end_last, t0 = end.iloc[last].reset_index(drop=True), rt.iloc[first].reset_index(drop=True)
    out["offset"] = np.where(joined, (end_last - t0).dt.total_seconds(), out["offset"].astype(float))
    out["dur"] = np.where(joined, (end_last - out["time"]).dt.total_seconds(), out["dur"].astype(float))
    out["score"] = [score[a:z + 1].max() for a, z in zip(first, last)]
    out["n_files"] = last - first + 1
    out["parts"] = [tuple((path[m], (rt.iloc[m] - rt.iloc[a]).total_seconds()) for m in range(a, z + 1))
                    if z > a else ((path[a], 0.0),) for a, z in zip(first, last)]
    return out


def page_links(bouts: pd.DataFrame, fidx: dict) -> dict:
    """For a report page: {file number: [next file number, seconds from the start of the file to
    the start of the next]} for every joined bout on the page (window.CW_JOIN, read by the player)."""
    out = {}
    if "parts" not in bouts or bouts.empty:
        return out
    for parts in bouts.loc[bouts["n_files"] > 1, "parts"]:
        for (p1, a1), (p2, a2) in zip(parts, parts[1:]):
            if p1 in fidx and p2 in fidx:
                out[int(fidx[p1])] = [int(fidx[p2]), round(a2 - a1, 4)]
    return out


def part_paths(bouts: pd.DataFrame) -> set:
    """Every recording a joined bout reaches into (they must be in the page's recordings list)."""
    if "parts" not in bouts or bouts.empty:
        return set()
    return {p for parts in bouts.loc[bouts["n_files"] > 1, "parts"] for p, _ in parts}
