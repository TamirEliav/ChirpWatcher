"""(Re)compute song time and song bouts from stored window scores.

New files get their bouts while they are processed. This recomputes them for
files analysed before bouts existed, and after the threshold or reference
changed (rethreshold / rescore). Only files with at least one song window need
their audio re-read. With bout-edge refinement on (refine.py) Perch scores the
sound events at the bouts' edges; scores already in the database are reused.
"""
from __future__ import annotations

import time

import numpy as np

from chirpwatcher import audio, features


def effective_threshold(cfg, store) -> float:
    from chirpwatcher.song import default_threshold
    if cfg["song"].get("threshold") is not None:
        return float(cfg["song"]["threshold"])
    tags = " ".join(r[0] for r in store.con.execute("SELECT DISTINCT t2_model FROM files WHERE t2_model IS NOT NULL"))
    return default_threshold(tags)


def resegment(cfg, store, only_missing: bool = False, threshold: float | None = None,
              progress: bool = True, refiner=None) -> dict:
    """refiner: a refine.Refiner to set the bout edges by what the sound is (None: first pass only)."""
    thr = effective_threshold(cfg, store) if threshold is None else float(threshold)
    con = store.con
    missing = " AND song_bouts IS NULL" if only_missing else ""
    # Files without song windows: no bouts, no audio needed.
    n_empty = con.execute(
        f"""UPDATE files SET song_bouts=0, song_bout_sec=0 WHERE t2_done=1{missing} AND
            (t2_skipped=1 OR is_song IS NULL OR NOT EXISTS
             (SELECT 1 FROM windows w WHERE w.path=files.path AND w.score >= ?))""", (thr,)).rowcount
    con.execute("DELETE FROM bouts WHERE path IN (SELECT path FROM files WHERE song_bouts=0)")
    con.commit()
    todo = [r[0] for r in con.execute(
        f"""SELECT path FROM files WHERE t2_done=1 AND t2_skipped=0 AND is_song IS NOT NULL{missing} AND
            EXISTS (SELECT 1 FROM windows w WHERE w.path=files.path AND w.score >= ?)""", (thr,))]
    win_s = float(cfg["perch"]["window_seconds"])
    gap, mn = float(cfg["song"]["bout_gap_seconds"]), float(cfg["song"]["bout_min_seconds"])
    t0, n_bouts, errors = time.time(), 0, 0
    refined = refiner is not None and refiner.ready()
    sr32 = refiner.sr if refined else None
    batch: list[dict] = []

    def flush():
        nonlocal n_bouts
        res = refiner.refine(batch) if refined else {}
        for f in batch:
            b = res.get(f["path"], []) if refined else f["bouts"]
            store.save_bouts(f["path"], b, refined=refiner.cal["key"] if refined else None)
            n_bouts += len(b)
        batch.clear()

    for i, path in enumerate(todo):
        w = con.execute("SELECT start, score FROM windows WHERE path=? ORDER BY idx", (path,)).fetchall()
        try:
            x, sr = audio.load_mono(path, cfg["perch"]["channel"])
            t1 = features.compute(x, sr, cfg["tier1"])
        except Exception as err:  # file moved or unreadable: leave its bouts unknown
            errors += 1
            if errors <= 3:
                print(f"[bouts] cannot read {path}: {err}")
            continue
        scores = [np.nan if s is None else float(s) for _, s in w]
        vocal, bouts = features.song_bouts(t1, [s for s, _ in w], scores, thr, win_s, gap, mn)
        con.execute("UPDATE files SET song_sec=? WHERE path=?", (vocal, path))
        f = {"path": path, "t1": t1, "bouts": bouts}
        if refined and bouts:
            f["source"] = con.execute("SELECT source FROM files WHERE path=?", (path,)).fetchone()[0]
            f["x32"] = audio.resample(x, sr, sr32).astype(np.float32)
        batch.append(f)
        if len(batch) >= 100:
            flush()
        if (i + 1) % 500 == 0:
            con.commit()
            if progress:
                print(f"  bouts: {i + 1}/{len(todo)} song files ({(i + 1) / (time.time() - t0):.0f}/s)"
                      + (f", {refiner.perch_inputs:,} Perch inputs" if refined else ""), flush=True)
    flush()
    con.commit()
    from chirpwatcher import joins
    joins.link(cfg, store)
    joined = con.execute("SELECT COUNT(*) FROM bouts WHERE cont = 1").fetchone()[0]
    return {"threshold": thr, "song_files": len(todo), "bouts": n_bouts, "joined": joined, "empty": n_empty, "errors": errors,
            "seconds": time.time() - t0, "refined": refined, "perch": refiner.perch_inputs if refined else 0,
            "refine_thr": refiner.cal["thr"] if refined else None, "refine_lo": refiner.cal["lo"] if refined else None}


def missing_bouts(store) -> int:
    return store.con.execute("SELECT COUNT(*) FROM files WHERE t2_done=1 AND song_bouts IS NULL").fetchone()[0]
