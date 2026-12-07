"""Re-score song windows from stored Perch embeddings (no audio, no Perch run).

Used after changing the reference songs, the trained head or the song method:
seconds to minutes instead of re-running Perch on every file. The "bird sound"
(species) score comes from Perch logits, which are not stored, so it is kept.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load_embeddings(output_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """path -> (window starts, embeddings). Later files win (re-runs overwrite)."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for f in sorted((output_dir / "embeddings").glob("*.npz")):
        z = np.load(f, allow_pickle=False)
        paths, starts, emb = z["path"], z["start"], z["embedding"]
        order = np.argsort(paths, kind="stable")
        paths, starts, emb = paths[order], starts[order], emb[order]
        bounds = np.flatnonzero(np.r_[True, paths[1:] != paths[:-1], True])
        for a, b in zip(bounds[:-1], bounds[1:]):
            out[str(paths[a])] = (starts[a:b], emb[a:b])
    return out


def requeue_missing_embeddings(cfg, store) -> int:
    """Files Perch scored whose embeddings never reached disk (e.g. the process was killed
    between a database commit and the next embeddings file) go back in the queue."""
    if not cfg["perch"]["store_embeddings"]:
        return 0
    have: set[str] = set()
    for f in (cfg.output_dir / "embeddings").glob("*.npz"):
        try:
            with np.load(f, allow_pickle=False) as z:
                have.update(map(str, np.unique(z["path"])))
        except Exception:
            continue
    scored = [r[0] for r in store.con.execute(
        "SELECT path FROM files WHERE t2_done=1 AND COALESCE(t2_skipped, 0)=0 AND n_windows > 0")]
    missing = [p for p in scored if p not in have]
    if missing:
        store.requeue_t2(missing)
    return len(missing)


def rescore(cfg, store) -> dict:
    from chirpwatcher.perch import shared_model
    from chirpwatcher.song import SongScorer

    model = shared_model(cfg["perch"]["model"], cfg["resources"]["device"], cfg["resources"].get("wsl"))
    scorer = SongScorer(cfg, model)
    if scorer.method == "zero_shot":
        raise SystemExit("zero_shot scores come from Perch logits, which are not stored; "
                         "use `scan --redo-perch` instead.")
    emb = load_embeddings(cfg.output_dir)
    rows = store.con.execute(
        "SELECT path, source FROM files WHERE t2_done=1 AND t2_skipped=0").fetchall()
    missing = [p for p, _ in rows if p not in emb]
    have = [(p, s) for p, s in rows if p in emb]

    updates, scored, unscored = [], [], []
    for i in range(0, len(have), 2000):
        chunk = have[i:i + 2000]
        e = np.concatenate([emb[p][1] for p, _ in chunk]).astype(np.float32)
        srcs = [s for p, s in chunk for _ in range(len(emb[p][0]))]
        sc = scorer.score(e, np.zeros((len(e), 1), np.float32), srcs)
        k = 0
        for p, _ in chunk:
            n = len(emb[p][0])
            v = sc[k:k + n]
            k += n
            updates += [(None if np.isnan(x) else float(x), p, j) for j, x in enumerate(v)]
            (unscored if np.all(np.isnan(v)) else scored).append(p)

    con = store.con
    con.executemany("UPDATE windows SET score=? WHERE path=? AND idx=?", updates)
    con.executemany("UPDATE files SET is_song=0, t2_model=? WHERE path=?", [(scorer.tag, p) for p in scored])
    con.executemany("UPDATE files SET is_song=NULL, song_windows=NULL, song_sec=NULL, song_score_max=NULL, "
                    "t2_model=? WHERE path=?", [(scorer.tag, p) for p in unscored])
    con.execute("UPDATE files SET song_score_max=(SELECT MAX(score) FROM windows w WHERE w.path=files.path) "
                "WHERE t2_done=1 AND t2_skipped=0 AND is_song IS NOT NULL")
    con.commit()
    store.rethreshold(scorer.threshold)
    return {"method": scorer.method, "threshold": scorer.threshold, "files": len(scored),
            "unscored": len(unscored), "no_embeddings": len(missing)}


def reference_labels(cfg, store, scorer, song_above: float = 0.7, not_song_below: float = 0.3,
                     n_not_song: int = 3000, seed: int = 0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Song / not-song training examples from the bird's own windows, labelled by the reference.

    A reference centroid ranks clear song high and most other sounds low, but one centroid
    cannot draw a sharp line between short song phrases and calls. The windows it is sure
    about (song >= `song_above`; a random sample of those < `not_song_below`) train a head
    that can. Windows in between are left out.
    """
    emb = load_embeddings(cfg.output_dir)
    rows = [(p, s) for p, s in store.con.execute(
        "SELECT path, source FROM files WHERE t2_done=1 AND t2_skipped=0") if p in emb]
    keys: list[tuple[str, int]] = []
    scores: list[np.ndarray] = []
    for i in range(0, len(rows), 2000):
        chunk = rows[i:i + 2000]
        e = np.concatenate([emb[p][1] for p, _ in chunk]).astype(np.float32)
        srcs = [s for p, s in chunk for _ in range(len(emb[p][0]))]
        scores.append(scorer.score(e, np.zeros((len(e), 1), np.float32), srcs))
        keys += [(p, j) for p, _ in chunk for j in range(len(emb[p][0]))]
    sc = np.concatenate(scores) if scores else np.zeros(0, np.float32)
    pos = np.flatnonzero(sc >= song_above)
    neg = np.flatnonzero(sc < not_song_below)
    rng = np.random.default_rng(seed)
    if len(neg) > n_not_song:
        neg = np.sort(rng.choice(neg, n_not_song, replace=False))
    pick = np.r_[pos, neg]
    X = np.stack([emb[keys[k][0]][1][keys[k][1]] for k in pick]).astype(np.float32) if len(pick) else \
        np.zeros((0, 1), np.float32)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    info = {"windows": int(np.isfinite(sc).sum()), "song": int(len(pos)), "not_song": int(len(neg)),
            "song_files": len({keys[k][0] for k in pos})}
    return X, y, info
