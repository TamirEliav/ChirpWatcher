"""Song development (optional, ``development.enabled``): how the song changes from day to day,
from the Perch embeddings of each day's song windows.

* **Maturation**: similarity of each day's song to a target, by default the song of the last
  ``target_days`` days (the bird's current song), or a tutor/adult reference
  (``development.tutor`` folders, embedded once with ``chirpwatcher development --tutor``).
  Rising to a plateau = the song converging on its final (or the tutor's) form.
* **Variability**: spread of each day's song windows around that day's average song. Falling =
  the song becoming more stereotyped (crystallising).
* **Day-to-day change**: distance between the average song of a day and of the day before.

The song windows are a sample (up to ``per_day`` per day), kept in
``<output>/models/development_sample.npz`` and updated with new embedding files only; a change of
threshold or song model rebuilds it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from chirpwatcher.song import _unit, purified_centroid

SAMPLE = "development_sample.npz"
TUTOR = "tutor_centroid.npy"
MIN_WINDOWS = 10


def _paths(cfg) -> tuple[Path, Path]:
    m = cfg.output_dir / "models"
    return m / SAMPLE, m / TUTOR


def _signature(cfg, store) -> str:
    from chirpwatcher.segment import effective_threshold
    tags = sorted(r[0] for r in store.con.execute("SELECT DISTINCT t2_model FROM files WHERE t2_model IS NOT NULL"))
    return json.dumps([round(effective_threshold(cfg, store), 4), tags, int(cfg["development"]["per_day"]),
                       int(cfg["report"]["day_start_hour"])])


def _load(p: Path, sig: str) -> dict:
    empty = {"day": np.array([], "U10"), "path": np.array([], "U1"), "start": np.zeros(0, np.float32),
             "emb": np.zeros((0, 0), np.float16), "seen": {}, "files": []}
    if not p.exists():
        return empty
    try:
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            if meta.get("sig") != sig:
                return empty
            return {"day": z["day"], "path": z["path"], "start": z["start"], "emb": z["emb"],
                    "seen": meta["seen"], "files": meta["files"]}
    except Exception:
        return empty


def update_sample(cfg, store, progress=print) -> dict:
    """The per-day sample of song-window embeddings, brought up to date with new embedding files."""
    from chirpwatcher.segment import effective_threshold
    p, _ = _paths(cfg)
    sig = _signature(cfg, store)
    s = _load(p, sig)
    files = sorted((cfg.output_dir / "embeddings").glob("*.npz"))
    new = [f for f in files if f.name not in set(s["files"])]
    if not new:
        return s
    shift = int(cfg["report"]["day_start_hour"])
    thr = effective_threshold(cfg, store)
    w = pd.read_sql_query("SELECT w.path, w.start, f.rec_time FROM windows w JOIN files f USING(path) "
                          "WHERE w.score >= ? AND f.rec_time IS NOT NULL", store.con, params=(thr,))
    day = (pd.to_datetime(w["rec_time"], format="ISO8601", errors="coerce") - pd.Timedelta(hours=shift)).dt.date
    song = {(pth, round(float(st), 3)): str(d) for pth, st, d in zip(w["path"], w["start"], day)}
    cap = int(cfg["development"]["per_day"])
    rng = np.random.default_rng(len(s["files"]))
    days, paths, starts = list(s["day"]), list(s["path"]), list(s["start"])
    embs = list(s["emb"]) if len(s["emb"]) else []
    by_day: dict[str, list[int]] = {}
    for i, d in enumerate(days):
        by_day.setdefault(str(d), []).append(i)
    seen = dict(s["seen"])
    for f in new:
        try:
            with np.load(f, allow_pickle=False) as z:
                fp, fs = z["path"], z["start"]
                hit = [j for j in range(len(fp)) if (str(fp[j]), round(float(fs[j]), 3)) in song]
                if not hit:
                    continue
                E = z["embedding"][hit]
        except Exception as err:
            progress(f"[development] skipped {f.name}: {type(err).__name__}: {err}")
            continue
        for k, j in enumerate(hit):
            d = song[(str(fp[j]), round(float(fs[j]), 3))]
            seen[d] = seen.get(d, 0) + 1
            slots = by_day.setdefault(d, [])
            if len(slots) < cap:  # reservoir sampling: every song window of the day equally likely
                slots.append(len(days))
                days.append(d), paths.append(str(fp[j])), starts.append(float(fs[j])), embs.append(E[k])
            else:
                r = int(rng.integers(0, seen[d]))
                if r < cap:
                    i = slots[r]
                    paths[i], starts[i], embs[i] = str(fp[j]), float(fs[j]), E[k]
    out = {"day": np.array(days, "U10"), "path": np.array(paths), "start": np.array(starts, np.float32),
           "emb": np.array(embs, np.float16) if embs else np.zeros((0, 0), np.float16), "seen": seen,
           "files": [f.name for f in files]}
    from chirpwatcher import guard
    guard.refuse(p, cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez(tmp, day=out["day"], path=out["path"], start=out["start"], emb=out["emb"],
             meta=json.dumps({"sig": sig, "seen": seen, "files": out["files"]}))
    tmp.replace(p)
    return out


def tutor_signature(cfg) -> str:
    from chirpwatcher import archives
    from chirpwatcher.song import _audio_files
    files = _audio_files([str(x) for x in (cfg["development"].get("tutor") or [])])
    return json.dumps([(str(f), *archives.stat(f)) for f in files])


def tutor_centroid(cfg) -> np.ndarray | None:
    """The tutor/adult reference's song centroid, if it was computed for the current folders."""
    _, p = _paths(cfg)
    meta = p.with_suffix(".json")
    if not cfg["development"].get("tutor") or not p.exists() or not meta.exists():
        return None
    try:
        if json.loads(meta.read_text(encoding="utf-8")).get("sig") != tutor_signature(cfg):
            return None
        return np.load(p)
    except Exception:
        return None


def compute_tutor(cfg, model) -> int:
    """Embed the tutor folders with Perch (cached) and store their song centroid. Returns the file count."""
    from chirpwatcher.song import reference_centroid
    c, n = reference_centroid(cfg, model, [str(x) for x in cfg["development"]["tutor"]])
    _, p = _paths(cfg)
    from chirpwatcher import guard
    guard.refuse(p, cfg)
    np.save(p, c)
    p.with_suffix(".json").write_text(json.dumps({"sig": tutor_signature(cfg)}), encoding="utf-8")
    return n


def day_stats(cfg, s: dict) -> tuple[pd.DataFrame, str]:
    """Per day: similarity to the target (median, quartiles), spread around the day's own average,
    and the change from the day before. Returns (table, target description)."""
    if not len(s["day"]) or s["emb"].ndim != 2 or s["emb"].shape[1] == 0:
        return pd.DataFrame(), ""
    E = _unit(s["emb"].astype(np.float32))
    days = np.array(s["day"])
    uniq = sorted(set(days))
    ok = [d for d in uniq if (days == d).sum() >= MIN_WINDOWS]
    if not ok:
        return pd.DataFrame(), ""
    tut = tutor_centroid(cfg)
    if tut is not None:
        target, what = _unit(tut.astype(np.float32)), "the tutor / adult song"
    else:
        k = int(cfg["development"]["target_days"])
        last = ok[-k:]
        target = purified_centroid(E[np.isin(days, last)])
        what = f"the song of the last {len(last)} day{'s' if len(last) > 1 else ''} ({last[0]}" + \
               (f" to {last[-1]})" if len(last) > 1 else ")")
    rows, prev = [], None
    for d in ok:
        e = E[days == d]
        sim = e @ target
        c = _unit(e.mean(axis=0))
        spread = 1 - e @ c
        rows.append({"day": pd.Timestamp(d).date(), "n": len(e), "seen": int(s["seen"].get(d, len(e))),
                     "sim_med": float(np.median(sim)), "sim_q25": float(np.quantile(sim, 0.25)),
                     "sim_q75": float(np.quantile(sim, 0.75)), "spread_med": float(np.median(spread)),
                     "spread_q25": float(np.quantile(spread, 0.25)), "spread_q75": float(np.quantile(spread, 0.75)),
                     "change": None if prev is None else float(1 - c @ prev)})
        prev = c
    return pd.DataFrame(rows), what
