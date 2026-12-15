"""Bout map: the bird's song bouts placed in 2-D by similarity, one dot per bout.

The sound map (embedmap) places fixed 5 s windows, cut at 0, 5, 10 s... of each recording: where
a bout falls in its windows is chance, and most windows also hold silence, calls or noise next to
the song. Here each bout is heard on its own and from its start:

  * 5 s Perch inputs aligned to the bout: the first starts LEAD s before its onset, the next ones
    5 s later each, the last ends LEAD s after its offset (as Perch's own framing, a remainder
    under 1 s gets no window of its own);
  * everything outside the bout (onset to offset) is replaced by the recording's own quiet
    background (refine.background, with short fades), so sounds next to the bout do not count;
  * the bout's embedding: the mean of its windows' (unit) embeddings ("mean"), or its first
    window only ("first": the start of the song, intro notes and first motifs; map.bout_embedding).

A sample of the bouts (at most map.bout_max_points, spread evenly over the days) is embedded,
reduced to 2-D (PCA, then UMAP, as the sound map) and clustered. It needs a Perch run, so it is
built on request (`chirpwatcher bout-map`, the clip chooser's "Build bout map"); bout embeddings
are cached in <output>/models/bout_embeddings.npz, so a rebuild embeds only new bouts.
"""
from __future__ import annotations

import datetime as dt
import inspect
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from chirpwatcher.song import _unit

MAP_NAME = "bout_map.npz"
CACHE_NAME = "bout_embeddings.npz"
VERSION = 1       # of how bouts are cut into Perch inputs (a change re-embeds them)
LEAD = 0.1        # seconds of background before the onset in a bout's first window
MIN_POINTS = 30
BATCH = 64        # Perch inputs per call


def map_path(cfg) -> Path:
    return cfg.output_dir / "models" / MAP_NAME


def cache_path(cfg) -> Path:
    return cfg.output_dir / "models" / CACHE_NAME


def candidates(cfg, store) -> pd.DataFrame:
    """Every song bout with its recording's time."""
    return pd.read_sql_query(
        "SELECT b.path, b.onset, b.offset, b.score, f.rec_time FROM bouts b JOIN files f USING(path) "
        "WHERE f.rec_time IS NOT NULL AND b.offset > b.onset", store.con)


def _meta(cfg) -> dict | None:
    p = map_path(cfg)
    if not p.exists():
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            return json.loads(str(z["meta"]))
    except Exception:  # noqa: BLE001
        return None


# ---- the Perch inputs of a bout ----------------------------------------------------------------
def window_starts(on: float, off: float, w: float = 5.0) -> list[float]:
    """Where (s in the recording) each of a bout's 5 s inputs starts."""
    a, z = on - LEAD, off + LEAD
    if z - a <= w:
        return [a]
    starts = list(np.arange(a, z - w + 1e-9, w))
    if z - (starts[-1] + w) > 1.0:
        starts.append(z - w)
    return [float(s) for s in starts]


def bout_inputs(x32: np.ndarray, sr: int, on: float, off: float, filler: np.ndarray, w: float = 5.0) -> np.ndarray:
    """A bout's Perch inputs: (n, w*sr), the bout's own sound, the rest the recording's background."""
    W = int(round(w * sr))
    fade = int(0.005 * sr)
    out = []
    for s in window_starts(on, off, w):
        x = np.resize(filler, W).astype(np.float32)  # the background, repeated if short
        i0 = int(round(s * sr))
        a, z = max(int(round(on * sr)), i0, 0), min(int(round(off * sr)), i0 + W, x32.size)
        if z > a:
            seg = x32[a:z]
            g = np.ones(z - a, np.float32)
            if z - a > 2 * fade:
                r = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade, dtype=np.float32))
                g[:fade], g[-fade:] = r, r[::-1]
            at = a - i0
            x[at:at + (z - a)] = g * seg + (1 - g) * x[at:at + (z - a)]
        out.append(x)
    return np.stack(out)


# ---- cache ----------------------------------------------------------------------------------
def _key(p, on, off) -> tuple[str, float, float]:
    return str(p), round(float(on), 3), round(float(off), 3)


def load_cache(cfg, model: str) -> dict[tuple, tuple[np.ndarray, np.ndarray]]:
    """(path, onset, offset) -> (mean embedding, first window's embedding)."""
    p = cache_path(cfg)
    if not p.exists():
        return {}
    try:
        with np.load(p, allow_pickle=False) as z:
            if str(z["model"]) != model or int(z["version"]) != VERSION:
                return {}
            keys = zip(z["path"].astype(str), z["onset"], z["offset"])
            mean, first = z["mean"].astype(np.float32), z["first"].astype(np.float32)
    except Exception:  # noqa: BLE001 - a broken cache is redone
        return {}
    return {_key(*k): (mean[i], first[i]) for i, k in enumerate(keys)}


def save_cache(cfg, model: str, d: dict):
    from chirpwatcher import guard
    p = guard.refuse(cache_path(cfg), cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(d)
    dim = len(next(iter(d.values()))[0]) if d else 0
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez_compressed(tmp, path=np.array([k[0] for k in keys], str), onset=np.array([k[1] for k in keys]),
                        offset=np.array([k[2] for k in keys]),
                        mean=np.array([d[k][0] for k in keys], np.float16).reshape(len(keys), dim),
                        first=np.array([d[k][1] for k in keys], np.float16).reshape(len(keys), dim),
                        model=model, version=VERSION)
    os.replace(tmp, p)


def embed_bouts(cfg, model, bouts: pd.DataFrame, progress=print) -> dict[tuple, tuple[np.ndarray, np.ndarray]]:
    """Embed bouts (path, onset, offset), file by file, Perch in batches. Unreadable files are skipped."""
    from chirpwatcher import audio
    from chirpwatcher.perch import SAMPLE_RATE
    from chirpwatcher.refine import background
    w = float(cfg["perch"]["window_seconds"])
    out: dict = {}
    pending: list[tuple[tuple, int]] = []  # (bout key, number of inputs)
    buf: list[np.ndarray] = []

    def flush():
        if not buf:
            return
        E = np.asarray(model.infer(np.concatenate(buf))[0], np.float32)
        k = 0
        for key, n in pending:
            e = _unit(E[k:k + n])
            out[key] = (_unit(e.mean(0)), e[0])
            k += n
        pending.clear()
        buf.clear()

    groups = list(bouts.groupby("path", sort=False))
    t0, last = time.time(), time.time()
    for gi, (p, g) in enumerate(groups):
        try:
            x, sr = audio.load_mono(p, cfg["perch"]["channel"])
            x = audio.resample(x, sr, SAMPLE_RATE)
        except Exception as e:  # noqa: BLE001
            progress(f"[bout-map] cannot read {p}: {e}")
            continue
        busy = list(zip(g["onset"], g["offset"]))
        filler = background(x, busy, SAMPLE_RATE)
        for on, off in busy:
            inp = bout_inputs(x, SAMPLE_RATE, float(on), float(off), filler, w)
            pending.append((_key(p, on, off), len(inp)))
            buf.append(inp)
            if sum(len(b) for b in buf) >= BATCH:
                flush()
        if time.time() - last > 20:
            last = time.time()
            progress(f"[bout-map] {gi + 1}/{len(groups)} recordings, {len(out)} bouts embedded "
                     f"({time.time() - t0:.0f}s)")
    flush()
    return out


# ---- the map --------------------------------------------------------------------------------
def _cut_into_syllables(cfg, b: pd.DataFrame) -> np.ndarray:
    """Which bouts the syllable analysis has cut (taken first: their dots show syllable letters)."""
    try:
        from chirpwatcher import syllables
        got = syllables.load(cfg)
    except Exception:
        got = None
    if got is None or not len(got[0]):
        return np.zeros(len(b), bool)
    cut = set(zip(got[0]["path"].astype(str), np.round(got[0]["bout_on"].astype(float), 3)))
    return np.array([(p, round(float(o), 3)) in cut for p, o in zip(b["path"], b["onset"])], bool)


def build(cfg, store, model=None, progress=print) -> dict | None:
    """Embed a sample of the bouts (cached ones are not redone), fit the map, save it."""
    from chirpwatcher import embedmap, refclips
    mcfg = cfg["map"]
    b = candidates(cfg, store)
    if len(b) < MIN_POINTS:
        progress(f"[bout-map] only {len(b)} song bouts; the bout map needs at least {MIN_POINTS}")
        return None
    t0 = time.time()
    s = embedmap.sample(b, int(mcfg.get("bout_max_points", 3000)), int(cfg["report"]["day_start_hour"]),
                        prefer=_cut_into_syllables(cfg, b))
    name = refclips.model_name(cfg)
    cache = load_cache(cfg, name)
    keys = [_key(*r) for r in zip(s["path"], s["onset"], s["offset"])]
    todo = s[[k not in cache for k in keys]]
    progress(f"[bout-map] {len(s):,} of {len(b):,} bouts on the map; {len(todo):,} to embed with Perch")
    if len(todo):
        if model is None:
            from chirpwatcher.perch import shared_model
            model = shared_model(cfg["perch"]["model"], cfg["resources"]["device"], cfg["resources"].get("wsl"))
        cache.update(embed_bouts(cfg, model, todo, progress))
        live = {_key(*r) for r in zip(b["path"], b["onset"], b["offset"])}  # bouts re-cut since: dropped
        save_cache(cfg, name, {k: v for k, v in cache.items() if k in live})
    ok = np.array([k in cache for k in keys])
    s, keys = s[ok].reset_index(drop=True), [k for k, o in zip(keys, ok) if o]
    if len(s) < MIN_POINTS:
        progress(f"[bout-map] only {len(s)} bouts could be embedded; the bout map needs at least {MIN_POINTS}")
        return None
    mode = "first" if str(mcfg.get("bout_embedding", "mean")) == "first" else "mean"
    E = np.stack([cache[k][0 if mode == "mean" else 1] for k in keys])
    threads = str(max(1, int(cfg["resources"].get("max_threads", 4))))
    os.environ.setdefault("NUMBA_NUM_THREADS", threads)
    from sklearn.decomposition import PCA
    X = PCA(n_components=min(50, len(s) - 1, E.shape[1]), random_state=0).fit_transform(_unit(E))
    UMAP = embedmap._umap_class()
    kw = dict(n_neighbors=min(int(mcfg["n_neighbors"]), len(s) - 1), min_dist=float(mcfg["min_dist"]), n_jobs=int(threads))
    if "compatibility_layout" in inspect.signature(UMAP.__init__).parameters:
        kw["compatibility_layout"] = True
    xy = UMAP(**kw).fit_transform(X).astype(np.float32)
    cl = embedmap.clusters(xy)
    meta = {"n_bouts": int(len(b)), "n_points": int(len(s)), "built": dt.datetime.now().isoformat(" ", "seconds"),
            "seconds": round(time.time() - t0, 1), "embedding": mode, "model": name, "version": VERSION}
    p = map_path(cfg)
    from chirpwatcher import guard
    guard.refuse(p, cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez_compressed(tmp, path=s["path"].to_numpy(str), onset=s["onset"].to_numpy(np.float64),
                        offset=s["offset"].to_numpy(np.float64), x=xy[:, 0], y=xy[:, 1], cluster=cl,
                        meta=json.dumps(meta))
    os.replace(tmp, p)
    progress(f"[bout-map] {len(s):,} bouts, {cl.max() + 1} clusters, in {meta['seconds']:.0f}s -> {p}")
    return meta


def load(cfg, store) -> pd.DataFrame | None:
    """The cached bout map with the bouts' current scores and times (bouts re-cut since: left out).
    Columns as the sound map's (start = onset), plus end (= offset)."""
    p = map_path(cfg)
    if not p.exists():
        return None
    with np.load(p, allow_pickle=False) as z:
        m = pd.DataFrame({"path": z["path"].astype(str), "start": z["onset"], "end": z["offset"], "x": z["x"],
                          "y": z["y"], "cluster": z["cluster"]})
        meta = json.loads(str(z["meta"]))
    b = candidates(cfg, store)
    b["k"], b["k2"] = b["onset"].round(3), b["offset"].round(3)
    m["k"], m["k2"] = m["start"].round(3), m["end"].round(3)
    m = m.merge(b[["path", "k", "k2", "score", "rec_time"]], on=["path", "k", "k2"], how="inner").drop(columns=["k", "k2"])
    m["vocal"] = np.nan
    m["rec_time"] = pd.to_datetime(m["rec_time"], format="ISO8601", errors="coerce")
    m["time"] = m["rec_time"] + pd.to_timedelta(m["start"], unit="s")
    m = m.sample(frac=1.0, random_state=0).reset_index(drop=True)
    m.attrs["meta"] = {**meta, "kind": "bouts"}
    return m


def embeddings_of(cfg, m: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(ok, embeddings) of the bout map's rows, from the cache, as the map was built (mean / first)."""
    from chirpwatcher import refclips
    cache = load_cache(cfg, refclips.model_name(cfg))
    j = 0 if m.attrs.get("meta", {}).get("embedding", "mean") == "mean" else 1
    ok = np.zeros(len(m), bool)
    E = None
    for i, k in enumerate(_key(*r) for r in zip(m["path"], m["start"], m["end"])):
        v = cache.get(k)
        if v is None:
            continue
        if E is None:
            E = np.zeros((len(m), len(v[j])), np.float32)
        E[i], ok[i] = v[j], True
    return ok, (E if E is not None else np.zeros((len(m), 0), np.float32))
