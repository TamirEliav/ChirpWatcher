"""Sound map: the bird's analysed 5 s windows placed in 2-D by similarity (UMAP of Perch embeddings).

Windows that sound alike land close together, so song renditions, each call type and
noise form separate islands. The map is a sample (at most ``map.max_points`` windows with
sound, spread evenly over the days) and is cached in ``<output>/models/embedding_map.npz``.
It is rebuilt when the number of windows with sound has grown by ``map.rebuild_growth``
(25 %) since, or on request (``chirpwatcher map``). Scores are not stored in it: colours
always show the current song and bird-sound scores, so a re-score needs no rebuild.

Islands are also found automatically (HDBSCAN on the 2-D map): "clusters" in the
report page and in the GUI clip chooser.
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

MAP_NAME = "embedding_map.npz"
MIN_POINTS = 100


def map_path(cfg) -> Path:
    return cfg.output_dir / "models" / MAP_NAME


def candidates(cfg, store) -> pd.DataFrame:
    """Analysed windows with some sound in them (the map's population)."""
    w = pd.read_sql_query(
        "SELECT w.path, w.start, w.sound_sec, f.rec_time FROM windows w JOIN files f USING(path) "
        "WHERE w.sound_sec >= ? AND f.rec_time IS NOT NULL",
        store.con, params=(float(cfg["map"]["min_sound_sec"]),))
    return w


def _meta(cfg) -> dict | None:
    p = map_path(cfg)
    if not p.exists():
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            return json.loads(str(z["meta"]))
    except Exception:
        return None


def needs_build(cfg, store) -> bool:
    n = int(store.con.execute("SELECT COUNT(*) FROM windows WHERE sound_sec >= ?",
                              (float(cfg["map"]["min_sound_sec"]),)).fetchone()[0])
    if n < MIN_POINTS:
        return False
    m = _meta(cfg)
    if m is None:
        return True
    return n > m["n_candidates"] * (1 + float(cfg["map"]["rebuild_growth"]))


def sample(w: pd.DataFrame, max_points: int, day_start_hour: int = 0, seed: int = 0) -> pd.DataFrame:
    """At most max_points rows, as evenly over the days as possible (all of a quiet day)."""
    if len(w) <= max_points:
        return w.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    day = (pd.to_datetime(w["rec_time"], format="ISO8601") - pd.Timedelta(hours=day_start_hour)).dt.date
    counts = day.value_counts().to_numpy()
    lo, hi = 0, int(counts.max())  # largest per-day quota that fits
    while lo < hi:
        q = (lo + hi + 1) // 2
        if np.minimum(counts, q).sum() <= max_points:
            lo = q
        else:
            hi = q - 1
    r = pd.Series(rng.random(len(w)), index=w.index)
    rank = r.groupby(day.to_numpy()).rank(method="first")
    return w[rank <= max(1, lo)].reset_index(drop=True)


def _embeddings(output_dir: Path, w: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Embeddings of the rows of w (path, start), reading one stored file at a time."""
    want: dict[str, dict[float, int]] = {}
    for i, (p, s) in enumerate(zip(w["path"], w["start"])):
        want.setdefault(p, {})[round(float(s), 3)] = i
    ok = np.zeros(len(w), bool)
    out: np.ndarray | None = None
    for f in sorted((output_dir / "embeddings").glob("*.npz")):  # later files win, as in rescore
        with np.load(f, allow_pickle=False) as z:
            paths = z["path"]
            hit = np.isin(paths, list(want))
            if not hit.any():
                continue
            idx = np.flatnonzero(hit)
            starts, emb = z["start"][idx], None
            rows, dest = [], []
            for k, j in enumerate(idx):
                i = want[str(paths[j])].get(round(float(starts[k]), 3))
                if i is not None:
                    rows.append(j)
                    dest.append(i)
            if not rows:
                continue
            emb = z["embedding"][rows]
            if out is None:
                out = np.zeros((len(w), emb.shape[1]), np.float32)
            out[dest] = emb
            ok[dest] = True
    if out is None:
        out = np.zeros((len(w), 0), np.float32)
    return ok, out


def build(cfg, store, force: bool = True, progress=print) -> dict | None:
    """Fit the map and cache it. Returns its metadata (None: too few windows)."""
    mcfg = cfg["map"]
    w = candidates(cfg, store)
    if len(w) < MIN_POINTS:
        progress(f"[map] only {len(w)} windows with sound; the map needs at least {MIN_POINTS}")
        return None
    t0 = time.time()
    s = sample(w, int(mcfg["max_points"]), int(cfg["report"]["day_start_hour"]))
    ok, E = _embeddings(cfg.output_dir, s)
    s, E = s[ok].reset_index(drop=True), E[ok]
    if len(s) < MIN_POINTS:
        progress(f"[map] only {len(s)} windows have stored embeddings; the map needs at least {MIN_POINTS}")
        return None
    progress(f"[map] {len(s):,} of {len(w):,} windows with sound; reducing 1536-d embeddings to 2-D (UMAP)...")
    threads = str(max(1, int(cfg["resources"].get("max_threads", 4))))
    os.environ.setdefault("NUMBA_NUM_THREADS", threads)
    from sklearn.decomposition import PCA
    X = PCA(n_components=min(50, len(s) - 1, E.shape[1]), random_state=0).fit_transform(_unit(E))
    t1 = time.time()
    UMAP = _umap_class()
    kw = dict(n_neighbors=int(mcfg["n_neighbors"]), min_dist=float(mcfg["min_dist"]), n_jobs=int(threads))
    if "compatibility_layout" in inspect.signature(UMAP.__init__).parameters:
        kw["compatibility_layout"] = True  # the classic layout, and no warning about it
    xy = UMAP(**kw).fit_transform(X).astype(np.float32)
    progress(f"[map] UMAP {time.time() - t1:.0f}s")
    cl = clusters(xy)
    meta = {"n_candidates": int(len(w)), "n_points": int(len(s)), "built": dt.datetime.now().isoformat(" ", "seconds"),
            "seconds": round(time.time() - t0, 1), "window": float(cfg["perch"]["window_seconds"])}
    p = map_path(cfg)
    from chirpwatcher import guard
    guard.refuse(p, cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez_compressed(tmp, path=s["path"].to_numpy(str), start=s["start"].to_numpy(np.float64),
                        x=xy[:, 0], y=xy[:, 1], cluster=cl, meta=json.dumps(meta))
    os.replace(tmp, p)
    progress(f"[map] {len(s):,} windows, {cl.max() + 1} clusters, in {meta['seconds']:.0f}s -> {p}")
    return meta


def _umap_class():
    """umap.UMAP without importing TensorFlow (umap's package import pulls it in for its
    parametric variant, which costs many seconds and is not used here)."""
    import sys
    block = "tensorflow" not in sys.modules
    if block:
        sys.modules["tensorflow"] = None  # makes `import tensorflow` fail fast inside umap
    try:
        import umap
    finally:
        if block and sys.modules.get("tensorflow", 0) is None:
            del sys.modules["tensorflow"]
    return umap.UMAP


def clusters(xy: np.ndarray) -> np.ndarray:
    """Islands of the map (HDBSCAN), numbered by size from 0; -1 = between islands."""
    from sklearn.cluster import HDBSCAN
    n = len(xy)
    kw = {"copy": True} if "copy" in inspect.signature(HDBSCAN.__init__).parameters else {}
    lab = HDBSCAN(min_cluster_size=max(15, n // 100), min_samples=10, **kw).fit(xy).labels_
    ids, cnt = np.unique(lab[lab >= 0], return_counts=True)
    remap = {int(c): k for k, c in enumerate(ids[np.argsort(-cnt, kind="stable")])}
    return np.array([remap.get(int(c), -1) for c in lab], np.int32)


def load(cfg, store) -> pd.DataFrame | None:
    """The cached map joined with the current scores (song, bird sound) and recording times."""
    p = map_path(cfg)
    if not p.exists():
        return None
    with np.load(p, allow_pickle=False) as z:
        m = pd.DataFrame({"path": z["path"].astype(str), "start": z["start"], "x": z["x"], "y": z["y"],
                          "cluster": z["cluster"]})
        meta = json.loads(str(z["meta"]))
    sc = pd.read_sql_query(
        "SELECT w.path, w.start, w.score, w.vocal, w.sound_sec, f.rec_time, f.source FROM windows w "
        "JOIN files f USING(path) WHERE w.sound_sec >= ?", store.con, params=(float(cfg["map"]["min_sound_sec"]),))
    m["k"] = m["start"].round(3)
    sc["k"] = sc["start"].round(3)
    m = m.merge(sc.drop(columns="start"), on=["path", "k"], how="inner").drop(columns="k")
    m["rec_time"] = pd.to_datetime(m["rec_time"], format="ISO8601", errors="coerce")
    m["time"] = m["rec_time"] + pd.to_timedelta(m["start"], unit="s")
    # Random drawing order (the same every time): in time order the latest windows would be
    # drawn on top and hide earlier ones, so colouring by day would suggest a drift that is
    # only overplotting.
    m = m.sample(frac=1.0, random_state=0).reset_index(drop=True)
    m.attrs["meta"] = meta
    return m
