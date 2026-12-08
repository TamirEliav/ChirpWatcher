"""Syllable-level analysis (part of song development, on by default).

A sample of song bouts (``development.syllables.bouts_per_day`` per day, spread over the day,
at most ``max_bouts`` in all) is cut into syllables: runs of band energy at least
``threshold_db`` above the bout's quietest 10 %, gaps shorter than ``min_gap_ms`` closed and
syllables shorter than ``min_syllable_ms`` dropped. Each syllable is described by its
spectrogram (stretched to a fixed size, so the shape counts and not the length) plus its
duration; these are reduced (PCA), placed in 2-D (UMAP) and grouped into syllable types
(HDBSCAN, the sound map's clustering). Types are lettered A, B, ... in song order (see
`position_order`), assigned when loaded, so A is the type that usually comes first in a bout.

Syntax: the order of the types within each bout gives transition probabilities (what follows
what), their entropy and consistency per day, how much they change from day to day, and the
most common sequences.

Saved to ``<output>/models/syllables.npz`` and rebuilt with the overview report when a new day
of song has come in or the bouts grew by a quarter (``needs_build``), or on
``chirpwatcher development --syllables``. Bouts already cut are kept in
``syllable_cache.npz``, so a rebuild reads only the new bouts' audio.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import string
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

NAME = "syllables.npz"
CACHE = "syllable_cache.npz"
NF, NT = 40, 32          # spectrogram patch size (frequency bins x time bins)
NFFT, HOP = 512, 64      # finer time steps than tier 1: syllables are tens of ms long
PAD = 0.3                # s read around each bout, so its quiet floor is found
MIN_SYLLABLES = 50
MIN_BOUTS = 5
REBUILD_GROWTH = 0.25
PARAMS = ("bouts_per_day", "max_bouts", "min_syllable_ms", "min_gap_ms", "threshold_db")


def path(cfg) -> Path:
    return cfg.output_dir / "models" / NAME


def type_name(c: int) -> str:
    if c < 0:
        return "unsorted"
    letters = string.ascii_uppercase
    return letters[c] if c < 26 else letters[c // 26 - 1] + letters[c % 26]


def _signature(cfg) -> str:
    sc = cfg["development"]["syllables"]
    return json.dumps({"p": {k: sc[k] for k in PARAMS}, "band": list(cfg["tier1"]["band_hz"]),
                       "shift": int(cfg["report"]["day_start_hour"]), "v": 1}, sort_keys=True)


def _song_bouts(cfg, store, bouts: pd.DataFrame | None = None) -> pd.DataFrame:
    if bouts is None:
        from chirpwatcher.exports import prepared
        _, bouts = prepared(cfg, store)
    return bouts[(bouts["offset"] - bouts["onset"]) >= 0.2]


def pick_bouts(cfg, store, bouts: pd.DataFrame | None = None) -> pd.DataFrame:
    """Song bouts to cut: per day `bouts_per_day` spread over the day, fewer per day when
    there are more days than `max_bouts` allows."""
    from chirpwatcher.exports import pick_spread
    sc = cfg["development"]["syllables"]
    b = _song_bouts(cfg, store, bouts)
    if b.empty:
        return b
    n_days = b["day"].nunique()
    per_day = max(1, min(int(sc["bouts_per_day"]), int(sc["max_bouts"]) // max(1, n_days)))
    picks = [g.iloc[pick_spread(g["time"], per_day)] for _, g in b.groupby("day")]
    return pd.concat(picks).reset_index(drop=True)


def meta(cfg) -> dict | None:
    p = path(cfg)
    if not p.exists():
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            return json.loads(str(z["meta"]))
    except Exception:
        return None


def needs_build(cfg, store, bouts: pd.DataFrame | None = None) -> bool:
    """True when there is no analysis yet, its settings changed, a new day of song came in, or
    the song bouts grew by REBUILD_GROWTH since it was built."""
    b = _song_bouts(cfg, store, bouts)
    if len(b) < MIN_BOUTS:
        return False
    m = meta(cfg)
    if not m or m.get("sig") != _signature(cfg):
        return True
    last = str(max(b["day"]))
    return last > str(m.get("last_day", "")) or len(b) >= (1 + REBUILD_GROWTH) * float(m.get("all_bouts") or 0)


# ------------------------------------------------------------------ cutting --
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _interp_matrix(n_in: int, n_out: int) -> np.ndarray:
    """(n_out x n_in) linear interpolation weights."""
    pos = np.linspace(0, n_in - 1, n_out)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n_in - 1)
    w = pos - lo
    m = np.zeros((n_out, n_in))
    m[np.arange(n_out), lo] += 1 - w
    m[np.arange(n_out), hi] += w
    return m


def _resize(a: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Linear resampling of a 2-D array to rows x cols."""
    return _interp_matrix(a.shape[0], rows) @ a @ _interp_matrix(a.shape[1], cols).T


def segment(x: np.ndarray, sr: int, band, sc: dict, onset: float, offset: float, t0: float) -> list[dict]:
    """Syllables of one bout. `x` holds the bout plus padding and starts at file time `t0`;
    syllables are kept when they overlap [onset, offset]. Returns dicts with times in the file,
    the normalised spectrogram patch and acoustic measures."""
    from scipy.signal import stft
    if len(x) < NFFT * 2:
        return []
    f, t, Z = stft(x, fs=sr, nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=False)
    lo, hi = band
    keep = (f >= lo) & (f <= min(hi, sr / 2))
    P = (np.abs(Z[keep]) ** 2).astype(np.float64) + 1e-20
    fb = f[keep]
    e_db = 10 * np.log10(P.sum(axis=0))
    floor = np.percentile(e_db, 10)
    mask = e_db > floor + float(sc["threshold_db"])
    dt_frame = HOP / sr
    min_gap = max(1, int(round(float(sc["min_gap_ms"]) / 1000 / dt_frame)))
    min_len = max(2, int(round(float(sc["min_syllable_ms"]) / 1000 / dt_frame)))
    for a, b in _runs(~mask):
        if 0 < a and b < mask.size and (b - a) < min_gap:
            mask[a:b] = True
    S_db = 10 * np.log10(P)
    noise = np.percentile(S_db, 20, axis=1, keepdims=True)  # per frequency: removes steady hum
    out = []
    for a, b in _runs(mask):
        if b - a < min_len or a == 0 or b == mask.size:  # cut off by the padding's edges: skip
            continue
        on, off = t0 + t[a] - HOP / sr / 2, t0 + t[b - 1] + HOP / sr / 2
        if off < onset or on > offset:
            continue
        seg = P[:, a:b]
        patch = np.clip((S_db[:, a:b] - noise) / 40.0, 0, 1)
        spec = seg.sum(axis=1)
        w = spec / spec.sum()
        wiener = np.mean(np.log(seg), axis=0) - np.log(np.mean(seg, axis=0))
        out.append({"onset": float(on), "offset": float(off), "dur": float(off - on),
                    "freq": float((w * fb).sum()), "peak": float(fb[int(np.argmax(spec))]),
                    "entropy": float(np.mean(wiener)), "patch": _resize(patch, NF, NT).astype(np.float32)})
    return out


def _bout_key(p: str, onset: float) -> str:
    return f"{p}|{float(onset):.3f}"


SYL_COLS = ("onset", "offset", "dur", "freq", "peak", "entropy")


def _load_cache(cfg) -> tuple[pd.DataFrame, np.ndarray, set]:
    """Bouts cut before (same settings): (syllables with their bout 'key', uint8 patches, keys of
    every bout cut, with or without syllables)."""
    p = cfg.output_dir / "models" / CACHE
    empty = pd.DataFrame(columns=["key", *SYL_COLS]), np.zeros((0, NF, NT), np.uint8), set()
    if not p.exists():
        return empty
    try:
        with np.load(p, allow_pickle=False) as z:
            if str(z["sig"]) != _signature(cfg):
                return empty
            t = pd.DataFrame({"key": z["key"].astype(str), **{c: z[c] for c in SYL_COLS}})
            return t, z["patch"], set(z["done"].astype(str))
    except Exception:
        return empty


def _save_cache(cfg, t: pd.DataFrame, patches: np.ndarray, done_keys: list[str]):
    """Keeps the bouts of this build; `done_keys` includes bouts without syllables (so they are
    not read again)."""
    p = cfg.output_dir / "models" / CACHE
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, sig=_signature(cfg), key=t["key"].to_numpy(str), patch=patches,
                        done=np.array(done_keys, str), **{c: t[c].to_numpy(np.float64) for c in SYL_COLS})
    os.replace(tmp, p)


def build(cfg, store, progress=print, bouts: pd.DataFrame | None = None) -> dict | None:
    """Cut the sampled bouts into syllables (reusing bouts cut before), place them in 2-D and
    find syllable types; saves NAME."""
    from chirpwatcher import audio
    sc = cfg["development"]["syllables"]
    band = cfg["tier1"]["band_hz"]
    t_start = time.time()
    allb = _song_bouts(cfg, store, bouts)
    b = pick_bouts(cfg, store, bouts)
    if b.empty:
        progress("[syllables] no song bouts yet")
        return None
    b = b.assign(key=[_bout_key(p, o) for p, o in zip(b["path"], b["onset"])])
    ct, cpatch, done_before = _load_cache(cfg)
    todo = b[~b["key"].isin(done_before)]
    progress(f"[syllables] {len(b)} bouts from {b['day'].nunique()} days; cutting {len(todo)} new ones")
    rows, patches, n = [], [], 0
    for p, g in todo.groupby("path", sort=False):
        try:
            x, sr = audio.load_mono(p, cfg["perch"].get("channel", "mean"))
        except Exception as err:
            progress(f"[syllables] skipped {p}: {type(err).__name__}: {err}")
            continue
        for r in g.itertuples():
            a = max(0.0, float(r.onset) - PAD)
            z = min(len(x) / sr, float(r.offset) + PAD)
            for s in segment(x[int(a * sr):int(z * sr)], sr, band, sc, float(r.onset), float(r.offset), a):
                patches.append(np.round(255 * s.pop("patch")).astype(np.uint8))
                s["key"] = r.key
                rows.append(s)
            done_before.add(r.key)
        n += len(g)
        if n % 100 < len(g):
            progress(f"[syllables] {n}/{len(todo)} bouts cut, {len(rows):,} syllables")
    new = pd.DataFrame(rows, columns=["key", *SYL_COLS])
    keep = set(b["key"])
    old_rows = ct["key"].isin(keep).to_numpy()
    t = pd.concat([ct[old_rows], new], ignore_index=True).astype({c: np.float64 for c in SYL_COLS})
    P8 = np.concatenate([cpatch[old_rows], np.stack(patches) if patches else np.zeros((0, NF, NT), np.uint8)])
    cfg.output_dir.joinpath("models").mkdir(parents=True, exist_ok=True)
    _save_cache(cfg, t, P8, sorted(done_before & keep))

    info = {"built": dt.datetime.now().isoformat(timespec="seconds"), "sig": _signature(cfg),
            "all_bouts": int(len(allb)), "last_day": str(max(allb["day"])), "bouts": int(len(b)),
            "days": int(b["day"].nunique()), "syllables": int(len(t)), "band_hz": list(band),
            "params": {k: sc[k] for k in PARAMS}}
    p = path(cfg)
    tmp = p.with_suffix(".tmp.npz")
    if len(t) < MIN_SYLLABLES:
        progress(f"[syllables] only {len(t)} syllables found; need at least {MIN_SYLLABLES}")
        info.update(types=0, seconds=round(time.time() - t_start, 1))
        np.savez_compressed(tmp, meta=json.dumps(info))  # remembered, so it is not retried until the data grows
        os.replace(tmp, p)
        return None
    bk = b.set_index("key")
    t = t.join(bk[["path", "day", "time", "onset", "offset"]].rename(
        columns={"onset": "bout_on", "offset": "bout_off", "time": "bout_time"}), on="key")
    t["bout"] = t["key"].map({k: i for i, k in enumerate(b["key"])}).astype(np.int32)
    X = P8.astype(np.float32) / 255
    xy, cl = _types(X, t["dur"].to_numpy())
    order = np.lexsort((t["onset"].to_numpy(), t["bout"].to_numpy()))  # bouts in time, syllables in order
    t, X, xy, cl = t.iloc[order].reset_index(drop=True), X[order], xy[order], cl[order]
    mean = np.stack([X[cl == c].mean(axis=0) for c in range(int(cl.max()) + 1)]) if cl.max() >= 0 \
        else np.zeros((0, NF, NT), np.float32)
    times = [(bt + pd.Timedelta(seconds=float(o) - float(bo))).isoformat()
             for bt, o, bo in zip(t["bout_time"], t["onset"], t["bout_on"])]
    info.update(types=int(cl.max() + 1), seconds=round(time.time() - t_start, 1))
    np.savez_compressed(tmp, path=t["path"].to_numpy(str), day=t["day"].astype(str).to_numpy(str),
                        time=np.array(times, str), bout=t["bout"].to_numpy(np.int32),
                        onset=t["onset"].to_numpy(np.float64), offset=t["offset"].to_numpy(np.float64),
                        bout_on=t["bout_on"].to_numpy(np.float64), bout_off=t["bout_off"].to_numpy(np.float64),
                        dur=t["dur"].to_numpy(np.float32), freq=t["freq"].to_numpy(np.float32),
                        peak=t["peak"].to_numpy(np.float32), entropy=t["entropy"].to_numpy(np.float32),
                        x=xy[:, 0].astype(np.float32), y=xy[:, 1].astype(np.float32), type=cl.astype(np.int32),
                        mean_patch=mean.astype(np.float32), meta=json.dumps(info))
    os.replace(tmp, p)
    progress(f"[syllables] {len(t):,} syllables from {len(b)} bouts, {info['types']} types, "
             f"in {info['seconds']:.0f}s -> {p}")
    return info


def _types(X: np.ndarray, dur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2-D placement (UMAP) and types (HDBSCAN) from the patches and log duration."""
    import warnings

    from sklearn.decomposition import PCA

    from chirpwatcher.embedmap import _umap_class, clusters
    flat = X.reshape(len(X), -1)
    k = int(min(20, len(X) - 1, flat.shape[1]))
    pcs = PCA(n_components=k, random_state=0).fit_transform(flat - flat.mean(axis=0))
    ld = np.log(np.maximum(dur, 1e-3))
    ld = (ld - ld.mean()) / (ld.std() or 1.0) * pcs[:, 0].std() * 1.5  # duration weighs like a strong component
    F = np.column_stack([pcs, ld])
    with warnings.catch_warnings():  # umap's notes on its future defaults and on random_state
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", UserWarning)
        xy = _umap_class()(n_neighbors=15, min_dist=0.05, random_state=0).fit_transform(F)
    return xy, clusters(xy)


def load(cfg) -> tuple[pd.DataFrame, np.ndarray, dict] | None:
    """(syllables table in bout and time order, mean patch per type, meta), or None when not built."""
    p = path(cfg)
    if not p.exists():
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            if "type" not in z:
                return None
            cols = ("path", "day", "time", "bout", "onset", "offset", "bout_on", "bout_off", "dur", "freq", "peak",
                    "entropy", "x", "y", "type")
            t = pd.DataFrame({c: z[c] for c in cols if c in z})
            mean = z["mean_patch"]
            info = json.loads(str(z["meta"]))
    except Exception:
        return None
    if "bout_on" not in t:  # built by 0.5.0
        t["bout_on"], t["bout_off"] = t["onset"], t["offset"]
    t["path"] = t["path"].astype(str)
    t["time"] = pd.to_datetime(t["time"].astype(str), format="ISO8601", errors="coerce")
    t["day"] = pd.to_datetime(t["day"].astype(str)).dt.date
    t, mean = song_letters(t, mean)
    return t, mean, info


def patch_png(patch: np.ndarray, width: int, height: int = 64) -> str:
    """The average spectrogram of a type as a data: URI (greyscale, low frequencies at the bottom)."""
    import base64
    import io

    from PIL import Image
    img = (255 * (1 - np.clip(patch, 0, 1) ** 0.8)[::-1]).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img, "L").resize((max(8, width), height), Image.BILINEAR).save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ------------------------------------------------------------------- syntax --
def sequences(t: pd.DataFrame) -> pd.DataFrame:
    """One row per bout: its day and its syllable types in order (-1 = unsorted)."""
    g = t.sort_values(["bout", "onset"]).groupby("bout", sort=True)
    return pd.DataFrame({"day": g["day"].first(), "seq": g["type"].agg(list)}).reset_index()


def transition_counts(seqs, k: int) -> np.ndarray:
    """(k+1) x (k+1) counts: row i = from type i, row k = bout start; column j = to type j,
    column k = bout end. Transitions to or from an unsorted syllable are left out."""
    c = np.zeros((k + 1, k + 1))
    for s in seqs:
        s = [int(v) for v in s]
        if not s:
            continue
        if s[0] >= 0:
            c[k, s[0]] += 1
        if s[-1] >= 0:
            c[s[-1], k] += 1
        for a, b in zip(s[:-1], s[1:]):
            if a >= 0 and b >= 0:
                c[a, b] += 1
    return c


def syntax_stats(c: np.ndarray) -> dict:
    """Of a transition-count matrix (start row and end column included): `entropy`, the bits of
    uncertainty about the next syllable (0 = always the same order); `consistency`, the share of
    transitions that are each syllable's most common one; `linearity`, syllable types per
    transition type (1 = a fixed sequence)."""
    rows = c[:-1]  # from syllables (not from the start)
    n = rows.sum(axis=1)
    used = n > 0
    if not used.any():
        return {"entropy": np.nan, "consistency": np.nan, "linearity": np.nan, "transitions": 0}
    P = rows[used] / n[used, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(P > 0, P * np.log2(P), 0), axis=1)
    w = n[used] / n[used].sum()
    return {"entropy": float((w * h).sum()), "consistency": float(rows[used].max(axis=1).sum() / n[used].sum()),
            "linearity": float(used.sum() / max(1, int((rows[used] > 0).sum()))), "transitions": int(n.sum())}


def type_syntax(c: np.ndarray) -> pd.DataFrame:
    """Per syllable type, from a transition-count matrix: how many times it occurs, its usual next
    and previous syllable (type, k = end / start) with their shares, and the entropy (bits) of the
    next and of the previous syllable. High next entropy = a branch point (the song goes on in
    several ways); high previous entropy = a meeting point (reached from several syllables)."""
    k = c.shape[0] - 1

    def ent(v, n):
        if n <= 0:
            return np.nan
        p = v[v > 0] / n
        return float(-(p * np.log2(p)).sum())
    rows = []
    for j in range(k):
        nx, pv = c[j], c[:, j]
        n_n, n_p = nx.sum(), pv.sum()
        if n_n + n_p == 0:
            continue
        rows.append({"type": j, "n": int(max(n_n, n_p)),
                     "next": int(nx.argmax()) if n_n else -1, "next_share": float(nx.max() / n_n) if n_n else np.nan,
                     "prev": int(pv.argmax()) if n_p else -1, "prev_share": float(pv.max() / n_p) if n_p else np.nan,
                     "entropy_next": ent(nx, n_n), "entropy_prev": ent(pv, n_p)})
    return pd.DataFrame(rows)


def graph_layout(c: np.ndarray, order: list[int], iters: int = 400) -> np.ndarray:
    """Positions (k + 2) x 2 in [0, 1] for a transition graph: the k types, then start (k) and end
    (k + 1). Left to right in song `order` (start at 0, end at 1, the types evenly between), so
    the song reads left to right; up and down by a force layout (strongly linked syllables close,
    all others pushed apart), with start and end level with what they link to. Deterministic."""
    k = c.shape[0] - 1
    n = k + 2
    W = np.zeros((n, n))
    rs, cs = c.sum(axis=1, keepdims=True), c.sum(axis=0, keepdims=True)
    P = c / np.maximum(rs, 1) + c / np.maximum(cs, 1)  # P(next) + P(previous)
    idx = list(range(k)) + [k]                         # rows: types, start
    for a, i in enumerate(idx):
        for j in range(k + 1):
            u, v = i, (j if j < k else k + 1)          # column k = end node
            if u != v:
                W[u, v] += P[a if i < k else k, j]
    W = W + W.T
    seq = [t for t in order if t < k] + [t for t in range(k) if t not in order]
    x = np.zeros(n)
    x[seq] = (np.arange(len(seq)) + 1) / (len(seq) + 1)
    x[k], x[k + 1] = 0.0, 1.0
    X = x * 1.85                                       # the drawing is about 1.85 times wider than high
    y = np.zeros(n)
    y[seq] = 0.3 * np.sin(np.arange(len(seq)) * 2.4)   # a deterministic spread to start from
    kk = 1.0 / np.sqrt(n)
    step = 0.1
    for _ in range(iters):
        dx, dy = X[:, None] - X[None, :], y[:, None] - y[None, :]
        dist = np.maximum(np.hypot(dx, dy), 1e-3)
        f = kk * kk / dist ** 2 * dy - W * dist / kk * dy * 0.5
        f[np.arange(n), np.arange(n)] = 0
        disp = f.sum(axis=1)
        y[:k] += np.clip(disp[:k], -step, step)
        y -= y[:k].mean()
        for e in (k, k + 1):                           # start and end: level with what they link to
            w = W[e, :k]
            y[e] = float((w * y[:k]).sum() / w.sum()) if w.sum() > 0 else 0.0
        step = max(0.001, step * 0.985)
    lo, hi = y.min(), y.max()
    y = (y - lo) / (hi - lo) if hi - lo > 1e-9 else np.full(n, 0.5)
    return np.column_stack([x, y])


def representatives(t: pd.DataFrame, n: int = 8) -> dict[int, list[int]]:
    """For each type, up to `n` of its syllables (row positions in `t`), the most typical first:
    those nearest the middle of the type's island on the map, among the ones whose length is
    near the type's usual length (within a quarter)."""
    out = {}
    for c, g in t[t["type"] >= 0].groupby("type"):
        mx, my, md = g["x"].median(), g["y"].median(), g["dur"].median()
        near = g[(g["dur"] - md).abs() <= 0.25 * md]
        g = near if len(near) >= min(n, len(g)) else g
        d = pd.Series(np.hypot(g["x"] - mx, g["y"] - my), index=g.index)
        out[int(c)] = [int(t.index.get_loc(i)) for i in d.sort_values(kind="stable").index[:n]]
    return out


def transition_gaps(t: pd.DataFrame, k: int, min_n: int = 3) -> tuple[np.ndarray, float]:
    """The usual silence (median, seconds) between a syllable of type a and the next one of type b
    in the same bout: a k x k matrix (NaN where seen fewer than `min_n` times), and the median of all."""
    u = t.sort_values(["bout", "onset"])
    same = u["bout"].to_numpy()[1:] == u["bout"].to_numpy()[:-1]
    a, b = u["type"].to_numpy()[:-1][same], u["type"].to_numpy()[1:][same]
    gap = (u["onset"].to_numpy()[1:] - u["offset"].to_numpy()[:-1])[same]
    ok = (a >= 0) & (b >= 0) & (gap >= 0)
    G = np.full((k, k), np.nan)
    if not ok.any():
        return G, 0.03
    df = pd.DataFrame({"a": a[ok], "b": b[ok], "g": gap[ok]})
    for (i, j), g in df.groupby(["a", "b"])["g"]:
        if len(g) >= min_n and i < k and j < k:
            G[int(i), int(j)] = float(g.median())
    return G, float(df["g"].median())


def syntax_distance(c1: np.ndarray, c2: np.ndarray, min_n: int = 5) -> float:
    """How differently two transition matrices continue each syllable: the Jensen-Shannon
    divergence (bits, 0 = same, 1 = nothing in common) of each row, weighted by how often the
    row's syllable occurs; rows with fewer than `min_n` transitions in either are left out."""
    n1, n2 = c1.sum(axis=1), c2.sum(axis=1)
    ok = (n1 >= min_n) & (n2 >= min_n)
    if not ok.any():
        return float("nan")
    p, q = c1[ok] / n1[ok, None], c2[ok] / n2[ok, None]
    m = (p + q) / 2

    def kl(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.nansum(np.where(a > 0, a * np.log2(a / b), 0), axis=1)
    js = (kl(p, m) + kl(q, m)) / 2
    w = n1[ok] + n2[ok]
    return float((w * js).sum() / w.sum())


def position_order(t: pd.DataFrame, window: int = 4) -> list[int]:
    """Syllable types in song order, so a fixed song reads left to right (a diagonal in the
    transition matrix): first by where each type usually first appears in a bout (median syllable
    number, over the bouts that have it), then tidied by moving single types up to `window` places
    to wherever fewer transitions go backwards. A repeated motif thus starts where the bird starts
    it, not at its weakest link."""
    u = t[t["type"] >= 0]
    if u.empty:
        return []
    a = t.sort_values(["bout", "onset"])
    i = a.groupby("bout").cumcount().rename("i")
    first = a.assign(i=i)[a["type"] >= 0].groupby(["bout", "type"])["i"].min().groupby("type").median()
    order = [int(x) for x in first.sort_values(kind="stable").index]
    kk = int(t["type"].max()) + 1
    c = transition_counts(sequences(t)["seq"], kk)
    return _fewer_backward(order, c[:kk, :kk], window)


def _fewer_backward(order: list[int], c: np.ndarray, window: int, passes: int = 50) -> list[int]:
    """`order` improved by moving one type at a time (to at most `window` places from where it
    started) to wherever the fewest transitions (counted) go backwards, until no move helps.
    Repeats do not count. Deterministic."""
    T = c.astype(float).copy()
    np.fill_diagonal(T, 0)
    cost = lambda o: float(np.tril(T[np.ix_(o, o)], -1).sum())  # row later than column = backwards
    home = {x: i for i, x in enumerate(order)}
    o, best = list(order), cost(order)
    for _ in range(passes):
        better = False
        for x in list(o):
            rest = [y for y in o if y != x]
            for i in range(max(0, home[x] - window), min(len(o), home[x] + window + 1)):
                cand = rest[:i] + [x] + rest[i:]
                v = cost(cand)
                if v < best - 1e-9:
                    o, best, better = cand, v, True
                    break
        if not better:
            break
    return o


def song_letters(t: pd.DataFrame, mean: np.ndarray | None = None):
    """Types renumbered in song order (0 = A = usually first; -1 stays unsorted), and the mean
    patches to match. Renumbering an already ordered table changes nothing."""
    if not (t["type"] >= 0).any():
        return t, mean
    k = int(t["type"].max()) + 1
    order = position_order(t)
    old = order + [c for c in range(k) if c not in order]
    lut = np.full(k + 1, -1, np.int32)          # the last entry: -1 (unsorted) stays -1
    lut[old] = np.arange(k)
    t = t.assign(type=lut[t["type"].to_numpy()])
    if mean is not None and len(mean) == k:
        mean = mean[old]
    return t, mean


def day_syntax(t: pd.DataFrame, target_days: int = 3) -> tuple[pd.DataFrame, dict]:
    """Per day: entropy, consistency, linearity, change from the day before and difference from
    the last `target_days` days, of the next syllable and (the `_prev` columns) of the previous one.
    Also returns the per-day transition counts {day: matrix}."""
    k = int(t["type"].max()) + 1 if (t["type"] >= 0).any() else 0
    sq = sequences(t)
    per = {d: transition_counts(g["seq"], k) for d, g in sq.groupby("day")}
    days = sorted(per)
    last = sum((per[d] for d in days[-target_days:]), np.zeros((k + 1, k + 1)))
    rows, prev = [], None
    for d in days:
        st = syntax_stats(per[d])
        g = sq[sq["day"] == d]
        sp = syntax_stats(per[d].T)
        rows.append({"day": d, "bouts": len(g), "syllables_per_bout": float(g["seq"].map(len).mean()), **st,
                     "change": syntax_distance(per[d], prev) if prev is not None else np.nan,
                     "from_last": syntax_distance(per[d], last),
                     "entropy_prev": sp["entropy"], "consistency_prev": sp["consistency"],
                     "change_prev": syntax_distance(per[d].T, prev.T) if prev is not None else np.nan,
                     "from_last_prev": syntax_distance(per[d].T, last.T)})
        prev = per[d]
    return pd.DataFrame(rows), per


def ngrams(seqs, n: int) -> Counter:
    """Counts of runs of n sorted syllables (runs across an unsorted one are left out)."""
    out = Counter()
    for s in seqs:
        for i in range(len(s) - n + 1):
            w = tuple(int(v) for v in s[i:i + n])
            if min(w) >= 0:
                out[w] += 1
    return out
