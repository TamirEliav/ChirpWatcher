"""Syllable-level analysis (optional, part of song development; ``chirpwatcher development --syllables``).

A sample of song bouts (``development.syllables.bouts_per_day`` per day, spread over the day,
at most ``max_bouts`` in all) is cut into syllables: runs of band energy at least
``threshold_db`` above the bout's quietest 10 %, gaps shorter than ``min_gap_ms`` closed and
syllables shorter than ``min_syllable_ms`` dropped. Each syllable is described by its
spectrogram (stretched to a fixed size, so the shape counts and not the length) plus its
duration; these are reduced (PCA), placed in 2-D (UMAP) and grouped into syllable types
(HDBSCAN, the sound map's clustering). Types are lettered A, B, ... by size.

Saved to ``<output>/models/syllables.npz``; the report's Song development section plots it
(syllable map, share of each type per day, duration and pitch per type over days, and the
average spectrogram of each type). Rebuilt in full each time it is run.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import string
import time
from pathlib import Path

import numpy as np
import pandas as pd

NAME = "syllables.npz"
NF, NT = 40, 32          # spectrogram patch size (frequency bins x time bins)
NFFT, HOP = 512, 64      # finer time steps than tier 1: syllables are tens of ms long
PAD = 0.3                # s read around each bout, so its quiet floor is found
MIN_SYLLABLES = 50


def path(cfg) -> Path:
    return cfg.output_dir / "models" / NAME


def type_name(c: int) -> str:
    if c < 0:
        return "unsorted"
    letters = string.ascii_uppercase
    return letters[c] if c < 26 else letters[c // 26 - 1] + letters[c % 26]


def pick_bouts(cfg, store) -> pd.DataFrame:
    """Song bouts to cut: per day `bouts_per_day` spread over the day, fewer per day when
    there are more days than `max_bouts` allows."""
    from chirpwatcher.exports import pick_spread, prepared
    sc = cfg["development"]["syllables"]
    _, b = prepared(cfg, store)
    b = b[(b["offset"] - b["onset"]) >= 0.2]
    if b.empty:
        return b
    n_days = b["day"].nunique()
    per_day = max(1, min(int(sc["bouts_per_day"]), int(sc["max_bouts"]) // max(1, n_days)))
    picks = [g.iloc[pick_spread(g["time"], per_day)] for _, g in b.groupby("day")]
    return pd.concat(picks).reset_index(drop=True)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _resize(a: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Linear resampling of a 2-D array to rows x cols."""
    r0, c0 = a.shape
    ri = np.linspace(0, r0 - 1, rows)
    ci = np.linspace(0, c0 - 1, cols)
    tmp = np.array([np.interp(ci, np.arange(c0), row) for row in a]) if c0 > 1 else np.repeat(a, cols, axis=1)
    return np.array([np.interp(ri, np.arange(r0), col) for col in tmp.T]).T if r0 > 1 else np.repeat(tmp, rows, 0)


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


def build(cfg, store, progress=print) -> dict | None:
    """Cut the sampled bouts into syllables, place them in 2-D and find syllable types; saves NAME."""
    from chirpwatcher import audio
    sc = cfg["development"]["syllables"]
    band = cfg["tier1"]["band_hz"]
    t_start = time.time()
    b = pick_bouts(cfg, store)
    if b.empty:
        progress("[syllables] no song bouts yet")
        return None
    progress(f"[syllables] cutting {len(b)} bouts from {b['day'].nunique()} days into syllables")
    rows, patches = [], []
    done = 0
    for p, g in b.groupby("path", sort=False):
        try:
            x, sr = audio.load_mono(p, cfg["perch"].get("channel", "mean"))
        except Exception as err:
            progress(f"[syllables] skipped {p}: {type(err).__name__}: {err}")
            continue
        for k, r in enumerate(g.itertuples()):
            a = max(0.0, float(r.onset) - PAD)
            z = min(len(x) / sr, float(r.offset) + PAD)
            for s in segment(x[int(a * sr):int(z * sr)], sr, band, sc, float(r.onset), float(r.offset), a):
                patches.append(s.pop("patch"))
                s.update(path=str(p), day=str(r.day), bout=int(r.Index),
                         time=(r.time + pd.Timedelta(seconds=s["onset"] - float(r.onset))).isoformat())
                rows.append(s)
        done += len(g)
        if done % 50 < len(g):
            progress(f"[syllables] {done}/{len(b)} bouts, {len(rows):,} syllables")
    if len(rows) < MIN_SYLLABLES:
        progress(f"[syllables] only {len(rows)} syllables found; need at least {MIN_SYLLABLES}")
        return None
    t = pd.DataFrame(rows)
    X = np.stack(patches)
    xy, cl = _types(X, t["dur"].to_numpy())
    mean = np.stack([X[cl == c].mean(axis=0) for c in range(int(cl.max()) + 1)]) if cl.max() >= 0 \
        else np.zeros((0, NF, NT), np.float32)
    meta = {"built": dt.datetime.now().isoformat(timespec="seconds"), "bouts": int(len(b)),
            "days": int(b["day"].nunique()), "syllables": int(len(t)), "types": int(cl.max() + 1),
            "band_hz": list(band), "params": {k: sc[k] for k in ("bouts_per_day", "max_bouts", "min_syllable_ms",
                                                                  "min_gap_ms", "threshold_db")},
            "seconds": round(time.time() - t_start, 1)}
    p = path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, path=t["path"].to_numpy(str), day=t["day"].to_numpy(str),
                        time=t["time"].to_numpy(str), bout=t["bout"].to_numpy(np.int32),
                        onset=t["onset"].to_numpy(np.float64), offset=t["offset"].to_numpy(np.float64),
                        dur=t["dur"].to_numpy(np.float32), freq=t["freq"].to_numpy(np.float32),
                        peak=t["peak"].to_numpy(np.float32), entropy=t["entropy"].to_numpy(np.float32),
                        x=xy[:, 0].astype(np.float32), y=xy[:, 1].astype(np.float32), type=cl.astype(np.int32),
                        mean_patch=mean.astype(np.float32), meta=json.dumps(meta))
    os.replace(tmp, p)
    progress(f"[syllables] {len(t):,} syllables from {len(b)} bouts, {meta['types']} types, "
             f"in {meta['seconds']:.0f}s -> {p}")
    return meta


def _types(X: np.ndarray, dur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2-D placement (UMAP) and types (HDBSCAN) from the patches and log duration."""
    from sklearn.decomposition import PCA

    from chirpwatcher.embedmap import _umap_class, clusters
    flat = X.reshape(len(X), -1)
    k = int(min(20, len(X) - 1, flat.shape[1]))
    pcs = PCA(n_components=k, random_state=0).fit_transform(flat - flat.mean(axis=0))
    ld = np.log(np.maximum(dur, 1e-3))
    ld = (ld - ld.mean()) / (ld.std() or 1.0) * pcs[:, 0].std() * 1.5  # duration weighs like a strong component
    F = np.column_stack([pcs, ld])
    import warnings
    with warnings.catch_warnings():  # umap's notes on its future defaults and on random_state
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", UserWarning)
        xy = _umap_class()(n_neighbors=15, min_dist=0.05, random_state=0).fit_transform(F)
    return xy, clusters(xy)


def load(cfg) -> tuple[pd.DataFrame, np.ndarray, dict] | None:
    """(syllables table, mean patch per type, meta), or None when not built."""
    p = path(cfg)
    if not p.exists():
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            cols = ("path", "day", "time", "bout", "onset", "offset", "dur", "freq", "peak", "entropy", "x", "y", "type")
            t = pd.DataFrame({c: z[c] for c in cols})
            mean = z["mean_patch"]
            meta = json.loads(str(z["meta"]))
    except Exception:
        return None
    t["path"] = t["path"].astype(str)
    t["time"] = pd.to_datetime(t["time"].astype(str), format="ISO8601", errors="coerce")
    t["day"] = pd.to_datetime(t["day"].astype(str)).dt.date
    return t, mean, meta


def patch_png(patch: np.ndarray, width: int, height: int = 64) -> str:
    """The average spectrogram of a type as a data: URI (greyscale, low frequencies at the bottom)."""
    import base64
    import io

    from PIL import Image
    img = (255 * (1 - np.clip(patch, 0, 1) ** 0.8)[::-1]).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img, "L").resize((max(8, width), height), Image.BILINEAR).save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
