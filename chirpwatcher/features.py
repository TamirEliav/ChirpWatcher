"""Tier 1: cheap signal features (no neural network).

Computes a band-limited energy envelope, finds "sound" frames well above the
file's own noise floor, segments them into syllable-like events, and reports
summary numbers. The per-frame sound mask is kept so later stages can measure
how much sound falls inside song windows.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import stft


@dataclass
class Tier1Result:
    peak_dbfs: float
    rms_dbfs: float
    floor_db: float
    band_snr_db: float          # 95th-percentile band level minus noise floor
    sound_sec: float
    sound_frac: float
    n_syllables: int
    entropy: float              # mean Wiener entropy (log spectral flatness) of sound frames; more negative = more tonal
    clipped: bool
    frame_times: np.ndarray = field(repr=False)  # seconds, frame centres
    sound_mask: np.ndarray = field(repr=False)   # bool per frame

    def as_row(self) -> dict:
        return {
            "peak_dbfs": self.peak_dbfs, "rms_dbfs": self.rms_dbfs, "floor_db": self.floor_db,
            "band_snr_db": self.band_snr_db, "sound_sec": self.sound_sec, "sound_frac": self.sound_frac,
            "n_syllables": self.n_syllables, "entropy": self.entropy, "clipped": int(self.clipped),
        }


def _db(x):
    return 10.0 * np.log10(np.maximum(x, 1e-20))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) index pairs of True runs."""
    if mask.size == 0:
        return []
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def compute(x: np.ndarray, sr: int, cfg: dict) -> Tier1Result:
    nfft, hop = int(cfg["nfft"]), int(cfg["hop"])
    lo, hi = cfg["band_hz"]
    hi = min(hi, sr / 2)
    dt_frame = hop / sr

    peak = float(np.max(np.abs(x))) if x.size else 0.0
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if x.size else 0.0

    if x.size < nfft:
        empty = np.zeros(0)
        return Tier1Result(float(_db(peak**2)), float(_db(rms**2)),np.nan, 0.0, 0.0, 0.0, 0, np.nan,
                           peak >= 0.99, empty, empty.astype(bool))

    f, t, Z = stft(x, fs=sr, nperseg=nfft, noverlap=nfft - hop, boundary=None, padded=False)
    P = (np.abs(Z) ** 2).astype(np.float32)
    band = (f >= lo) & (f <= hi)
    Pb = P[band]
    band_db = _db(Pb.sum(axis=0))

    floor = float(np.percentile(band_db, 10))
    mask = band_db > floor + float(cfg["threshold_db_above_floor"])

    # Close short gaps, then drop events shorter than a syllable.
    min_gap = max(1, int(round(cfg["min_gap_ms"] / 1000 / dt_frame)))
    min_len = max(1, int(round(cfg["min_syllable_ms"] / 1000 / dt_frame)))
    for a, b in _runs(~mask):
        if 0 < a and b < mask.size and (b - a) < min_gap:
            mask[a:b] = True
    syllables = [(a, b) for a, b in _runs(mask) if (b - a) >= min_len]
    clean = np.zeros_like(mask)
    for a, b in syllables:
        clean[a:b] = True

    if clean.any():
        S = Pb[:, clean] + 1e-20
        wiener = np.mean(np.log(S), axis=0) - np.log(np.mean(S, axis=0))
        entropy = float(np.mean(wiener))
    else:
        entropy = float("nan")

    sound_sec = float(clean.sum() * dt_frame)
    duration = x.size / sr
    return Tier1Result(
        peak_dbfs=float(_db(peak**2)),
        rms_dbfs=float(_db(rms**2)),
        floor_db=floor,
        band_snr_db=float(np.percentile(band_db, 95) - floor),
        sound_sec=sound_sec,
        sound_frac=sound_sec / duration if duration > 0 else 0.0,
        n_syllables=len(syllables),
        entropy=entropy,
        clipped=peak >= 0.99,
        frame_times=t.astype(np.float32),
        sound_mask=clean,
    )


def sound_seconds_in(result: Tier1Result, start: float, stop: float) -> float:
    if result.frame_times.size == 0:
        return 0.0
    sel = (result.frame_times >= start) & (result.frame_times < stop)
    dt_frame = float(np.median(np.diff(result.frame_times))) if result.frame_times.size > 1 else 0.0
    return float(result.sound_mask[sel].sum() * dt_frame)


def song_bouts(result: Tier1Result, starts, scores, threshold: float, win_s: float,
               gap_s: float = 0.5, min_s: float = 0.3) -> tuple[float, list[tuple[float, float, float]]]:
    """Song inside a file, at frame resolution.

    Song sound = tier-1 sound frames inside windows scored >= threshold. Runs of song
    sound closer than ``gap_s`` are one bout (a rendition: motifs with their short
    gaps); bouts shorter than ``min_s`` are dropped. Returns (vocal seconds of song,
    [(onset, offset, max window score), ...]) with times in seconds from file start.
    """
    ft = result.frame_times
    if ft.size < 2:
        return 0.0, []
    dtf = float(np.median(np.diff(ft)))
    in_song = np.zeros(ft.size, bool)
    best = np.full(ft.size, -np.inf, np.float32)
    for start, sc in zip(starts, scores):
        if sc is None or not np.isfinite(sc) or sc < threshold:
            continue
        sel = (ft >= start) & (ft < start + win_s)
        in_song |= sel
        best[sel] = np.maximum(best[sel], sc)
    m = result.sound_mask & in_song
    vocal = float(m.sum() * dtf)
    runs = _runs(m)
    if not runs:
        return vocal, []
    max_gap = max(1, int(round(gap_s / dtf)))
    merged = [list(runs[0])]
    for a, b in runs[1:]:
        if a - merged[-1][1] < max_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    bouts = []
    for a, b in merged:
        on, off = float(ft[a] - dtf / 2), float(ft[b - 1] + dtf / 2)
        if off - on >= min_s:
            bouts.append((max(0.0, on), off, float(np.max(best[a:b]))))
    return vocal, bouts
