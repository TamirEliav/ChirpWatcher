"""WAV reading helpers."""
from __future__ import annotations

from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def info(path) -> dict:
    i = sf.info(str(path))
    return {"duration": float(i.duration), "samplerate": int(i.samplerate), "channels": int(i.channels)}


def load_mono(path, channel="mean") -> tuple[np.ndarray, int]:
    """Read a WAV as float32 mono. ``channel`` is 'mean' or a channel index."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        y = x[:, 0]
    elif channel == "mean":
        y = x.mean(axis=1)
    else:
        y = x[:, min(int(channel), x.shape[1] - 1)]
    return np.ascontiguousarray(y), int(sr)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)
