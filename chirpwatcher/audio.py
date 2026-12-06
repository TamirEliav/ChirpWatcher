"""WAV reading helpers."""
from __future__ import annotations

from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def wav_declared_end(path) -> int:
    """File size the RIFF header promises (end of the 'data' chunk), or 0 if
    it can't tell (not RIFF/WAV, or a streaming placeholder size). libsndfile
    silently trims to the data present, so this is how a truncated or
    still-growing file is caught."""
    import struct
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            return 0
        pos = 12
        while True:
            f.seek(pos)
            ch = f.read(8)
            if len(ch) < 8:
                return 0
            cid, size = ch[:4], struct.unpack("<I", ch[4:])[0]
            if cid == b"data":
                if size in (0, 0xFFFFFFFF):
                    return 0
                return pos + 8 + size
            pos += 8 + size + (size & 1)


def info(path) -> dict:
    """Header info. ``expected_bytes`` is the minimum file size the header
    implies (0 if unknown), used to catch truncated / still-growing files."""
    i = sf.info(str(path))
    return {"duration": float(i.duration), "samplerate": int(i.samplerate), "channels": int(i.channels),
            "frames": int(i.frames), "expected_bytes": wav_declared_end(path)}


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
