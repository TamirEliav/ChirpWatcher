"""WAV reading helpers."""
from __future__ import annotations

from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def _wav_chunks(f) -> dict | None:
    """RIFF/WAVE header of an open binary file: format fields and where the 'data' chunk is."""
    import struct
    head = f.read(12)
    if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        return None
    out: dict = {}
    pos = 12
    while True:
        f.seek(pos)
        ch = f.read(8)
        if len(ch) < 8:
            return out
        cid, size = ch[:4], struct.unpack("<I", ch[4:])[0]
        if cid == b"fmt ":
            fmt = f.read(16)
            if len(fmt) == 16:
                _, ch_, sr, _, align, _ = struct.unpack("<HHIIHH", fmt)
                out.update(channels=ch_, samplerate=sr, block_align=align)
        elif cid == b"data":
            out.update(data_pos=pos + 8, data_size=size)
            return out
        pos += 8 + size + (size & 1)


def wav_declared_end(path) -> int:
    """File size the RIFF header promises (end of the 'data' chunk), or 0 if
    it can't tell (not RIFF/WAV, or a streaming placeholder size). libsndfile
    silently trims to the data present, so this is how a truncated or
    still-growing file is caught."""
    from chirpwatcher.locate import here
    with open(here(path), "rb") as f:
        h = _wav_chunks(f)
    if not h or "data_pos" not in h or h["data_size"] in (0, 0xFFFFFFFF):
        return 0
    return h["data_pos"] + h["data_size"]


def info(path) -> dict:
    """Header info. ``expected_bytes`` is the minimum file size the header
    implies (0 if unknown), used to catch truncated / still-growing files.
    A recording inside an archive is read from its first bytes only. A recording whose folder
    moved is read where it is now (locate.py)."""
    from chirpwatcher import archives
    from chirpwatcher.locate import here
    path = here(path)
    if archives.split(path) is not None:
        import io
        size = archives.stat(path)[0]
        h = _wav_chunks(io.BytesIO(archives.read_head(path, 1 << 16)))
        if h and h.get("block_align") and h.get("samplerate") and "data_pos" in h:
            n = h["data_size"]
            known = n not in (0, 0xFFFFFFFF)
            frames = (min(n, size - h["data_pos"]) if known else size - h["data_pos"]) // h["block_align"]
            return {"duration": frames / h["samplerate"], "samplerate": int(h["samplerate"]),
                    "channels": int(h["channels"]), "frames": int(frames),
                    "expected_bytes": h["data_pos"] + n if known else 0}
        i = sf.info(archives.source(path))  # not a plain WAV: decode the whole member
        return {"duration": float(i.duration), "samplerate": int(i.samplerate), "channels": int(i.channels),
                "frames": int(i.frames), "expected_bytes": 0}
    i = sf.info(str(path))
    return {"duration": float(i.duration), "samplerate": int(i.samplerate), "channels": int(i.channels),
            "frames": int(i.frames), "expected_bytes": wav_declared_end(path)}


def read(path, start: int = 0, stop: int | None = None, **kw):
    """soundfile.read that also reads recordings inside .7z/.zip archives (and where they are
    now, when their folder moved)."""
    from chirpwatcher import archives
    from chirpwatcher.locate import here
    return sf.read(archives.source(here(path)), start=start, stop=stop, **kw)


def load_mono(path, channel="mean") -> tuple[np.ndarray, int]:
    """Read a WAV as float32 mono. ``channel`` is 'mean' or a channel index."""
    x, sr = read(path, dtype="float32", always_2d=True)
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
