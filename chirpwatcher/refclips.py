"""Reference clips: where each one comes from, and its Perch embeddings, kept next to it.

In each reference folder (the bird's song_reference, the species library, any folder of song
clips) ChirpWatcher keeps, when it may write there:

  _sources.json           clip file name -> {"recording": path (or just its name), "start": s, "end": s}:
                          where in which recording the clip was cut (written when clips are saved)
  _perch_embeddings.npz   each clip's Perch embeddings, one per 5 s window as the song scorer cuts
                          the clip, with the clip's size and time (a changed clip is embedded again)

A folder it may not write in (an archive, a folder inside a bird's recordings, a read-only one)
has its embeddings in <bird output>/models/ref_embeddings/<folder hash>.npz instead.

The song scorer reads and fills these (reference_centroid), so does `chirpwatcher embed-reference`,
and the clip chooser places the reference clips on the sound map with them.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

SOURCES = "_sources.json"
EMB = "_perch_embeddings.npz"

# A saved clip's name: <recording>__<start>-<end>s.wav (seconds in the recording); older clips:
# <recording>__<start>s.wav, starter clips: <similarity>__<recording>__<start>s.wav.
CLIP_NAME = re.compile(r"^(?:\d\.\d{3}__)?(?P<stem>.+?)__(?P<a>\d+(?:\.\d+)?)(?:-(?P<b>\d+(?:\.\d+)?))?s$")


def parse_name(name: str) -> tuple[str, float, float | None] | None:
    """(recording stem, start, end or None) from a clip file's name, if it follows CLIP_NAME."""
    m = CLIP_NAME.match(Path(name).stem)
    if not m:
        return None
    return m["stem"], float(m["a"]), float(m["b"]) if m["b"] else None


def model_name(cfg_or_name) -> str:
    """The model's name as it labels embeddings (perch_v2_cpu gives the same embeddings as perch_v2)."""
    n = cfg_or_name if isinstance(cfg_or_name, str) else cfg_or_name["perch"]["model"]
    return "perch_v2" if n == "perch_v2_cpu" else str(n)


def _plain_folder(cfg, folder: Path) -> bool:
    from chirpwatcher import archives, guard
    return archives.split(folder) is None and folder.is_dir() and guard.data_root_of(folder, cfg) is None


def _fallback(cfg, folder: Path) -> Path:
    h = hashlib.sha1(os.path.normcase(os.path.abspath(str(folder))).encode()).hexdigest()[:16]
    return Path(cfg.output_dir) / "models" / "ref_embeddings" / f"{h}.npz"


def _places(cfg, folder: Path) -> list[Path]:
    """Where a folder's embeddings may be: next to the clips first, then in the bird's output."""
    folder = Path(folder)
    return ([folder / EMB] if _plain_folder(cfg, folder) else []) + [_fallback(cfg, folder)]


def _stat(f) -> tuple[int, float]:
    from chirpwatcher import archives
    try:
        size, mtime = archives.stat(f)
        return int(size), round(float(mtime), 3)
    except (OSError, KeyError, ValueError):
        return -1, -1.0


def _read_npz(p: Path, model: str, window: float) -> dict[str, tuple[tuple[int, float], np.ndarray]]:
    if not p.exists():
        return {}
    try:
        with np.load(p, allow_pickle=False) as z:
            if str(z["model"]) != model or abs(float(z["window"]) - window) > 1e-6:
                return {}
            names, size, mtime, n, emb = (z["name"].astype(str), z["size"], z["mtime"], z["n"], z["emb"])
    except Exception:  # noqa: BLE001 - a broken file is redone
        return {}
    out, k = {}, 0
    for nm, s, t, c in zip(names, size, mtime, n):
        out[str(nm)] = ((int(s), round(float(t), 3)), emb[k:k + int(c)])
        k += int(c)
    return out


def _write_npz(p: Path, d: dict, model: str, window: float):
    names = sorted(d)
    embs = [d[k][1] for k in names]
    dim = next((e.shape[1] for e in embs if e.ndim == 2 and len(e)), 0)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez_compressed(tmp, name=np.array(names, dtype=str), size=np.array([d[k][0][0] for k in names], np.int64),
                        mtime=np.array([d[k][0][1] for k in names], np.float64),
                        n=np.array([len(e) for e in embs], np.int32),
                        emb=np.concatenate(embs).astype(np.float32) if embs else np.zeros((0, dim), np.float32),
                        model=model, window=float(window))
    os.replace(tmp, p)


def stored(cfg, files, model: str | None = None) -> dict[Path, np.ndarray]:
    """The stored embeddings of these clip files (those still as they were when embedded)."""
    model = model_name(model or cfg)
    window = float(cfg["perch"]["window_seconds"])
    out: dict[Path, np.ndarray] = {}
    by_folder: dict[Path, list[Path]] = {}
    for f in files:
        by_folder.setdefault(Path(f).parent, []).append(Path(f))
    for folder, fs in by_folder.items():
        have: dict = {}
        for p in reversed(_places(cfg, folder)):  # next to the clips wins
            have.update(_read_npz(p, model, window))
        for f in fs:
            e = have.get(f.name)
            if e is not None and e[0] == _stat(f):
                out[f] = e[1]
    return out


def put(cfg, items: dict, model: str | None = None) -> None:
    """Store embeddings: {clip file: (n, dim) array}, next to the clips where possible."""
    from chirpwatcher import guard
    model = model_name(model or cfg)
    window = float(cfg["perch"]["window_seconds"])
    by_folder: dict[Path, dict] = {}
    for f, e in items.items():
        by_folder.setdefault(Path(f).parent, {})[Path(f).name] = (_stat(f), np.asarray(e, np.float32))
    for folder, new in by_folder.items():
        for p in _places(cfg, folder):
            try:
                guard.refuse(p, cfg, "store reference embeddings in")
                d = _read_npz(p, model, window)
                d.update(new)
                _write_npz(p, d, model, window)
                break
            except OSError:
                continue


def embed(cfg, model, f) -> np.ndarray:
    """A clip's Perch embeddings, cut as the song scorer cuts it (5 s windows, the last one padded)."""
    from chirpwatcher import audio
    from chirpwatcher.perch import SAMPLE_RATE, frame
    x, sr = audio.load_mono(f, cfg["perch"]["channel"])
    w = float(cfg["perch"]["window_seconds"])
    wins, _ = frame(audio.resample(x, sr, SAMPLE_RATE), w, w)
    return np.asarray(model.infer(wins)[0], np.float32)


def window_starts(cfg, f) -> np.ndarray:
    """Where in a clip each of its embeddings' windows starts (s), from its length alone."""
    from math import gcd

    from chirpwatcher import audio
    from chirpwatcher.perch import SAMPLE_RATE
    i = audio.info(f)
    sr, n = int(i["samplerate"]), int(i["frames"])
    if sr != SAMPLE_RATE:
        g = gcd(sr, SAMPLE_RATE)
        n = -(-n * (SAMPLE_RATE // g) // (sr // g))
    W = int(float(cfg["perch"]["window_seconds"]) * SAMPLE_RATE)
    if n <= W:
        return np.zeros(1)
    starts = list(range(0, n - W + 1, W))
    if n - (starts[-1] + W) > SAMPLE_RATE:
        starts.append(n - W)
    return np.asarray(starts, float) / SAMPLE_RATE


def file_embeddings(cfg, model, files, progress=print) -> dict[Path, np.ndarray]:
    """Every file's embeddings: stored ones, the others computed with Perch now (and stored)."""
    files = [Path(f) for f in files]
    out = stored(cfg, files, model.name)
    todo = [f for f in files if f not in out]
    if todo:
        progress(f"[song] embedding {len(todo)} reference clip{'s' if len(todo) > 1 else ''} with Perch")
        new = {f: embed(cfg, model, f) for f in todo}
        try:
            put(cfg, new, model.name)
        except Exception as e:  # noqa: BLE001 - not stored: computed again next time
            progress(f"[song] reference embeddings not stored: {e}")
        out.update(new)
    return out


def fill_from_windows(cfg, files, by_stem: dict, have: dict | None = None) -> dict[Path, np.ndarray]:
    """Clips that are exactly one analysed 5 s window of the bird's recordings (saved from the sound
    map, starter clips) take that window's stored embedding: no Perch run. Returns those stored."""
    from chirpwatcher import audio
    from chirpwatcher.embstore import FILE, open_embeddings
    files = [Path(f) for f in files]
    have = stored(cfg, files) if have is None else have
    w = float(cfg["perch"]["window_seconds"])
    want: dict[Path, tuple[str, float]] = {}
    srcs: dict[Path, dict] = {}
    for f in files:
        if f in have:
            continue
        src = source_of(f, srcs.setdefault(f.parent, read_sources(f.parent)), by_stem)
        try:
            if src is None or abs(float(audio.info(f)["duration"]) - w) > 0.01:
                continue
        except Exception:  # noqa: BLE001
            continue
        want[f] = src
    db_file = Path(cfg.output_dir) / FILE
    if not want or not db_file.exists():
        return {}
    with open_embeddings(Path(cfg.output_dir)) as db:
        got = db.get_many({p for p, _ in want.values()})
    new = {}
    for f, (p, t) in want.items():
        g = got.get(str(p))
        if g is not None:
            i = np.flatnonzero(np.abs(g[0] - t) < 0.01)
            if len(i):
                new[f] = g[1][i[:1]].astype(np.float32)
    if new:
        put(cfg, new)
    return new


def seed(cfg, model: str, files, emb: np.ndarray) -> int:
    """Store per-clip embeddings split from an older cache of all of them together (files in order),
    when the clips' lengths account for every row. Returns the clips stored."""
    files = [Path(f) for f in files]
    have = stored(cfg, files, model)
    if len(have) == len(files):
        return 0
    try:
        counts = [len(window_starts(cfg, f)) for f in files]
    except Exception:  # noqa: BLE001
        return 0
    if sum(counts) != len(emb):
        return 0
    k, new = 0, {}
    for f, c in zip(files, counts):
        if f not in have:
            new[f] = emb[k:k + c]
        k += c
    put(cfg, new, model)
    return len(new)


def reference_folders(cfg, own: list[str] | None = None) -> tuple[list[Path], str]:
    """The folders the bird is scored against: its own reference (``own``: as the control panel
    shows it, else from the settings), else its species library. Also says which ("own", "species", "")."""
    from chirpwatcher.song import _as_list, species_files, species_folder
    if own is None:
        ref = cfg["song"]["reference"]
        own = [str(x) for x in _as_list(ref.get("default") or [])]
        for v in (ref.get("by_source") or {}).values():
            own += [str(x) for x in _as_list(v)]
    own = [x for x in dict.fromkeys(own) if x]
    if own:
        return [Path(x) for x in own], "own"
    if species_files(cfg):
        return [species_folder(cfg)], "species"
    return [], ""


def reference_files(cfg, own: list[str] | None = None) -> list[Path]:
    from chirpwatcher.song import _audio_files
    folders, _ = reference_folders(cfg, own)
    return _audio_files([str(f) for f in folders])


# ------------------------------------------------------------------ sources --
def read_sources(folder) -> dict[str, dict]:
    p = Path(folder) / SOURCES
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except (OSError, ValueError):
        return {}


def add_sources(cfg, folder, entries: dict[str, dict]) -> None:
    """Remember where clips come from: {clip name: {"recording": ..., "start": s, "end": s}}."""
    from chirpwatcher import guard
    folder = Path(folder)
    if not entries or not _plain_folder(cfg, folder):
        return
    p = guard.refuse(folder / SOURCES, cfg)
    d = read_sources(folder)
    d.update(entries)
    try:
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(d, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        pass


def recordings_by_stem(con) -> dict[str, str]:
    """The bird's recordings by file name without extension (names found more than once: left out)."""
    out: dict[str, str] = {}
    dup: set[str] = set()
    for (p,) in con.execute("SELECT path FROM files"):
        s = Path(str(p).replace("\\", "/")).stem
        if s in out:
            dup.add(s)
        out[s] = p
    for s in dup:
        out.pop(s, None)
    return out


def source_of(f, sources: dict, by_stem: dict | None = None) -> tuple[str, float] | None:
    """(recording, where the clip starts in it) for a clip: from _sources.json, else from its name
    (<recording>__<start>[-<end>]s.wav) with the recording looked up by name. None: not known."""
    f = Path(f)
    e = sources.get(f.name)
    if e and e.get("recording") is not None:
        rec = str(e["recording"])
        if by_stem is not None and rec in by_stem:
            rec = by_stem[rec]
        return rec, float(e.get("start", 0.0))
    nm = parse_name(f.name)
    if nm is None:
        return None
    rec = (by_stem or {}).get(nm[0])
    return (rec, nm[1]) if rec else None


# ---------------------------------------------------------------- the map --
def place(map_xy: np.ndarray, map_emb: np.ndarray, emb: np.ndarray, k: int = 8) -> np.ndarray:
    """Where windows would land on the sound map: the similarity-weighted mean place of their k most
    similar map windows (the map itself is not refitted)."""
    from chirpwatcher.song import _unit
    if not len(emb) or not len(map_emb):
        return np.zeros((len(emb), 2), np.float32)
    s = _unit(emb) @ _unit(map_emb).T
    k = min(k, s.shape[1])
    idx = np.argpartition(-s, k - 1, axis=1)[:, :k]
    w = np.clip(np.take_along_axis(s, idx, 1), 1e-3, None) ** 4
    return (np.einsum("nk,nkd->nd", w, map_xy[idx]) / w.sum(1, keepdims=True)).astype(np.float32)
