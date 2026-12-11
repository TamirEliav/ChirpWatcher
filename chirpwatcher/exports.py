"""Exports for analysis elsewhere: tables (CSV) and song clips (WAV).

* ``reports/data/days.csv`` and ``bouts.csv`` are written with the overview report (also
  ``chirpwatcher export-tables``): one row per day / per song bout, with days since day 0.
* ``chirpwatcher export-clips`` cuts song bouts of chosen days into WAV files (e.g. 20 per day spread
  over the day) for SAP, Praat, Avisoft or a hand check, with an index CSV.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from chirpwatcher.locate import here


def _day_numbers(cfg, df: pd.DataFrame, days) -> tuple[list, str]:
    from chirpwatcher.report import day_ref
    ref = day_ref(cfg, df)
    if not ref["date"]:
        return [None] * len(days), ref["label"]
    r = dt.date.fromisoformat(ref["date"])
    return [(d - r).days for d in days], ref["label"]


def _num_col(label: str) -> str:
    """Column of days since day 0: 'dph', or 'day_number' (not to clash with the date column 'day')."""
    return "day_number" if label in ("day", "") else label


def _hhmm(shift: int, v) -> str:
    if v is None or not np.isfinite(v):
        return ""
    return (dt.datetime(2000, 1, 1, shift % 24) + dt.timedelta(seconds=float(v))).strftime("%H:%M:%S")


def tables(cfg, df: pd.DataFrame, bouts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(days, bouts) tables from the report's prepared files and bouts."""
    from chirpwatcher.report import day_spans
    shift = int(cfg["report"]["day_start_hour"])
    days = sorted(df["day"].unique())
    nums, label = _day_numbers(cfg, df, days)
    sp = day_spans(df, bouts, days, shift).set_index("day")
    g = df.groupby("day")
    bg = bouts.groupby("day")["dur"] if len(bouts) else None
    rows = []
    for d, n in zip(days, nums):
        f = g.get_group(d)
        bd = bg.get_group(d) if bg is not None and d in bg.groups else pd.Series(dtype=float)
        s = sp.loc[d]
        rows.append({"day": d, _num_col(label): n, "files": len(f), "recorded_h": round(f["duration"].sum() / 3600, 3),
                     "song_files": int((f["status"] == "song").sum()),
                     "song_min": round(f["song_time"].sum() / 60, 3), "bouts": int(f["bouts"].sum()),
                     "bout_median_s": round(float(bd.median()), 3) if len(bd) else None,
                     "bout_mean_s": round(float(bd.mean()), 3) if len(bd) else None,
                     "first_song": _hhmm(shift, s["first"]), "last_song": _hhmm(shift, s["last"]),
                     "song_5pct_by": _hhmm(shift, s["q05"]), "song_95pct_by": _hhmm(shift, s["q95"]),
                     "recording_start": _hhmm(shift, s["rec_start"]), "recording_end": _hhmm(shift, s["rec_end"]),
                     "errors": int(f["error"].notna().sum()) if "error" in f else 0})
    days_t = pd.DataFrame(rows)
    num = dict(zip(days, nums))
    b = bouts.sort_values("time")
    bouts_t = pd.DataFrame({
        "day": b["day"], _num_col(label): [num.get(d) for d in b["day"]],
        "start_time": b["time"].dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3],
        "duration_s": b["dur"].round(3), "score": b["score"].round(3),
        "file": [here(p) for p in b["path"]], "file_time": b["rec_time"].dt.strftime("%Y-%m-%d %H:%M:%S"),
        "onset_s": b["onset"].astype(float).round(3), "offset_s": b["offset"].astype(float).round(3),
        # a bout that runs into the next recording(s) (song.join_files): how many files, and the others
        "n_files": b["n_files"] if "n_files" in b else 1,
        "next_files": [" | ".join(here(q) for q, _ in parts[1:]) for parts in b["parts"]] if "parts" in b else ""})
    return days_t, bouts_t


def write_tables(cfg, df: pd.DataFrame, bouts: pd.DataFrame, folder: Path) -> list[Path]:
    from chirpwatcher import guard
    guard.refuse(folder, cfg, "write tables in")
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name, t in zip(("days.csv", "bouts.csv"), tables(cfg, df, bouts)):
        p = folder / name
        tmp = p.with_suffix(".tmp")
        t.to_csv(tmp, index=False)
        try:
            tmp.replace(p)
        except PermissionError:  # open in Excel: keep the old one
            tmp.unlink(missing_ok=True)
            print(f"[export] {p} is open in another program; not updated")
            continue
        out.append(p)
    return out


def prepared(cfg, store) -> tuple[pd.DataFrame, pd.DataFrame]:
    from chirpwatcher.report import _prepare, _prepare_bouts
    shift = int(cfg["report"]["day_start_hour"])
    df = _prepare(store.files_df(), shift)
    bouts = _prepare_bouts(store.bouts_df(joined=True), set(df.loc[df["status"] == "song", "path"]), shift)
    return df, bouts


# ------------------------------------------------------------------ clips --
def pick_spread(times: pd.Series, n: int) -> np.ndarray:
    """Positions of n items spread evenly over time (all when there are fewer)."""
    if len(times) <= n:
        return np.arange(len(times))
    order = np.argsort(times.to_numpy())
    return np.sort(order[np.linspace(0, len(order) - 1, n).round().astype(int)])


def read_span(parts, lo: float, hi: float) -> tuple[np.ndarray, int]:
    """Audio (int16, frames x channels) from `lo` to `hi` seconds after the start of the first of
    `parts` ((path, seconds from the first file's start), ...): a bout that runs across back-to-back
    recordings is read from each of them and put together (silence where they do not meet)."""
    from chirpwatcher import audio
    got, sr0 = [], None
    for path, at in parts:
        info = audio.info(path)
        sr, n = int(info["samplerate"]), int(info["frames"])
        if sr0 is None:
            sr0 = sr
        elif sr != sr0:
            break  # a different sample rate: keep what fits together
        a, z = max(0, int(round((lo - at) * sr))), min(n, int(round((hi - at) * sr)))
        if z > a:
            x, _ = audio.read(path, start=a, stop=z, dtype="int16", always_2d=True)
            got.append((int(round((at - lo) * sr)) + a, x))
    if not got:
        raise ValueError("nothing to read")
    if len(got) == 1:
        return got[0][1], sr0
    ch = min(x.shape[1] for _, x in got)
    start = min(p for p, _ in got)
    out = np.zeros((max(p + len(x) for p, x in got) - start, ch), np.int16)
    for p, x in got:
        out[p - start:p - start + len(x)] = x[:, :ch]
    return out, sr0


def export_clips(cfg, store, out: Path, days=None, per_day: int = 20, pad: float = 0.5,
                 min_score: float | None = None, min_dur: float = 0.0, progress=print) -> Path:
    """Cut song bouts to WAV files: per day `per_day` bouts spread over the day (with `pad` s around each).
    `days`: None (all), or (first, last) dates. Writes clips.csv next to them; returns it."""
    import soundfile as sf
    from chirpwatcher import audio
    df, b = prepared(cfg, store)
    if days:
        b = b[(b["day"] >= days[0]) & (b["day"] <= days[1])]
    if min_score is not None:
        b = b[b["score"] >= min_score]
    if min_dur:
        b = b[b["dur"] >= min_dur]
    nums = dict(zip(sorted(df["day"].unique()), _day_numbers(cfg, df, sorted(df["day"].unique()))[0]))
    label = _day_numbers(cfg, df, [])[1]
    picks = [g.iloc[pick_spread(g["time"], per_day)] for _, g in b.groupby("day")]
    sel = pd.concat(picks) if picks else b.iloc[:0]
    from chirpwatcher import guard
    guard.refuse(out, cfg, "write clips in")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, r in enumerate(sel.itertuples()):
        try:
            x, sr = read_span(getattr(r, "parts", None) or ((r.path, 0.0),), float(r.onset) - pad, float(r.offset) + pad)
        except Exception as err:
            progress(f"[clips] skipped {r.path}: {type(err).__name__}: {err}")
            continue
        dn = nums.get(r.day)
        name = (f"{r.day}{'_' + label + str(dn) if dn is not None else ''}_{r.time:%H%M%S}_"
                f"{Path(str(r.path)).stem[:60]}_{float(r.onset):.1f}s.wav")
        sf.write(out / name, x, sr, subtype="PCM_16")
        rows.append({"clip": name, "day": r.day, _num_col(label): dn, "time": f"{r.time:%Y-%m-%d %H:%M:%S}",
                     "bout_duration_s": round(float(r.dur), 3), "score": round(float(r.score), 3),
                     "pad_s": pad, "file": here(r.path), "onset_s": round(float(r.onset), 3)})
        if (i + 1) % 25 == 0:
            progress(f"[clips] {i + 1}/{len(sel)}")
    idx = out / "clips.csv"
    pd.DataFrame(rows).to_csv(idx, index=False)
    progress(f"[clips] {len(rows)} clips from {sel['day'].nunique() if len(sel) else 0} days in {out}")
    return idx
