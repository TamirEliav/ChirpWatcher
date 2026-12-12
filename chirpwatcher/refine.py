"""Bout edges set by what the sound is (second pass, only at the edges of song bouts).

The first pass finds song with 5 s Perch windows and cuts bouts by loudness (features.song_bouts):
noise or calls next to the song are taken into the bout, a bout whose last window scored too low is
cut at the window edge, and a call that shares a window with song can become a "bout" of its own.

This pass looks at the sound events (tier-1 runs, millisecond edges) at each bout's edges and asks
Perch about ONE event at a time: a 5 s input holding the 0.5 s around the event, the rest replaced
by the file's own quiet background ("masked"). Its score against the bird's song reference says
whether the event is song.

  * trim: from each edge walk inward, dropping events that are not song, up to the first song event
    (at the start, events scoring in the intro-note band just before it are kept: introductory notes)
  * extend: from each edge walk outward over events closer than bout_gap_seconds, adding song (and,
    at the start, intro notes), up to the first event that is not
  * a bout with no song event is removed; bouts that come closer than bout_gap_seconds are joined;
    bouts shorter than bout_min_seconds are dropped
  * split (song.refine_split): inside a bout, song events bout_gap_seconds or more apart split it,
    whatever is between them (calls and noise no longer hold a bout together, as silence does not);
    found by scoring the middle of each such stretch, not every event
Only the next event of every open edge is scored, in one Perch batch for many files at a time
(about 4-5 Perch inputs per bout). Event scores are kept in the database (event_scores), so
re-cutting bouts later (`chirpwatcher bouts`) needs Perch only for events never scored.

Thresholds are per bird (calibrate): song = midway between the 95th percentile of sound events in
recordings without song and the 5th percentile of events in the middle of song bouts; the intro-note
band starts at that 95th percentile. Settings can fix either value.
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np

from chirpwatcher import audio, features

VERSION = 1
CTX = 0.5          # seconds of audio around an event's centre that Perch hears
MAX_SEG = 1.5      # a longer event is heard whole, up to this
DEFAULT_THR, DEFAULT_LO = 0.25, 0.15   # until a bird has enough data to calibrate (BF_25-128's values)
MIN_CAL = 60       # calibration needs this many song and non-song events


def enabled(cfg) -> bool:
    return bool(cfg["song"].get("refine_edges", True)) and bool(cfg["perch"]["enabled"])


# ---- sound events and the masked input ------------------------------------------------------

def events(t1) -> list[tuple[float, float]]:
    """Tier-1 sound events [(start, end)] in seconds."""
    ft, m = t1.frame_times, t1.sound_mask
    if ft.size < 2:
        return []
    dtf = float(np.median(np.diff(ft)))
    return [(max(0.0, float(ft[a] - dtf / 2)), float(ft[z - 1] + dtf / 2)) for a, z in features._runs(m)]


def background(x32: np.ndarray, evs, sr: int, seconds: float = 1.0) -> np.ndarray:
    """5 s of the file's own background: its quietest `seconds` away from every sound event,
    repeated with 50 ms crossfades (the quietest second anywhere when there is none)."""
    W, n = 5 * sr, int(seconds * sr)
    if x32.size < n:
        return np.zeros(W, np.float32)
    busy = np.zeros(x32.size, bool)
    for s, e in evs:
        busy[max(0, int((s - 0.05) * sr)):int((e + 0.05) * sr)] = True
    step = sr // 8
    starts = np.arange(0, x32.size - n + 1, step)
    c = np.concatenate([[0.0], np.cumsum(x32.astype(np.float64) ** 2)])
    pw = (c[starts + n] - c[starts]) / n
    cb = np.concatenate([[0], np.cumsum(busy)])
    free = (cb[starts + n] - cb[starts]) == 0
    at = int(starts[np.argmin(np.where(free, pw, np.inf))] if free.any() else starts[np.argmin(pw)])
    piece = x32[at:at + n].astype(np.float32)
    xf = int(0.05 * sr)
    fade = np.linspace(0, 1, xf, dtype=np.float32)
    out = piece.copy()
    while out.size < W:
        out = np.concatenate([out[:-xf], out[-xf:] * (1 - fade) + piece[:xf] * fade, piece[xf:]])
    return out[:W]


def masked(x32: np.ndarray, filler: np.ndarray, s: float, e: float, sr: int) -> np.ndarray:
    """The Perch input for event (s, e): the audio around it in the middle, the rest background."""
    c = (s + e) / 2
    a, z = min(s, c - CTX / 2), max(e, c + CTX / 2)
    if z - a > MAX_SEG:
        a, z = c - MAX_SEG / 2, c + MAX_SEG / 2
    seg = x32[max(0, int(round(a * sr))):min(x32.size, int(round(z * sr)))]
    x = filler.copy()
    n = min(seg.size, x.size)
    at = (x.size - n) // 2
    fade = int(0.005 * sr)
    g = np.ones(n, np.float32)
    if n > 2 * fade:
        r = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade, dtype=np.float32))
        g[:fade], g[-fade:] = r, r[::-1]
    x[at:at + n] = g * seg[:n] + (1 - g) * x[at:at + n]
    return x


# ---- keys -------------------------------------------------------------------------------------

def score_key(cfg, scorer) -> str:
    """What an event's score depends on (the cache in event_scores)."""
    from chirpwatcher.song import reference_signature
    return hashlib.sha1(json.dumps([VERSION, CTX, MAX_SEG, scorer.tag, reference_signature(cfg)]).encode()).hexdigest()[:16]


def state_key(cfg, skey: str, thr: float, lo: float | None) -> str:
    """What a file's refined bouts depend on (files.refined)."""
    s = cfg["song"]
    return hashlib.sha1(json.dumps([skey, round(thr, 4), None if lo is None else round(lo, 4),
                                    s["bout_gap_seconds"], s["bout_min_seconds"], cfg["tier1"],
                                    bool(s.get("refine_split", True))],
                                   sort_keys=True, default=str).encode()).hexdigest()[:16]


# ---- the walk ---------------------------------------------------------------------------------

def walk(evs, bouts, score_of, thr: float, lo: float | None, gap: float, min_len: float, split: bool = False):
    """Refine one file's bouts. `score_of(j)` returns event j's score or None (not scored yet).
    Returns (needed, result): the event indices still to score, or ([], refined bouts
    [(on, off, score, raw_on, raw_off)]) once every edge is settled.
    split: inside a bout, song events `gap` or more apart split it, whatever (not song) is between
    them. Found without scoring every event: between two song events at least `gap` apart, the
    event nearest the middle is scored, and so on, until each such stretch is broken up by song
    or is known to hold none. A piece after a split keeps the intro notes just before its song."""
    need, done = [], []
    for on, off, sc in bouts:
        inside = [j for j, (s, e) in enumerate(evs) if e > on and s < off]
        if not inside:
            continue
        first, last = inside[0], inside[-1]
        # Both edges inward at once. Start: skip "not song"; a run of intro notes just before the
        # first song event stays. End: skip "not song".
        j, run, start, wait = first, None, None, False
        while j <= last:
            v = score_of(j)
            if v is None:
                need.append(j); wait = True; break
            if v >= thr:
                start = run if run is not None else j; break
            run = (j if run is None else run) if lo is not None and v >= lo else None
            j += 1
        j, end = last, None
        while j >= first:
            v = score_of(j)
            if v is None:
                need.append(j); wait = True; break
            if v >= thr:
                end = j; break
            j -= 1
        if wait or start is None or end is None:
            continue  # waiting for scores, or no song event: removed
        # outward: neighbours closer than `gap` that are song (intro notes too, at the start)
        blocked = False
        while start > 0 and evs[start][0] - evs[start - 1][1] < gap:
            v = score_of(start - 1)
            if v is None:
                need.append(start - 1); blocked = True; break
            if v >= thr or (lo is not None and v >= lo):
                start -= 1
            else:
                break
        while end < len(evs) - 1 and evs[end + 1][0] - evs[end][1] < gap:
            v = score_of(end + 1)
            if v is None:
                need.append(end + 1); blocked = True; break
            if v >= thr:
                end += 1
            else:
                break
        if blocked:
            continue
        if not split:
            done.append((evs[start][0], evs[end][1], sc, on, off))
            continue
        sg = [j for j in range(start, end + 1) if (score_of(j) or 0.0) >= thr]
        asks = []
        for a, b in zip(sg, sg[1:]):
            if evs[b][0] - evs[a][1] >= gap:
                unk = [i for i in range(a + 1, b) if score_of(i) is None]
                if unk:
                    mid = (evs[a][1] + evs[b][0]) / 2
                    asks.append(min(unk, key=lambda i: abs((evs[i][0] + evs[i][1]) / 2 - mid)))
        if asks:
            need += asks
            continue
        p0 = start
        for a, b in zip(sg, sg[1:]):
            if evs[b][0] - evs[a][1] >= gap:  # all between is scored, none of it song
                done.append((evs[p0][0], evs[a][1], sc, on, off))
                p0 = b
                while (lo is not None and p0 - 1 > a and lo <= score_of(p0 - 1) < thr
                       and evs[p0][0] - evs[p0 - 1][1] < gap):
                    p0 -= 1
        done.append((evs[p0][0], evs[end][1], sc, on, off))
    if need:
        return sorted(set(need)), None
    done.sort()
    out = []
    for on, off, sc, r0, r1 in done:
        if out and on - out[-1][1] < gap:
            p = out[-1]
            out[-1] = (p[0], max(p[1], off), max(p[2], sc), min(p[3], r0), max(p[4], r1))
        else:
            out.append((on, off, sc, r0, r1))
    return [], [b for b in out if b[1] - b[0] >= min_len]


# ---- Perch, the cache, calibration -------------------------------------------------------------

class Refiner:
    """Refines the bouts of many files at a time. Files: dicts with path, source, x32 (Perch's
    sample rate), t1 and bouts [(on, off, score)] from the first pass."""

    def __init__(self, cfg, store, model, scorer):
        from chirpwatcher.perch import SAMPLE_RATE
        self.cfg, self.store, self.model, self.scorer, self.sr = cfg, store, model, scorer, SAMPLE_RATE
        self.skey = score_key(cfg, scorer)
        s = cfg["song"]
        self.gap, self.min_len = float(s["bout_gap_seconds"]), float(s["bout_min_seconds"])
        self.split = bool(s.get("refine_split", True))
        self.cal = None
        self.perch_inputs = 0

    # Perch on masked events, through the cache
    def _score(self, reqs) -> None:
        """reqs: [(file dict, event index)] not in the cache yet: score them and store the scores."""
        if not reqs:
            return
        bs = max(16, int(self.cfg["perch"]["batch_size"]))
        rows = []
        for k in range(0, len(reqs), bs):
            part = reqs[k:k + bs]
            X = np.stack([masked(f["x32"], f["filler"], *f["evs"][j], self.sr) for f, j in part])
            emb, lg = self.model.infer(X)
            sc = self.scorer.score(emb, lg, [f["source"] for f, _ in part])
            for (f, j), v in zip(part, sc):
                v = float(v) if np.isfinite(v) else 0.0
                f["cache"][f["evs"][j]] = v
                rows.append((f["path"], round(f["evs"][j][0], 4), round(f["evs"][j][1], 4), v, self.skey))
        self.perch_inputs += len(reqs)
        self.store.save_event_scores(rows)

    def _prepare(self, f):
        f["evs"] = events(f["t1"])
        f["filler"] = background(f["x32"], f["evs"], self.sr)
        known = self.store.event_scores(f["path"], self.skey)
        f["cache"] = {ev: known[(round(ev[0], 4), round(ev[1], 4))] for ev in f["evs"]
                      if (round(ev[0], 4), round(ev[1], 4)) in known}

    def calibrate(self, read=None, force: bool = False) -> dict:
        """The bird's thresholds (settings first; else from its own data; else the defaults)."""
        s = self.cfg["song"]
        fixed_thr, fixed_lo = s.get("refine_threshold"), s.get("refine_intro_threshold")
        keep_intro = bool(s.get("refine_keep_intro", True))
        path = self.cfg.output_dir / "models" / "refine_calibration.json"
        saved = {}
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        cal = saved.get(self.skey)
        if cal is None or (not cal.get("auto") and (force or time.time() - cal.get("at", 0) > 3600)):
            cal = self._measure(read or self._read) or cal or {"auto": False}
            cal["at"] = time.time()
            saved[self.skey] = cal
            from chirpwatcher import guard
            guard.refuse(path, self.cfg)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(saved, indent=1), encoding="utf-8")
        thr = float(fixed_thr) if fixed_thr is not None else float(cal.get("thr", DEFAULT_THR))
        lo = float(fixed_lo) if fixed_lo is not None else float(cal.get("lo", DEFAULT_LO))
        lo = min(lo, thr) if keep_intro else None
        self.cal = {**cal, "thr": thr, "lo": lo, "key": state_key(self.cfg, self.skey, thr, lo)}
        return self.cal

    def ready(self) -> bool:
        """Thresholds known: calibrated from the bird's data, or fixed in the settings."""
        if self.cal is None:
            self.calibrate()
        s = self.cfg["song"]
        fixed = s.get("refine_threshold") is not None and (s.get("refine_intro_threshold") is not None
                                                           or not s.get("refine_keep_intro", True))
        return bool(self.cal.get("auto") or fixed)

    def _read(self, path):
        from chirpwatcher.perch import SAMPLE_RATE
        x, sr = audio.load_mono(path, self.cfg["perch"]["channel"])
        return x, sr, audio.resample(x, sr, SAMPLE_RATE).astype(np.float32)

    def _measure(self, read) -> dict | None:
        """Score sound events from the middle of good song bouts and from recordings without song."""
        con = self.store.con
        song = con.execute(
            """SELECT b.path, b.onset, b.offset, f.source FROM bouts b JOIN files f ON f.path = b.path
               WHERE b.offset - b.onset >= 3 AND b.score >= 0.8 ORDER BY RANDOM() LIMIT 40""").fetchall()
        noise = con.execute(
            """SELECT path, source FROM files WHERE t2_done = 1 AND COALESCE(is_song, 0) = 0
               AND sound_sec >= 0.5 AND error IS NULL ORDER BY RANDOM() LIMIT 40""").fetchall()
        if len(song) < 8 or len(noise) < 8:
            who = f"{self.cfg.bird}: " if self.cfg.bird else ""
            print(f"[refine] {who}not calibrated yet, bouts keep their first-pass edges: needs 8 song bouts of 3 s "
                  f"or more scoring 0.8 or more (has {len(song)}) and 8 recordings with sound but no song "
                  f"(has {len(noise)})")
            return None
        rng = np.random.default_rng(0)
        reqs = {"song": [], "noise": []}
        files = []
        for kind, rows in (("song", song), ("noise", [(p, None, None, s) for p, s in noise])):
            for path, on, off, source in rows:
                try:
                    x, sr, x32 = read(path)
                except Exception:
                    continue
                f = {"path": path, "source": source, "x32": x32, "t1": features.compute(x, sr, self.cfg["tier1"])}
                self._prepare(f)
                idx = [j for j, (s, e) in enumerate(f["evs"])
                       if kind == "noise" or (s - on >= 0.5 and off - e >= 0.5)]
                for j in rng.permutation(idx)[:8]:
                    reqs[kind].append((f, int(j)))
                files.append(f)
        todo = [(f, j) for k in reqs for f, j in reqs[k] if f["evs"][j] not in f["cache"]]
        self._score(todo)
        sc = {k: np.array([f["cache"][f["evs"][j]] for f, j in v]) for k, v in reqs.items()}
        if len(sc["song"]) < MIN_CAL or len(sc["noise"]) < MIN_CAL:
            return None
        n95, s05 = float(np.percentile(sc["noise"], 95)), float(np.percentile(sc["song"], 5))
        thr = (n95 + s05) / 2
        out = {"auto": True, "thr": round(thr, 4), "lo": round(min(n95, thr), 4), "noise95": round(n95, 4),
               "song05": round(s05, 4), "n_song": int(len(sc["song"])), "n_noise": int(len(sc["noise"]))}
        who = f"{self.cfg.bird}: " if self.cfg.bird else ""
        print(f"[refine] {who}calibrated: song >= {thr:.3f}, intro notes from {n95:.3f} "
              f"({out['n_song']} song / {out['n_noise']} non-song events)"
              + ("; the two overlap, edges are less sure" if s05 <= n95 else ""))
        return out

    def refine(self, files: list[dict]) -> dict:
        """Refined bouts per path: {path: [(on, off, score, raw_on, raw_off)]}."""
        if self.cal is None:
            self.calibrate()
        thr, lo = self.cal["thr"], self.cal["lo"]
        out = {f["path"]: [] for f in files if not f["bouts"]}  # nothing to refine (and no audio needed)
        pending = [f for f in files if f["bouts"]]
        for f in pending:
            self._prepare(f)
        while pending:
            reqs, still = [], []
            for f in pending:
                need, res = walk(f["evs"], f["bouts"], lambda j, f=f: f["cache"].get(f["evs"][j]), thr, lo,
                                 self.gap, self.min_len, self.split)
                if need:
                    reqs += [(f, j) for j in need]
                    still.append(f)
                else:
                    out[f["path"]] = res
            self._score(reqs)
            pending = still
        return out


# ---- files already analysed --------------------------------------------------------------------

def outdated(store, key: str, limit: int | None = None) -> list[str]:
    """Song files whose bouts are not refined with `key`."""
    q = ("SELECT path FROM files WHERE t2_done = 1 AND COALESCE(is_song, 0) = 1 AND error IS NULL "
         "AND COALESCE(refined, '') != ? ORDER BY rec_time DESC")
    return [p for (p,) in store.con.execute(q + (f" LIMIT {int(limit)}" if limit else ""), (key,))]


def catch_up(cfg, store, model, scorer, should_stop=None, progress: bool = True, chunk: int = 100,
             threshold: float | None = None, max_files: int | None = None, refiner=None) -> dict:
    """Refine the bouts of song files not refined with the current settings (reads their audio,
    re-cuts the first-pass bouts from the stored window scores, then refines them)."""
    from chirpwatcher.perch import SAMPLE_RATE
    stats = {"files": 0, "bouts": 0, "perch": 0, "errors": 0, "seconds": 0.0, "left": 0}
    if not enabled(cfg):
        return stats
    t0 = time.time()
    ref = refiner or Refiner(cfg, store, model, scorer)
    cal = ref.cal or ref.calibrate(force=True)
    todo = outdated(store, cal["key"])
    if max_files is not None and len(todo) > max_files:
        stats["left"] = len(todo) - max_files
        todo = todo[:max_files]
    if not todo:
        return stats
    thr = scorer.threshold if threshold is None else float(threshold)
    win_s = float(cfg["perch"]["window_seconds"])
    who = f"{cfg.bird}: " if cfg.bird else ""
    if progress:
        print(f"[refine] {who}{len(todo):,} song files to refine (song >= {cal['thr']:.3f}"
              + (f", intro notes from {cal['lo']:.3f}" if cal["lo"] is not None else "") + ")", flush=True)
    for c in range(0, len(todo), chunk):
        if should_stop and should_stop():
            break
        files = []
        for path in todo[c:c + chunk]:
            try:
                x, sr = audio.load_mono(path, cfg["perch"]["channel"])
                t1 = features.compute(x, sr, cfg["tier1"])
            except Exception as err:
                stats["errors"] += 1
                if stats["errors"] <= 3:
                    print(f"[refine] cannot read {path}: {err}")
                continue
            w = store.con.execute("SELECT start, score FROM windows WHERE path=? ORDER BY idx", (path,)).fetchall()
            src = store.con.execute("SELECT source FROM files WHERE path=?", (path,)).fetchone()[0]
            _, bouts = features.song_bouts(t1, [s for s, _ in w], [np.nan if v is None else float(v) for _, v in w],
                                           thr, win_s, ref.gap, ref.min_len)
            files.append({"path": path, "source": src, "t1": t1, "bouts": bouts,
                          "x32": audio.resample(x, sr, SAMPLE_RATE).astype(np.float32)})
        res = ref.refine(files)
        for f in files:
            b = res.get(f["path"], [])
            store.save_bouts(f["path"], b, refined=cal["key"])
            stats["bouts"] += len(b)
        stats["files"] += len(files)
        store.commit()
        if progress:
            print(f"  refine: {min(c + chunk, len(todo)):,}/{len(todo):,} files, {ref.perch_inputs:,} Perch inputs "
                  f"({time.time() - t0:.0f}s)", flush=True)
    stats["perch"] = ref.perch_inputs
    stats["seconds"] = time.time() - t0
    from chirpwatcher import joins
    joins.link(cfg, store)
    return stats
