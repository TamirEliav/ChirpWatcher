"""Discovery + processing of recordings (tiers 0-2)."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from chirpwatcher import audio, features
from chirpwatcher.db import Store
from chirpwatcher.filenames import FilenameParser

SKIP_SUFFIXES = (".tmp", ".part")


# ---------------------------------------------------------------- tier 0 --
def iter_audio_files(cfg) -> list[tuple[str, int, float]]:
    """(path, size, mtime) of every recording under the roots. Recordings inside .7z/.zip
    archives (an archive found under a root, or a root that is an archive) get the path
    ``<archive>/<member>`` and are read in place, without extracting."""
    from chirpwatcher import archives
    exts = tuple(e.lower() for e in cfg["watch"]["extensions"])
    out: list[tuple[str, int, float]] = []
    for root in cfg["watch"]["roots"]:
        out += archives.walk(root, exts, SKIP_SUFFIXES, recursive=cfg["watch"]["recursive"],
                             expand=cfg["watch"].get("archives", True))
    return out


def discover(cfg, store: Store, parser: FilenameParser) -> int:
    """Register new/changed files (header metadata only). Returns count. Recordings analysed
    before their folder moved (another PC, or compressed into an archive) are recognised where
    they are now (locate.py) and not analysed again."""
    from chirpwatcher import locate
    listing = iter_audio_files(cfg)
    if not locate.check(cfg, store, [os.path.normpath(p) for p, _, _ in listing]):
        return 0  # its analysed recordings are not under the root: do not take them all for new ones
    known = store.known()
    now = time.time()
    settle_before = now - float(cfg["watch"]["settle_seconds"])
    grace = float(cfg["watch"].get("invalid_grace_seconds", 600))
    rows = []
    total = 0
    from chirpwatcher import archives
    arc_settled: dict[str, bool] = {}
    for epath, size, mtime in listing:
        sp = archives.split(epath)
        if sp is not None:  # an archive still being written is skipped as a whole
            a = str(sp[0])
            if a not in arc_settled:
                arc_settled[a] = os.stat(a).st_mtime <= settle_before
            if not arc_settled[a]:
                continue
        elif mtime > settle_before:
            continue  # may still be written
        path = locate.identity(os.path.normpath(epath))  # the path it was analysed under
        prev = known.get(path)
        moved = path != os.path.normpath(epath)  # (an archive may keep other file times, e.g. zip: 2 s)
        if prev and prev[0] == size and (moved or abs(prev[1] - mtime) < 1e-3):
            continue
        st = os.stat_result((0, 0, 0, 0, 0, 0, size, mtime, mtime, mtime))
        row = {"path": path, "size": st.st_size, "mtime": st.st_mtime, "error": None,
               "source": None, "rec_time": None, "name_fmt": None,
               "duration": None, "samplerate": None, "channels": None}
        try:
            p = parser.parse(os.path.normpath(epath))  # where it is: the bird id comes from its root
            if p is None:
                row["error"] = "unparseable filename"
            else:
                row.update(source=p.source, rec_time=p.time.isoformat(sep=" ", timespec="milliseconds"), name_fmt=p.fmt)
            info = audio.info(path)
            if info["frames"] <= 0:
                raise ValueError("WAV has no audio frames")
            if info["expected_bytes"] and st.st_size < info["expected_bytes"]:
                raise ValueError(f"WAV truncated: {st.st_size} of {info['expected_bytes']} bytes")
            row.update({k: info[k] for k in ("duration", "samplerate", "channels")})
        except Exception as err:
            if now - st.st_mtime < grace:
                continue  # probably still being written by a non-atomic recorder: retry next poll
            row["error"] = f"{type(err).__name__}: {err}"
        rows.append(row)
        total += 1
        if len(rows) >= 2000:
            store.upsert_meta(rows)
            rows = []
    store.upsert_meta(rows)
    return total


# ------------------------------------------------------------- tiers 1+2 --
def _f(v) -> float | None:
    v = float(v)
    return None if np.isnan(v) else v



class Processor:
    def __init__(self, cfg, store: Store):
        self.cfg, self.store = cfg, store
        self.model = self.scorer = None
        self._ref_sig: str | None = None
        self.perch_enabled = bool(cfg["perch"]["enabled"])
        self._emb_buf: list[tuple[str, np.ndarray, np.ndarray]] = []
        self._refiner = None  # refine.Refiner, while the scorer stays the same

    def _ensure_model(self):
        # Reference clips added or removed (e.g. to the species library) take effect without a restart.
        from chirpwatcher.song import reference_signature
        now = time.time()
        if self.scorer is not None and now - getattr(self, "_ref_checked", 0.0) > 60:
            self._ref_checked = now
            sig = reference_signature(self.cfg)
            if sig != self._ref_sig:
                print(f"[song] {self.cfg.bird + ': ' if self.cfg.bird else ''}reference songs changed: "
                      "re-reading them (re-score to apply them to earlier files)")
                self.scorer = None
                self._refiner = None
                self._ref_sig = sig
        if self.scorer is None and self.model is not None:
            from chirpwatcher.song import SongScorer
            self.scorer = SongScorer(self.cfg, self.model)
        if self.model is None:
            from chirpwatcher.perch import _SHARED, shared_model
            from chirpwatcher.song import SongScorer
            t0 = time.time()
            fresh = (self.cfg["perch"]["model"], self.cfg["resources"]["device"]) not in _SHARED
            self.model = shared_model(self.cfg["perch"]["model"], self.cfg["resources"]["device"], self.cfg["resources"].get("wsl"))
            if fresh:
                print(f"[perch] loaded {self.model.name} on {self.model.device} "
                      f"({len(self.model.labels)} labels) in {time.time() - t0:.1f}s")
            self._ref_sig = reference_signature(self.cfg)
            self._ref_checked = time.time()
            self.scorer = SongScorer(self.cfg, self.model)
            who = f"{self.cfg.bird}: " if self.cfg.bird else ""
            print(f"[perch] {who}scoring={self.scorer.method} threshold={self.scorer.threshold}")

    def run(self, limit: int | None = None, progress: bool = True,
            should_stop=None, on_file=None) -> dict:
        """Process pending files. ``should_stop()`` is checked between files;
        ``on_file(i, n, path)`` is called before each file (for status displays)."""
        todo = self.store.pending(self.perch_enabled, limit)
        stats = {"files": 0, "t1": 0, "t2": 0, "skipped": 0, "errors": 0, "windows": 0, "seconds": 0.0}
        if not todo:
            self._refine_rest(should_stop, progress)
            return stats
        if self.perch_enabled:
            if self.model is None and on_file:
                on_file(-1, len(todo), "loading Perch model")
            self._ensure_model()
        t_start = time.time()
        queue: list[dict] = []  # files waiting for a Perch batch
        n_queued_windows = 0
        bs = int(self.cfg["perch"]["batch_size"])

        gate = float(self.cfg["tier1"]["gate_min_sound_sec"])

        def prep(item):
            """Read + tier 1 (+ Perch windows): runs in worker threads, ahead of the Perch batches."""
            path, t1_done, t2_done, source = item
            try:
                x, sr = audio.load_mono(path, self.cfg["perch"]["channel"])
                t1 = features.compute(x, sr, self.cfg["tier1"])
                wins = starts = x32 = None
                if self.perch_enabled and not t2_done and t1.sound_sec >= gate:
                    from chirpwatcher.perch import SAMPLE_RATE, frame
                    x32 = audio.resample(x, sr, SAMPLE_RATE).astype(np.float32)
                    wins, starts = frame(x32, self.cfg["perch"]["window_seconds"], self.cfg["perch"]["hop_seconds"])
                return t1, wins, starts, x32, None
            except Exception as err:
                return None, None, None, None, err

        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        workers = max(1, int(self.cfg["resources"].get("prep_threads", 4)))
        pool = ThreadPoolExecutor(workers, thread_name_prefix="prep")
        ahead: deque = deque()
        nxt = 0
        try:
            for i, (path, t1_done, t2_done, source) in enumerate(todo):
                while nxt < len(todo) and len(ahead) < workers * 3:
                    ahead.append(pool.submit(prep, todo[nxt]))
                    nxt += 1
                if should_stop and should_stop():
                    break
                if on_file:
                    on_file(i, len(todo), path)
                t1, wins, starts, x32, err = ahead.popleft().result()
                try:
                    if err is not None:
                        raise err
                    if not t1_done:
                        self.store.save_t1(path, t1.as_row())
                        stats["t1"] += 1
                    if self.perch_enabled and not t2_done:
                        if wins is None:
                            self.store.save_t2(path, {"t2_skipped": 1, "t2_model": None, "n_windows": 0,
                                                      "song_score_max": 0.0, "song_windows": 0,
                                                      "song_sec": 0.0, "is_song": 0,
                                                      "vocal_score_max": 0.0, "vocal_windows": 0}, [], [])
                            stats["skipped"] += 1
                        else:
                            queue.append({"path": path, "source": source, "t1": t1, "wins": wins, "starts": starts,
                                          "x32": x32})
                            n_queued_windows += len(wins)
                            if n_queued_windows >= bs * 4:
                                stats["t2"] += self._flush(queue, stats)
                                queue, n_queued_windows = [], 0
                except Exception as err:
                    self.store.set_error(path, f"{type(err).__name__}: {err}")
                    stats["errors"] += 1
                stats["files"] += 1
                if (i + 1) % 100 == 0:
                    # Embeddings first, then the database: a crash never leaves scored files without them.
                    self._write_embeddings()
                    self.store.commit()
                    if progress:
                        rate = (i + 1) / (time.time() - t_start)
                        print(f"  {i + 1}/{len(todo)} files  ({rate:.1f} files/s)", flush=True)
        finally:
            for f in ahead:
                f.cancel()
            pool.shutdown(wait=True, cancel_futures=True)

        if queue:
            stats["t2"] += self._flush(queue, stats)
        self._write_embeddings()
        self.store.commit()
        from chirpwatcher import joins
        joins.link(self.cfg, self.store)  # bouts running into the next recording (back to back)
        self._refine_rest(should_stop, progress)
        stats["seconds"] = time.time() - t_start
        return stats

    # ---- bout edges (refine.py) -----------------------------------------------------------
    def _refiner_ready(self):
        """The Refiner, when its thresholds are known (calibrated, or fixed in the settings)."""
        from chirpwatcher import refine
        if not refine.enabled(self.cfg) or self.scorer is None:
            return None
        if self._refiner is None:
            self._refiner = refine.Refiner(self.cfg, self.store, self.model, self.scorer)
        return self._refiner if self._refiner.ready() else None

    REFINE_PER_RUN = 300  # song files refined after a run (the rest in later runs: new files first)

    def _refine_rest(self, should_stop=None, progress: bool = True):
        """Refine song files whose bouts are first-pass only or from other settings: a new bird
        once it can be calibrated, older results after an update or a change of settings."""
        from chirpwatcher import refine
        if not refine.enabled(self.cfg):
            return
        if self.model is None:
            # Perch is loaded only for song files never refined; files refined with older settings
            # are caught up the next time Perch is loaded anyway (new recordings, `chirpwatcher bouts`).
            if not self.store.con.execute("SELECT 1 FROM files WHERE t2_done = 1 AND COALESCE(is_song, 0) = 1 "
                                          "AND error IS NULL AND refined IS NULL LIMIT 1").fetchone():
                return
            self._ensure_model()
        ref = refine.Refiner(self.cfg, self.store, self.model, self.scorer)
        if not ref.ready():
            return  # not enough data to calibrate yet, and no thresholds in the settings
        key = ref.cal["key"]
        if not refine.outdated(self.store, key, limit=1):
            return
        r = refine.catch_up(self.cfg, self.store, self.model, self.scorer, should_stop, progress,
                            max_files=self.REFINE_PER_RUN, refiner=ref)
        if r["files"]:
            self._refiner = ref
            who = f"{self.cfg.bird}: " if self.cfg.bird else ""
            print(f"[refine] {who}{r['files']:,} song files: {r['bouts']:,} bouts, {r['perch']:,} Perch inputs, "
                  f"{r['seconds']:.0f}s" + (f" ({r['left']:,} files left for the next runs)" if r["left"] else ""))

    def _flush(self, queue: list[dict], stats: dict) -> int:
        allw = np.concatenate([q["wins"] for q in queue])
        bs = int(self.cfg["perch"]["batch_size"])
        embs, logits = [], []
        for s in range(0, len(allw), bs):
            e, l = self.model.infer(allw[s:s + bs])
            embs.append(e)
            logits.append(l)
        emb = np.concatenate(embs)
        lg = np.concatenate(logits)
        sources = [q["source"] for q in queue for _ in range(len(q["wins"]))]
        scores = self.scorer.score(emb, lg, sources)
        vocal = self.scorer.species_score(lg)
        stats["windows"] += len(allw)

        thr = self.scorer.threshold
        vthr = float(self.cfg["song"]["vocal_threshold"])
        win_s = float(self.cfg["perch"]["window_seconds"])
        k = 0
        results = []
        for q in queue:
            n = len(q["wins"])
            sc, vc = scores[k:k + n], vocal[k:k + n]
            rows = []
            for j, (start, s, v) in enumerate(zip(q["starts"], sc, vc)):
                snd = features.sound_seconds_in(q["t1"], float(start), float(start) + win_s)
                rows.append((j, float(start), _f(s), snd, _f(v)))
            scored = not np.all(np.isnan(sc))
            # Song time = sound inside song windows (overlapping windows counted once), and bouts.
            song_sec, bouts = 0.0, None
            if scored:
                song_sec, bouts = features.song_bouts(
                    q["t1"], [r[1] for r in rows], [r[2] for r in rows], thr, win_s,
                    float(self.cfg["song"]["bout_gap_seconds"]), float(self.cfg["song"]["bout_min_seconds"]))
            n_song = int(np.nansum(sc >= thr)) if scored else None
            results.append((q, bouts))
            self.store.save_t2(q["path"], {
                "t2_skipped": 0, "t2_model": self.scorer.tag, "n_windows": n,
                "song_score_max": float(np.nanmax(sc)) if scored else None,
                "song_windows": n_song,
                "song_sec": song_sec if scored else None,
                "is_song": int(n_song > 0) if scored else None,
                "vocal_score_max": _f(np.nanmax(vc)) if not np.all(np.isnan(vc)) else None,
                "vocal_windows": int(np.nansum(vc >= vthr)),
            }, rows, bouts)
            if self.cfg["perch"]["store_embeddings"]:
                self._emb_buf.append((q["path"], q["starts"], emb[k:k + n].astype(np.float16)))
            k += n
        # Bout edges by what the sound is, while the audio is still here (refine.py). Until the bird
        # can be calibrated the first-pass bouts stay, and _refine_rest refines them later.
        ref = self._refiner_ready()
        song = [(q, b) for q, b in results if b]
        if ref is not None and song:
            files = [{"path": q["path"], "source": q["source"], "t1": q["t1"], "x32": q["x32"], "bouts": b} for q, b in song]
            for path, b in ref.refine(files).items():
                self.store.save_bouts(path, b, refined=ref.cal["key"])
        for q in queue:
            q["x32"] = None
        if sum(len(b[1]) for b in self._emb_buf) >= 5000:
            self._write_embeddings()
        return len(queue)

    def _write_embeddings(self):
        if not self._emb_buf:
            return
        from chirpwatcher.embstore import open_embeddings
        with open_embeddings(self.cfg.output_dir) as db:
            db.put(self._emb_buf, self.scorer.tag)
        self._emb_buf = []
