"""Starter reference: pick a bird's own most song-like clips, for a human to review.

For a bird whose songs you do not have yet. From the windows already analysed:

1. Seed: the windows with the most bird sound (zero-shot species score x seconds of
   sound in the window), or the windows most like example recordings you give
   (`like`). For zebra and Bengalese finches the densest vocal windows are mostly
   song; for species whose zero-shot score is high on everything (nightingales)
   pass `like` with one or two song examples.
2. Average the seed embeddings, keeping the most typical half (as the reference
   scorer does), and rank every window of the bird by similarity to that average.
3. Write the top clips (one per recording, 5 s each, similarity >= 0.5) to a folder.

Nothing is used for scoring until you listen to the clips, delete the ones that
are not song, and point `song.reference.by_source` at the folder. This works
well for birds with a stereotyped adult song; it does not for juveniles (no
stable song yet) or for birds with a large repertoire (nightingales), where it
tends to lock onto the commonest call.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from chirpwatcher import audio
from chirpwatcher.rescore import load_embeddings
from chirpwatcher.song import _unit, purified_centroid

README = """Starter reference clips for {source}
=====================================
Picked automatically by `chirpwatcher starter-reference` from this bird's own
recordings: the 5 s windows most similar to its densest vocal activity{like}.
File names start with that similarity (higher = more typical).

Easiest: ChirpWatcher GUI > this bird > Song reference > "2. Choose clips...": every clip
with its spectrogram, click to play, untick the ones that are not song, save.

By hand:
1. Listen to the clips (or look at their spectrograms).
2. Delete every clip that is not this bird's song (calls, noise, other birds).
   Keep at least ~10 good ones.
3. {step3}
4. Run "Re-score song from stored embeddings" (chirpwatcher rescore{bird_arg}).
"""
STEP3_CONFIG = """In the config set:
     song:
       reference:
         by_source:
           "{source}": ["{folder}"]"""
STEP3_STATION = """Command line: chirpwatcher edit-bird {bird} --reference "{folder}"
"""


def window_embeddings(output_dir: Path, w: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Stored embeddings for the rows of `w` (path, start). Returns (found mask, unit embeddings)."""
    emb = load_embeddings(output_dir)
    out = np.zeros((len(w), 0), np.float32)
    ok = np.zeros(len(w), bool)
    rows: list[np.ndarray] = []
    for i, (p, st) in enumerate(zip(w["path"].to_numpy(), w["start"].to_numpy())):
        hit = emb.get(p)
        if hit is None:
            continue
        j = np.flatnonzero(np.abs(hit[0].astype(np.float64) - float(st)) < 1e-3)
        if j.size:
            ok[i] = True
            rows.append(hit[1][j[0]])
    if rows:
        out = _unit(np.asarray(rows, np.float32))
    return ok, out


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name) or "bird"


def starter_reference(cfg, store, source: str | None = None, n_clips: int = 40, n_seed: int = 200,
                      like: list[str] | None = None, replace: bool = False,
                      min_similarity: float = 0.5) -> list[dict]:
    w = pd.read_sql_query(
        "SELECT w.path, w.start, w.vocal, w.sound_sec, f.source FROM windows w JOIN files f USING(path)",
        store.con)
    if source is not None:
        w = w[w["source"] == source]
    if w.empty:
        raise SystemExit("No analysed windows" + (f" for {source!r}" if source else "") + "; run scan first.")

    if not like:  # seed from the species library when it has songs
        from chirpwatcher.song import species_files, species_folder
        if species_files(cfg):
            like = [str(species_folder(cfg))]
            print(f"[starter] seeding from the species library {like[0]}")
    like_centroid = None
    if like:
        from chirpwatcher.perch import shared_model
        from chirpwatcher.song import reference_centroid
        model = shared_model(cfg["perch"]["model"], cfg["resources"]["device"], cfg["resources"].get("wsl"))
        like_centroid, n = reference_centroid(cfg, model, like)
        if n == 0:
            raise SystemExit(f"No audio files found in {like}")

    win_s = float(cfg["perch"]["window_seconds"])
    results = []
    for src, g in w.groupby("source"):
        g = g.reset_index(drop=True)
        ok, E = window_embeddings(cfg.output_dir, g)
        g = g[ok].reset_index(drop=True)
        if len(g) < 20:
            results.append({"source": src, "skipped": f"only {len(g)} windows with stored embeddings"})
            continue
        if like_centroid is not None:
            seed = E @ _unit(like_centroid)
            # Seed only from windows that really resemble the examples: a bird that sang
            # little would otherwise have its seed filled up with its commonest call.
            n = int(np.clip((seed >= min_similarity).sum(), 5, n_seed))
        else:
            vocal = g["vocal"].fillna(1.0).to_numpy()
            seed = vocal * np.clip(g["sound_sec"].fillna(0).to_numpy() / (win_s / 2), 0, 1)
            n = min(n_seed, max(10, len(g) // 4))
        top = np.argsort(-seed)[:n]
        c = _unit(purified_centroid(E[top], cfg["song"]["reference"]["purify_iterations"],
                                    cfg["song"]["reference"]["keep_fraction"]))
        g["sim"] = E @ c
        picks = g.sort_values("sim", ascending=False).drop_duplicates("path").head(n_clips)
        picks = picks[picks["sim"] >= min_similarity]
        if picks.empty:
            results.append({"source": src, "skipped": "no window is similar enough to the seed"})
            continue

        folder = cfg.output_dir / "starter_reference" / _safe(str(src))
        from chirpwatcher import guard
        guard.refuse(folder, cfg, "write starter clips in")
        if folder.exists() and any(folder.iterdir()):
            if not replace:
                results.append({"source": src, "skipped": f"{folder} is not empty (use --replace)"})
                continue
            for f in folder.glob("*.wav"):
                f.unlink()
        folder.mkdir(parents=True, exist_ok=True)
        for r in picks.itertuples():
            sr = audio.info(r.path)["samplerate"]
            a = int(round(r.start * sr))
            x, sr = audio.read(r.path, start=a, stop=a + int(win_s * sr), always_2d=True)
            sf.write(folder / f"{r.sim:.3f}__{Path(r.path).stem}__{r.start:.0f}s.wav", x, sr)
        bird = getattr(cfg, "bird", None)
        step3 = (STEP3_STATION if bird else STEP3_CONFIG).format(source=src, folder=folder.as_posix(), bird=bird)
        (folder / "README.txt").write_text(README.format(
            source=src, step3=step3, bird_arg=f" --bird {bird}" if bird else "",
            like=f" and to your examples ({', '.join(like)})" if like else ""), encoding="utf-8")
        results.append({"source": src, "folder": folder, "clips": len(picks), "windows": len(g),
                        "sim_range": (float(picks["sim"].min()), float(picks["sim"].max()))})
    return results
