"""Song scoring on top of Perch outputs.

reference : cosine similarity to the bird's own song (recommended). Needs only a
            folder of that bird's song recordings, no negative labels. The
            reference windows are "purified": windows that look least like the
            rest (calls, silence between motifs) are dropped iteratively, so the
            centroid represents song rather than everything in the files.
trained   : logistic regression on Perch embeddings, trained with
            ``chirpwatcher train`` from folders of labelled clips.
zero_shot : sigmoid of Perch's own species logit (e.g. 'Taeniopygia guttata').
            This detects *any* sound of the species (calls too), so it is kept
            as a separate "vocal activity" score rather than a song score.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

# reference: on zebra finch 24250 (101 dph), windows at 0.44-0.50 were mostly calls and
# windows from ~0.50 up contained song; tune per bird with `chirpwatcher rethreshold`.
DEFAULT_THRESHOLDS = {"reference": 0.5, "trained": 0.5, "zero_shot": 0.5}


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _unit(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def purified_centroid(emb: np.ndarray, iterations: int = 3, keep_fraction: float = 0.5) -> np.ndarray:
    e = _unit(emb)
    c = _unit(e.mean(0))
    for _ in range(int(iterations)):
        s = e @ c
        keep = e[s >= np.quantile(s, 1 - keep_fraction)]
        c = _unit(keep.mean(0))
    return c


def _audio_files(folders: list[str]) -> list[Path]:
    out: list[Path] = []
    for f in folders:
        from chirpwatcher import archives
        p = Path(f)
        if p.is_file() and not archives.is_archive(p):
            out.append(p)
        else:  # a folder, an archive, or a folder inside an archive
            out += sorted(Path(v) for v, _, _ in archives.walk(p, (".wav", ".flac")))
    return out


def reference_centroid(cfg, model, folders: list[str]) -> tuple[np.ndarray, int]:
    """Embed the reference recordings (cached on disk) and return their centroid."""
    from chirpwatcher import audio
    from chirpwatcher.perch import SAMPLE_RATE, frame

    files = _audio_files(folders)
    if not files:
        raise SystemExit(f"[song] no reference audio found in {folders}")
    rcfg = cfg["song"]["reference"]
    from chirpwatcher import archives
    key = hashlib.sha1(json.dumps([model.name] + [(str(f), *archives.stat(f)) for f in files])
                       .encode()).hexdigest()[:16]
    cache = cfg.output_dir / "models" / f"reference_{key}.npy"
    if cache.exists():
        emb = np.load(cache)
    else:
        embs = []
        for f in files:
            x, sr = audio.load_mono(f, cfg["perch"]["channel"])
            wins, _ = frame(audio.resample(x, sr, SAMPLE_RATE), cfg["perch"]["window_seconds"],
                            cfg["perch"]["window_seconds"])
            embs.append(model.infer(wins)[0])
        emb = np.concatenate(embs)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, emb)
    return purified_centroid(emb, rcfg["purify_iterations"], rcfg["keep_fraction"]), len(files)


class SongScorer:
    def __init__(self, cfg, model):
        scfg = cfg["song"]
        method = scfg["method"]
        ref = scfg["reference"]
        has_ref = bool(ref.get("default") or ref.get("by_source"))
        if method == "auto":
            method = "trained" if cfg.head_path.exists() else ("reference" if has_ref else "zero_shot")
        self.method = method
        thr = scfg.get("threshold")
        self.threshold = float(thr if thr is not None else DEFAULT_THRESHOLDS[method])
        self.offset = float(scfg.get("zero_shot_logit_offset", 0.0))

        # The species score is always computed: it is the "vocal activity" score.
        self.species_idx = model.label_indices(cfg["perch"]["target_labels"])

        if method == "trained":
            import joblib
            self.head = joblib.load(cfg.head_path)
            self.tag = f"{model.name}+head:{cfg.head_path.name}"
        elif method == "reference":
            if not has_ref:
                raise SystemExit("[song] method=reference needs song.reference.default or song.reference.by_source")
            self.centroids: dict[str, np.ndarray] = {}
            for src, folders in (ref.get("by_source") or {}).items():
                self.centroids[str(src)], n = reference_centroid(cfg, model, _as_list(folders))
                print(f"[song] reference for {src}: {n} files")
            self.default_centroid = None
            if ref.get("default"):
                self.default_centroid, n = reference_centroid(cfg, model, _as_list(ref["default"]))
                print(f"[song] default reference: {n} files")
            self.tag = f"{model.name}+ref"
        else:
            if not self.species_idx:
                raise SystemExit("[song] zero_shot needs perch.target_labels that exist in the model")
            self.tag = f"{model.name}+zs:{','.join(cfg['perch']['target_labels'])}"

    def species_score(self, logits: np.ndarray) -> np.ndarray:
        if not self.species_idx:
            return np.full(len(logits), np.nan, np.float32)
        return _sigmoid(logits[:, self.species_idx].max(axis=1) + self.offset)

    def score(self, emb: np.ndarray, logits: np.ndarray, sources: list[str]) -> np.ndarray:
        if self.method == "trained":
            return self.head.predict_proba(emb.astype(np.float32))[:, 1]
        if self.method == "reference":
            e = _unit(emb)
            out = np.full(len(e), np.nan, np.float32)
            for src in set(sources):
                c = self.centroids.get(str(src), self.default_centroid)
                if c is None:
                    continue  # no reference for this bird: leave unscored
                sel = np.array([s == src for s in sources])
                out[sel] = e[sel] @ c
            return out
        return self.species_score(logits)


def _as_list(v) -> list[str]:
    return [v] if isinstance(v, str) else list(v)
