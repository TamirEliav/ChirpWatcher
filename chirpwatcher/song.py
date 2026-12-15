"""Song scoring on top of Perch outputs.

reference : cosine similarity to the bird's own song (recommended). Needs only a
            folder of that bird's song recordings, no negative labels. The
            reference windows are "purified": windows that look least like the
            rest (calls, silence between motifs) are dropped iteratively, so the
            centroid represents song rather than everything in the files.
trained   : logistic regression on Perch embeddings, trained with
            ``chirpwatcher train`` from folders of labelled clips.
species   : like reference, but from the species' song library
            (<station output>/species_songs/<species>/): used for birds without
            their own reference, before falling back to zero_shot.
zero_shot : sigmoid of Perch's own species logit (e.g. 'Taeniopygia guttata').
            This detects *any* sound of the species (calls too), so it is kept
            as a separate "vocal activity" score rather than a song score.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

# reference: on zebra finch 24250 (101 dph), windows at 0.44-0.50 were mostly calls and
# windows from ~0.50 up contained song; tune per bird with `chirpwatcher rethreshold`.
# Another bird's song of the same species matches less closely than the bird's own: lower default.
DEFAULT_THRESHOLDS = {"reference": 0.5, "species": 0.4, "trained": 0.5, "zero_shot": 0.5}

SPECIES_README = """Song library for {species}
==========================={line}
Song examples of this species (WAV/FLAC clips, or folders/archives of them), shared by every
bird of the species. A bird without its own song reference is scored against these songs
(instead of Perch's species score, which also fires on calls). Starter clips for a new bird
are seeded from them too.

Add clips with ChirpWatcher (bird > Song reference > Choose clips... > Add checked to the
species library), or copy files here. Then re-score the birds that use it.
"""


def default_threshold(model_tags: str) -> float:
    """The method default for scores written with these model tags (files.t2_model)."""
    if re.search(r"\+ref(?!:species)", model_tags):
        return DEFAULT_THRESHOLDS["reference"]
    if "+ref:species" in model_tags:
        return DEFAULT_THRESHOLDS["species"]
    return DEFAULT_THRESHOLDS["trained" if "+head" in model_tags else "zero_shot"]


def species_folder(cfg) -> Path | None:
    """This bird's species song library: <species_dir>/<species name>."""
    labels = list(cfg["perch"].get("target_labels") or [])
    if not labels:
        return None
    from chirpwatcher.station import species_name
    name = species_name(labels)
    name = name if isinstance(name, str) else "+".join(name)
    base = cfg["song"]["reference"].get("species_dir") or cfg.output_dir / "species_songs"
    return Path(base) / (re.sub(r'[<>:"/\\|?*]+', "_", name).strip(" .") or "species")


def ensure_species_folder(cfg) -> Path | None:
    """Create the (empty) species library with a README, if it is not there yet."""
    f = species_folder(cfg)
    if f is None:
        return None
    from chirpwatcher import guard
    guard.refuse(f, cfg, "make the species song library in")
    try:
        f.mkdir(parents=True, exist_ok=True)
        rd = f / "README.txt"
        if not rd.exists():
            rd.write_text(SPECIES_README.format(species=f.name, line="=" * len(f.name)), encoding="utf-8")
    except OSError:
        pass
    return f


def species_files(cfg) -> list[Path]:
    f = species_folder(cfg)
    if f is None or not cfg["song"]["reference"].get("use_species", True) or not f.is_dir():
        return []
    return _audio_files([str(f)])


def reference_signature(cfg) -> str:
    """Changes when the files of any reference this bird can use change (to rebuild the scorer)."""
    from chirpwatcher import archives
    ref = cfg["song"]["reference"]
    folders = [str(x) for x in _as_list(ref.get("default") or [])]
    for v in (ref.get("by_source") or {}).values():
        folders += [str(x) for x in _as_list(v)]
    files = [f for f in _audio_files([f for f in folders if Path(f).exists()])] + species_files(cfg)
    return hashlib.sha1(json.dumps([(str(f), *archives.stat(f)) for f in files]).encode()).hexdigest()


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
        if not p.exists() and archives.split(p) is None:
            continue
        if p.is_file() and not archives.is_archive(p):
            out.append(p)
        else:  # a folder, an archive, or a folder inside an archive
            out += sorted(Path(v) for v, _, _ in archives.walk(p, (".wav", ".flac")))
    return out


def reference_centroid(cfg, model, folders: list[str]) -> tuple[np.ndarray, int]:
    """Embed the reference recordings (cached on disk) and return their centroid. Each clip's
    embeddings are also kept next to it (refclips): a clip added later is the only one embedded."""
    from chirpwatcher import refclips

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
        try:  # clips embedded before they were kept one by one
            refclips.seed(cfg, model.name, files, emb)
        except Exception:  # noqa: BLE001 - only a cache
            pass
    else:
        per = refclips.file_embeddings(cfg, model, files)
        emb = np.concatenate([per[Path(f)] for f in files])
        from chirpwatcher import guard
        guard.refuse(cache, cfg)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, emb)
    return purified_centroid(emb, rcfg["purify_iterations"], rcfg["keep_fraction"]), len(files)


class SongScorer:
    def __init__(self, cfg, model):
        scfg = cfg["song"]
        method = scfg["method"]
        ref = scfg["reference"]
        own = bool(ref.get("default") or ref.get("by_source"))
        sp_files = species_files(cfg)
        has_ref = own or bool(sp_files)
        if method == "auto":
            method = "trained" if cfg.head_path.exists() else ("reference" if has_ref else "zero_shot")
        self.method = method
        self.species_only = method == "reference" and not own
        thr = scfg.get("threshold")
        self.threshold = float(thr if thr is not None
                               else DEFAULT_THRESHOLDS["species" if self.species_only else method])
        self.offset = float(scfg.get("zero_shot_logit_offset", 0.0))

        # The species score is always computed: it is the "vocal activity" score.
        self.species_idx = model.label_indices(cfg["perch"]["target_labels"])

        if method == "trained":
            import joblib
            self.head = joblib.load(cfg.head_path)
            self.tag = f"{model.name}+head:{cfg.head_path.name}"
        elif method == "reference":
            if not has_ref:
                raise SystemExit("[song] method=reference needs song.reference.default, song.reference.by_source "
                                 f"or song examples in the species library {species_folder(cfg)}")
            self.centroids: dict[str, np.ndarray] = {}
            for src, folders in (ref.get("by_source") or {}).items():
                self.centroids[str(src)], n = reference_centroid(cfg, model, _as_list(folders))
                print(f"[song] reference for {src}: {n} files")
            self.default_centroid = None
            if ref.get("default"):
                self.default_centroid, n = reference_centroid(cfg, model, _as_list(ref["default"]))
                print(f"[song] default reference: {n} files")
            elif sp_files:
                self.default_centroid, n = reference_centroid(cfg, model, [str(species_folder(cfg))])
                print(f"[song] species library reference: {n} files")
            self.tag = f"{model.name}+ref" + (":species" if self.species_only else "")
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
