"""Tier 2: Google Perch embeddings + species logits.

The model is the official Perch 2.0 TensorFlow SavedModel from Kaggle
(``google/bird-vocalization-classifier``), downloaded once by ``kagglehub`` and
cached under ``~/.cache/kagglehub``. Input: mono float32, 32 kHz, 5 s windows.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

SAMPLE_RATE = 32000
KAGGLE_HANDLES = {
    "perch_v2": "google/bird-vocalization-classifier/tensorFlow2/perch_v2",
    "perch_v2_cpu": "google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu",
}


def _resolve_model_dir(name: str) -> Path:
    if os.path.isdir(name):
        return Path(name)
    if name not in KAGGLE_HANDLES:
        raise ValueError(f"unknown perch.model {name!r}; use one of {list(KAGGLE_HANDLES)} or a folder path")
    import kagglehub
    return Path(kagglehub.model_download(KAGGLE_HANDLES[name]))


def _read_labels(model_dir: Path, n_classes: int) -> list[str]:
    """Class names (Perch 2.0: scientific names, e.g. 'Taeniopygia guttata')."""
    for cand in ("assets/labels.csv", "assets/label.csv", "labels.csv"):
        p = model_dir / cand
        if p.exists():
            with open(p, newline="", encoding="utf-8") as f:
                rows = [r[0] for r in csv.reader(f) if r]
            if len(rows) == n_classes + 1:  # first row is a header (e.g. 'inat2024_fsd50k')
                rows = rows[1:]
            if len(rows) != n_classes:
                print(f"[perch] warning: {len(rows)} labels for {n_classes} outputs in {p}")
            return rows
    return []


_SHARED: dict[tuple[str, str], "PerchModel"] = {}


def shared_model(name: str = "perch_v2", device: str = "auto") -> "PerchModel":
    """One loaded model per process: every bird of a station uses the same instance."""
    key = (name, device)
    if key not in _SHARED:
        _SHARED[key] = PerchModel(name, device)
    return _SHARED[key]


class PerchModel:
    def __init__(self, name: str = "perch_v2", device: str = "auto"):
        import tensorflow as tf

        self.tf = tf
        gpus = tf.config.list_physical_devices("GPU")
        if device == "gpu" and not gpus:
            print("[perch] device=gpu requested but TensorFlow sees no GPU "
                  "(native Windows TensorFlow is CPU-only); using CPU.")
        self.device = "/GPU:0" if gpus and device in ("auto", "gpu") else "/CPU:0"
        if name == "perch_v2" and self.device == "/CPU:0":
            name = "perch_v2_cpu"  # the CPU export avoids GPU-only XLA ops

        self.model_dir = _resolve_model_dir(name)
        self.name = name
        self._model = tf.saved_model.load(str(self.model_dir))
        self._fn = self._model.signatures["serving_default"]
        self.labels = _read_labels(self.model_dir, int(self._fn.structured_outputs["label"].shape[-1]))
        self.window = int(5 * SAMPLE_RATE)

    def label_indices(self, codes: list[str]) -> list[int]:
        idx = [self.labels.index(c) for c in codes if c in self.labels]
        missing = [c for c in codes if c not in self.labels]
        if missing:
            print(f"[perch] warning: labels not in model: {missing}")
        return idx

    def infer(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """batch: (n, 160000) float32 -> (embeddings (n, D), logits (n, C))."""
        tf = self.tf
        with tf.device(self.device):
            out = self._fn(inputs=tf.constant(batch, dtype=tf.float32))
        emb = out["embedding"].numpy()
        logits = out["label"].numpy()
        return emb, logits


def frame(x32: np.ndarray, window_s: float, hop_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Cut 32 kHz audio into fixed windows. Short files are zero-padded; a
    trailing remainder longer than 1 s gets an end-aligned window.
    Returns (windows (n, W), start_seconds (n,))."""
    W, H = int(window_s * SAMPLE_RATE), int(hop_s * SAMPLE_RATE)
    n = x32.size
    if n <= W:
        out = np.zeros((1, W), np.float32)
        out[0, :n] = x32
        return out, np.zeros(1, np.float32)
    starts = list(range(0, n - W + 1, H))
    if n - (starts[-1] + W) > SAMPLE_RATE:
        starts.append(n - W)
    out = np.stack([x32[s:s + W] for s in starts]).astype(np.float32)
    return out, np.asarray(starts, np.float32) / SAMPLE_RATE
