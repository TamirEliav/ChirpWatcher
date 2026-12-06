"""Song scoring on top of Perch outputs.

zero_shot : sigmoid of the target species' logit (e.g. 'Taeniopygia guttata').
            No training needed, but it cannot tell song from calls by itself.
trained   : logistic regression on Perch embeddings, trained with
            ``chirpwatcher train`` from folders of labelled clips.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class SongScorer:
    def __init__(self, cfg, model):
        method = cfg["song"]["method"]
        head = cfg.head_path
        if method == "auto":
            method = "trained" if head.exists() else "zero_shot"
        self.method = method
        self.threshold = float(cfg["song"]["threshold"])
        self.offset = float(cfg["song"].get("zero_shot_logit_offset", 0.0))
        if method == "trained":
            import joblib
            self.head = joblib.load(head)
            self.tag = f"{model.name}+head:{Path(head).name}"
        else:
            self.idx = model.label_indices(cfg["perch"]["target_labels"])
            if not self.idx:
                raise SystemExit("[song] zero_shot needs perch.target_labels that exist in the model")
            self.tag = f"{model.name}+zs:{','.join(cfg['perch']['target_labels'])}"

    def score(self, emb: np.ndarray, logits: np.ndarray) -> np.ndarray:
        if self.method == "trained":
            return self.head.predict_proba(emb.astype(np.float32))[:, 1]
        return _sigmoid(logits[:, self.idx].max(axis=1) + self.offset)
