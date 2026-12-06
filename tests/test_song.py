import numpy as np

from chirpwatcher.config import load_config
from chirpwatcher.song import SongScorer, purified_centroid


def _unit(v):
    return v / np.linalg.norm(v)


def test_purified_centroid_ignores_minority_cluster():
    rng = np.random.default_rng(0)
    song, call = _unit(rng.standard_normal(64)), _unit(rng.standard_normal(64))
    # 70% song windows, 30% call windows in the "song examples".
    emb = np.vstack([song + 0.1 * rng.standard_normal((70, 64)), call + 0.1 * rng.standard_normal((30, 64))])
    naive = _unit(emb.mean(0))
    pure = purified_centroid(emb)
    assert pure @ song > naive @ song
    assert pure @ call < naive @ call


class FakeModel:
    name = "fake"
    labels = ["Taeniopygia guttata", "other"]

    def label_indices(self, codes):
        return [self.labels.index(c) for c in codes if c in self.labels]


def test_reference_scores_per_source(monkeypatch, tmp_path):
    cfg = load_config(None)
    cfg["output_dir"] = str(tmp_path)
    cfg["song"]["reference"]["by_source"] = {"birdA": ["a"], "birdB": ["b"]}
    a, b = np.eye(4)[0], np.eye(4)[1]
    monkeypatch.setattr("chirpwatcher.song.reference_centroid",
                        lambda cfg, model, folders: ((a if folders == ["a"] else b).astype(np.float32), 3))
    s = SongScorer(cfg, FakeModel())
    assert s.method == "reference" and s.threshold == 0.5
    emb = np.stack([a, a, b]).astype(np.float32)
    logits = np.zeros((3, 2), np.float32)
    sc = s.score(emb, logits, ["birdA", "birdB", "birdC"])
    assert sc[0] > 0.99          # birdA window matches birdA's song
    assert abs(sc[1]) < 1e-6     # birdA-like window scored against birdB's song
    assert np.isnan(sc[2])       # no reference for birdC -> unscored
    assert np.allclose(s.species_score(logits), 0.5)
