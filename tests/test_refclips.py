"""Reference clips: per-clip embeddings kept next to them, where they come from, placing them."""
import json

import numpy as np
import pytest
import soundfile as sf

from chirpwatcher import refclips
from chirpwatcher.config import load_config
from chirpwatcher.perch import SAMPLE_RATE, frame
from chirpwatcher.song import reference_centroid


class FakeModel:
    name = "perch_v2"

    def __init__(self):
        self.calls = 0

    def infer(self, wins):
        self.calls += 1
        e = np.zeros((len(wins), 4), np.float32)
        e[:, 0] = np.abs(wins).mean(1) * 100 + 1
        e[:, 1] = np.arange(len(wins))
        return e, None


def _cfg(tmp_path):
    cfg = load_config(None)
    cfg["output_dir"] = str(tmp_path / "out")
    return cfg


def _wav(p, seconds, sr=16000, amp=0.1):
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(p, (amp * np.ones(int(seconds * sr))).astype(np.float32), sr)
    return p


@pytest.mark.parametrize("seconds,sr", [(3.0, 16000), (5.0, 32000), (12.0, 16000), (16.5, 44100), (10.4, 48000)])
def test_window_starts_match_how_perch_cuts(tmp_path, seconds, sr):
    cfg = _cfg(tmp_path)
    f = _wav(tmp_path / "c.wav", seconds, sr)
    from chirpwatcher import audio
    x, r = audio.load_mono(f)
    _, starts = frame(audio.resample(x, r, SAMPLE_RATE), 5.0, 5.0)
    assert np.allclose(refclips.window_starts(cfg, f), starts)


def test_embeddings_are_kept_next_to_the_clips_and_only_new_ones_computed(tmp_path):
    cfg = _cfg(tmp_path)
    ref = tmp_path / "ref"
    a, b = _wav(ref / "a.wav", 12.0), _wav(ref / "b.wav", 3.0)
    m = FakeModel()
    c1, n = reference_centroid(cfg, m, [str(ref)])
    assert n == 2 and m.calls == 2 and (ref / refclips.EMB).exists()
    got = refclips.stored(cfg, [a, b])
    assert got[a].shape == (3, 4) and got[b].shape == (1, 4)

    _wav(ref / "c.wav", 4.0, amp=0.3)  # one new clip: only it is embedded
    reference_centroid(cfg, m, [str(ref)])
    assert m.calls == 3
    _wav(ref / "b.wav", 6.0)  # a changed clip is embedded again
    assert set(refclips.stored(cfg, [a, ref / "b.wav"])) == {a}


def test_an_older_cache_is_split_per_clip(tmp_path):
    cfg = _cfg(tmp_path)
    ref = tmp_path / "ref"
    a, b = _wav(ref / "a.wav", 12.0), _wav(ref / "b.wav", 3.0)
    emb = np.arange(16, dtype=np.float32).reshape(4, 4)
    assert refclips.seed(cfg, "perch_v2", [a, b], emb) == 2
    got = refclips.stored(cfg, [a, b])
    assert np.array_equal(got[a], emb[:3]) and np.array_equal(got[b], emb[3:])
    assert refclips.seed(cfg, "perch_v2", [a, b], emb) == 0
    assert refclips.seed(cfg, "perch_v2", [_wav(ref / "c.wav", 3.0)], emb) == 0  # counts do not add up: nothing


def test_a_folder_inside_recordings_keeps_its_embeddings_in_the_output(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["watch"]["roots"] = [str(tmp_path / "data")]
    f = _wav(tmp_path / "data" / "songs" / "a.wav", 3.0)
    refclips.put(cfg, {f: np.ones((1, 4))})
    assert not (f.parent / refclips.EMB).exists()
    assert list((tmp_path / "out" / "models" / "ref_embeddings").glob("*.npz"))
    assert np.array_equal(refclips.stored(cfg, [f])[f], np.ones((1, 4)))


def test_where_a_clip_comes_from(tmp_path):
    cfg = _cfg(tmp_path)
    ref = tmp_path / "ref"
    ref.mkdir()
    refclips.add_sources(cfg, ref, {"x.wav": {"recording": "D:/rec/r1.wav", "start": 12.5, "end": 14.0}})
    src = json.loads((ref / refclips.SOURCES).read_text())
    assert src["x.wav"]["start"] == 12.5
    stems = {"r1": "D:/rec/r1.wav", "r2": "D:/rec/r2.wav"}
    assert refclips.source_of(ref / "x.wav", src) == ("D:/rec/r1.wav", 12.5)
    assert refclips.source_of(ref / "r2__3.00-5.50s.wav", {}, stems) == ("D:/rec/r2.wav", 3.0)
    assert refclips.source_of(ref / "r9__3.00-5.50s.wav", {}, stems) is None
    assert refclips.source_of(ref / "my song.wav", {}, stems) is None


def test_place_lands_among_the_most_similar_windows():
    xy = np.array([[0, 0], [0, 1], [10, 10], [10, 11]], np.float32)
    E = np.array([[1, 0], [1, 0.1], [0, 1], [0.1, 1]], np.float32)
    p = refclips.place(xy, E, np.array([[1, 0.05], [0.05, 1]], np.float32), k=2)
    assert np.allclose(p[0], [0, 0.5], atol=0.1) and np.allclose(p[1], [10, 10.5], atol=0.1)
