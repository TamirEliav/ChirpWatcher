"""Bout map: one dot per song bout, Perch on bout-aligned inputs with the sound around masked."""
import numpy as np
import pytest
import soundfile as sf

from chirpwatcher import boutmap
from chirpwatcher.perch import SAMPLE_RATE


class SpectrumModel:
    """Stands in for Perch: an input's embedding is its band energies."""
    name = "perch_v2"

    def __init__(self):
        self.inputs = 0

    def infer(self, wins):
        self.inputs += len(wins)
        f = np.abs(np.fft.rfft(wins, axis=1))[:, :80000]  # 0-16 kHz, in 16 bands of 1 kHz
        return np.log1p(f.reshape(len(wins), 16, -1).sum(2)).astype(np.float32), None


def song_store(tmp_path, n=60):
    """_store_with_windows, with sound: songs a 3 kHz tone at 2-4 s, calls a noise burst at 2-3 s,
    a loud click at 6 s in every recording (next to the bout: must not count)."""
    from test_embedmap import _store_with_windows
    cfg, store = _store_with_windows(tmp_path, n)
    rng = np.random.default_rng(1)
    sr = 16000
    t = np.arange(10 * sr) / sr
    rows = []
    for i in range(n):
        song = bool(i % 2)
        p = tmp_path / f"{'song' if song else 'call'}_{i:02d}.wav"
        x = 0.002 * rng.standard_normal(t.size)
        if song:
            x[2 * sr:4 * sr] += 0.3 * np.sin(2 * np.pi * 3000 * t[2 * sr:4 * sr])
        else:
            x[2 * sr:3 * sr] += 0.3 * rng.standard_normal(sr)
        x[6 * sr:6 * sr + 800] += 0.8 * rng.standard_normal(800)
        sf.write(p, x.astype(np.float32), sr)
        rows.append((str(p), 0, 2.0, 4.0 if song else 3.0, 0.9 if song else 0.2))
    store.con.executemany("INSERT INTO bouts (path, idx, onset, offset, score) VALUES (?,?,?,?,?)", rows)
    store.commit()
    return cfg, store


def test_inputs_start_at_the_bout_and_mask_the_rest():
    assert boutmap.window_starts(2.0, 4.0) == [pytest.approx(1.9)]
    assert boutmap.window_starts(2.0, 14.0) == [pytest.approx(1.9), pytest.approx(6.9), pytest.approx(9.1)]
    assert boutmap.window_starts(2.0, 11.5) == [pytest.approx(1.9), pytest.approx(6.6)]  # the last one ends with the bout
    assert boutmap.window_starts(2.0, 7.7) == [pytest.approx(1.9)]  # under 1 s left over: no input of its own
    sr = SAMPLE_RATE
    x = np.arange(20 * sr, dtype=np.float32)
    filler = np.full(5 * sr, -1.0, np.float32)
    w = boutmap.bout_inputs(x, sr, 2.0, 4.0, filler)
    assert w.shape == (1, 5 * sr)
    assert (w[0, :int(0.1 * sr)] == -1).all() and (w[0, int(2.2 * sr):] == -1).all()  # before and after: background
    mid = int(1.1 * sr)
    assert w[0, mid] == x[int(3.0 * sr)]  # the bout itself, from its onset 0.1 s into the input


def test_build_load_and_only_new_bouts_embedded(tmp_path):
    cfg, store = song_store(tmp_path)
    model = SpectrumModel()
    meta = boutmap.build(cfg, store, model, progress=lambda *_: None)
    assert meta["n_points"] == 60 and model.inputs == 60 and boutmap.cache_path(cfg).exists()
    m = boutmap.load(cfg, store)
    assert len(m) == 60 and {"path", "start", "end", "x", "y", "cluster", "score", "time"} <= set(m.columns)
    assert ((m["end"] - m["start"]).round(1).isin([1.0, 2.0])).all()
    # songs and calls apart, though every recording has the same loud click next to its bout
    xy, song = m[["x", "y"]].to_numpy(), (m["score"] > 0.5).to_numpy()
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    near = np.argsort(d, axis=1)[:, 1:6]
    assert (song[near] == song[:, None]).mean() > 0.95

    model2 = SpectrumModel()
    boutmap.build(cfg, store, model2, progress=lambda *_: None)
    assert model2.inputs == 0  # all cached
    ok, E = boutmap.embeddings_of(cfg, m)
    assert ok.all() and E.shape == (60, 16)

    # a bout re-cut since the map was built drops out of it
    p0 = m["path"].iloc[0]
    store.con.execute("UPDATE bouts SET offset = offset + 0.5 WHERE path = ?", (p0,))
    store.commit()
    assert len(boutmap.load(cfg, store)) == 59
    store.close()


def test_too_few_bouts(tmp_path):
    cfg, store = song_store(tmp_path, 10)
    assert boutmap.build(cfg, store, SpectrumModel(), progress=lambda *_: None) is None
    store.close()


def test_the_report_shows_the_bout_map(tmp_path):
    from chirpwatcher.report import write_reports
    cfg, store = song_store(tmp_path)
    out = write_reports(cfg, store)
    assert 'id="bout-map"' not in (out / "index.html").read_text(encoding="utf-8")  # none built: no section
    boutmap.build(cfg, store, SpectrumModel(), progress=lambda *_: None)
    page = (write_reports(cfg, store) / "index.html").read_text(encoding="utf-8")
    assert '<section class="cwsec" id="bout-map">' in page and "60 song bouts of 60" in page
    assert page.index('id="map"') < page.index('id="bout-map"')
    assert page.count('class="refbar cwmapday" id="cwboutday" data-sizes="8,4"') == 1  # its day slider
    store.close()
