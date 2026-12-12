"""Bout edges set by what the sound is (refine.py), with a stand-in for Perch."""
import numpy as np
import yaml

from chirpwatcher import features, refine
from chirpwatcher.config import load_config
from chirpwatcher.db import Store

SR = 32000
THR, LO = 0.5, 0.3


def _walk(evs, scores, bouts, lo=LO, gap=0.5, min_len=0.3, split=False):
    """Run the walk to the end, 'scoring' from a fixed list; returns (bouts, events scored)."""
    known, asked = {}, []
    while True:
        need, res = refine.walk(evs, bouts, known.get, THR, lo, gap, min_len, split)
        if not need:
            return res, asked
        for j in need:
            known[j] = scores[j]
            asked.append(j)


def test_noise_cut_off_both_ends():
    evs = [(0.0, 0.1), (0.3, 0.4), (0.6, 0.7), (0.9, 1.0), (1.2, 1.3), (1.5, 1.6)]
    scores = [0.1, 0.9, 0.9, 0.9, 0.1, 0.1]
    res, asked = _walk(evs, scores, [(0.0, 1.6, 0.95)])
    assert [(on, off) for on, off, *_ in res] == [(0.3, 1.0)]
    assert res[0][3:] == (0.0, 1.6)  # the first-pass edges are kept
    assert sorted(asked) == [0, 1, 3, 4, 5]  # only the edges, never the middle event


def test_intro_notes_kept_only_before_song():
    evs = [(0.0, 0.05), (0.2, 0.25), (0.4, 0.45), (0.6, 1.0), (1.2, 1.6)]
    scores = [0.1, 0.4, 0.4, 0.9, 0.9]  # noise, two intro notes, song
    res, _ = _walk(evs, scores, [(0.0, 1.6, 0.9)])
    assert res[0][:2] == (0.2, 1.6)
    res, _ = _walk(evs, scores, [(0.0, 1.6, 0.9)], lo=None)  # intro notes not kept
    assert res[0][:2] == (0.6, 1.6)
    # Intro-like notes after the song are not kept
    res, _ = _walk(evs[3:] + [(1.8, 1.85)], [0.9, 0.9, 0.4], [(0.6, 1.85, 0.9)])
    assert res[0][:2] == (0.6, 1.6)


def test_bout_without_song_removed():
    evs = [(0.0, 0.2), (0.4, 0.6)]
    res, _ = _walk(evs, [0.1, 0.4], [(0.0, 0.6, 0.7)])
    assert res == []


def test_extends_over_song_cut_at_a_window_edge():
    evs = [(4.0, 4.5), (4.6, 4.95), (5.2, 5.5), (5.7, 6.0), (6.8, 7.0)]
    scores = [0.9, 0.9, 0.8, 0.7, 0.9]  # 6.8: more than the 0.5 s gap away
    res, _ = _walk(evs, scores, [(4.0, 4.95, 0.9)])
    assert res[0][:2] == (4.0, 6.0)


def test_bouts_that_come_close_are_joined_and_short_dropped():
    evs = [(0.0, 0.5), (0.6, 0.7), (0.9, 1.2), (3.0, 3.1)]
    scores = [0.9, 0.1, 0.9, 0.9]
    res, _ = _walk(evs, scores, [(0.0, 0.7, 0.8), (0.9, 1.2, 0.9), (3.0, 3.1, 0.7)])
    assert [r[:3] for r in res] == [(0.0, 1.2, 0.9)]  # 0.4 s apart once trimmed; 3.0-3.1 too short


def _train(t0, t1, step=0.1, dur=0.06):
    return [(round(t, 3), round(t + dur, 3)) for t in np.arange(t0, t1 - 1e-9, step)]


def test_split_where_calls_fill_a_pause_in_the_song():
    # song 0-2 s, then calls 2.0-3.0 s (every 0.1 s: no silence of 0.5 s), then song 3.0-5.0 s
    song1, calls, song2 = _train(0, 2), _train(2, 3), _train(3, 5)
    evs = song1 + calls + song2
    scores = [0.9] * len(song1) + [0.1] * len(calls) + [0.9] * len(song2)
    bout = [(0.0, 5.0, 0.9)]
    res, asked = _walk(evs, scores, bout, split=True)
    assert [r[:2] for r in res] == [(song1[0][0], song1[-1][1]), (song2[0][0], song2[-1][1])]
    assert all(r[3:] == (0.0, 5.0) for r in res)  # both keep the first-pass edges
    assert len(asked) < len(evs) / 2  # not every event is scored
    res, _ = _walk(evs, scores, bout, split=False)
    assert len(res) == 1

    # a short pause (0.3 s of calls) does not split
    evs = _train(0, 2) + _train(2, 2.3) + _train(2.3, 4)
    scores = [0.9] * 20 + [0.1] * 3 + [0.9] * 17
    res, _ = _walk(evs, scores, [(0.0, 4.0, 0.9)], split=True)
    assert len(res) == 1


def test_split_keeps_intro_notes_of_the_next_part():
    song1, calls, intro, song2 = _train(0, 2), _train(2, 3), _train(3, 3.3), _train(3.3, 5)
    evs = song1 + calls + intro + song2
    scores = [0.9] * len(song1) + [0.1] * len(calls) + [0.4] * len(intro) + [0.9] * len(song2)
    res, _ = _walk(evs, scores, [(0.0, 5.0, 0.9)], split=True)
    assert [round(r[0], 3) for r in res] == [0.0, 3.0]  # the second part starts at its intro notes


def test_split_finds_what_scoring_everything_finds():
    rng = np.random.default_rng(4)
    for _ in range(40):
        evs = _train(0, 8, step=0.12)
        scores = list(np.where(rng.random(len(evs)) < 0.75, 0.9, 0.1))
        for a in rng.integers(0, len(evs), 3):  # a few stretches without song
            for i in range(a, min(len(evs), a + int(rng.integers(2, 9)))):
                scores[i] = 0.1
        scores[0] = scores[-1] = 0.9
        res, _ = _walk(evs, scores, [(0.0, 8.0, 0.9)], lo=None, split=True)
        # scoring every event: song events closer than 0.5 s are one bout
        full = []
        for (s, e), v in zip(evs, scores):
            if v < THR:
                continue
            if full and s - full[-1][1] < 0.5:
                full[-1][1] = e
            else:
                full.append([s, e])
        assert [tuple(r[:2]) for r in res] == [tuple(b) for b in full if b[1] - b[0] >= 0.3]


def test_masked_keeps_the_event_in_the_middle():
    x = np.zeros(SR * 3, np.float32)
    x[SR:SR + SR // 10] = 1.0  # event at 1.0-1.1 s
    filler = np.full(5 * SR, 0.01, np.float32)
    m = refine.masked(x, filler, 1.0, 1.1, SR)
    assert m.size == 5 * SR
    mid = slice(int(2.48 * SR), int(2.52 * SR))
    assert np.allclose(m[mid], 1.0)
    assert np.allclose(m[:SR], 0.01) and np.allclose(m[-SR:], 0.01)


# ---- with a database and a stand-in for Perch -------------------------------------------------

class _Model:
    """'Embedding' = the strongest frequency in the middle 0.4 s of the input."""
    def infer(self, X):
        mid = X[:, int(2.3 * SR):int(2.7 * SR)]
        f = np.fft.rfftfreq(mid.shape[1], 1 / SR)
        peak = f[np.argmax(np.abs(np.fft.rfft(mid, axis=1)), axis=1)]
        return peak[:, None].astype(np.float32), np.zeros((len(X), 1), np.float32)


class _Scorer:
    tag = "stand-in"
    threshold = 0.5

    def score(self, emb, logits, sources):
        f = emb[:, 0]
        return np.where(f < 4000, 0.9, np.where(f < 6000, 0.4, 0.05))  # song, intro note, noise


def _tone(x, s, e, hz):
    t = np.arange(int((e - s) * SR)) / SR
    x[int(s * SR):int(s * SR) + t.size] += 0.3 * np.sin(2 * np.pi * hz * t).astype(np.float32)


def test_refiner_with_store(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump({"watch": {"roots": [str(tmp_path / "data")]}, "output_dir": "out",
                                 "song": {"threshold": 0.5, "refine_threshold": THR, "refine_intro_threshold": LO}}))
    cfg = load_config(p)
    store = Store(cfg.db_path)
    rng = np.random.default_rng(1)
    x = (rng.standard_normal(SR * 8) * 1e-4).astype(np.float32)
    _tone(x, 0.5, 0.6, 5000)        # an intro note
    for s in (0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7):
        _tone(x, s, s + 0.15, 2000)  # song syllables, 0.9-3.0 s
    _tone(x, 3.3, 3.4, 9000)        # noise after the song
    _tone(x, 6.0, 6.2, 9000)        # a "bout" of noise
    t1 = features.compute(x, SR, cfg["tier1"])
    evs = refine.events(t1)
    assert len(evs) == 10

    ref = refine.Refiner(cfg, store, _Model(), _Scorer())
    assert ref.ready()
    f = {"path": "a.wav", "source": "bird", "x32": x, "t1": t1, "bouts": [(0.4, 3.5, 0.9), (5.9, 6.3, 0.6)]}
    out = ref.refine([f])["a.wav"]
    assert len(out) == 1
    on, off = out[0][:2]
    assert abs(on - 0.5) < 0.02 and abs(off - 2.85) < 0.02
    first = ref.perch_inputs
    assert 0 < first < len(evs)  # only edge events

    # A song file whose first pass found no bout needs no audio
    assert ref.refine([{"path": "b.wav", "source": "bird", "t1": t1, "bouts": []}]) == {"b.wav": []}

    # Scores are kept: the same bouts again need no Perch
    ref2 = refine.Refiner(cfg, store, _Model(), _Scorer())
    f2 = dict(f)
    assert ref2.refine([f2])["a.wav"] == out
    assert ref2.perch_inputs == 0

    store.save_bouts("a.wav", out, refined=ref.cal["key"])
    row = store.con.execute("SELECT onset, offset, raw_onset, raw_offset FROM bouts WHERE path='a.wav'").fetchone()
    assert row[2:] == (0.4, 3.5)
    assert store.con.execute("SELECT COUNT(*) FROM event_scores").fetchone()[0] == first

    # Without intro notes the bout starts at the first syllable
    cfg["song"]["refine_keep_intro"] = False
    ref3 = refine.Refiner(cfg, store, _Model(), _Scorer())
    on3 = ref3.refine([dict(f)])["a.wav"][0][0]
    assert abs(on3 - 0.9) < 0.02
    assert ref3.cal["key"] != ref.cal["key"]  # files refined with other settings are re-done
