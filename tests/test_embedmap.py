import numpy as np
import pandas as pd
import soundfile as sf
import yaml

from chirpwatcher import embedmap
from chirpwatcher.config import load_config
from chirpwatcher.db import Store
from chirpwatcher.song import (SongScorer, default_threshold, ensure_species_folder, species_files,
                               species_folder)
from chirpwatcher.station import Station


class FakeModel:
    name = "fake"
    labels = ["Taeniopygia guttata", "other"]

    def label_indices(self, codes):
        return [self.labels.index(c) for c in codes if c in self.labels]


def test_default_threshold_from_model_tags():
    assert default_threshold("perch_v2+ref") == 0.5
    assert default_threshold("perch_v2+ref:species") == 0.4
    assert default_threshold("perch_v2+ref:species, perch_v2+ref") == 0.5
    assert default_threshold("perch_v2+head:x") == 0.5
    assert default_threshold("perch_v2+zs:Taeniopygia guttata") == 0.5


def test_species_library_replaces_zero_shot(tmp_path, monkeypatch):
    cfg = load_config(None)
    cfg["output_dir"] = str(tmp_path / "out")
    f = ensure_species_folder(cfg)
    assert f == tmp_path / "out" / "species_songs" / "zebra finch" and (f / "README.txt").exists()
    assert species_files(cfg) == []
    assert SongScorer(cfg, FakeModel()).method == "zero_shot"   # empty library: as before

    sf.write(f / "song.wav", np.zeros(16000, np.float32), 16000)
    c = np.eye(4)[0].astype(np.float32)
    monkeypatch.setattr("chirpwatcher.song.reference_centroid", lambda cfg, model, folders: (c, 1))
    s = SongScorer(cfg, FakeModel())
    assert s.method == "reference" and s.species_only and s.threshold == 0.4
    assert s.tag.endswith("+ref:species")
    sc = s.score(np.stack([c, np.eye(4)[1]]), np.zeros((2, 2), np.float32), ["a", "b"])
    assert sc[0] > 0.99 and abs(sc[1]) < 1e-6

    cfg["song"]["reference"]["default"] = ["own"]                 # the bird's own songs win
    s = SongScorer(cfg, FakeModel())
    assert not s.species_only and s.threshold == 0.5 and s.tag.endswith("+ref")
    cfg["song"]["reference"]["default"] = []
    cfg["song"]["reference"]["use_species"] = False
    assert SongScorer(cfg, FakeModel()).method == "zero_shot"


def test_station_birds_share_the_species_library(tmp_path):
    p = tmp_path / "station.yaml"
    p.write_text(yaml.safe_dump({"output_root": "out", "birds": [
        {"name": "a", "root": "ra", "species": "bengalese finch"},
        {"name": "b", "root": "rb", "species": "bengalese finch"},
        {"name": "c", "root": "rc", "species": "Serinus canaria"}]}))
    from chirpwatcher.station import load_station
    st = load_station(p)
    fa, fb, fc = (species_folder(st.config_for(st.get(n))) for n in "abc")
    assert fa == fb == tmp_path / "out" / "species_songs" / "bengalese finch"
    assert fc.name == "canary"


def test_sample_spreads_over_days():
    rows = [("p", float(i), f"2026-01-01 08:00:{i % 60:02d}") for i in range(1000)]
    rows += [("q", float(i), "2026-01-02 08:00:00") for i in range(50)]
    w = pd.DataFrame(rows, columns=["path", "start", "rec_time"])
    s = embedmap.sample(w, 200)
    assert len(s) <= 200 and (s["path"] == "q").sum() == 50     # the quiet day is kept whole


def _store_with_windows(tmp_path, n_files=40):
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump({"watch": {"roots": [str(tmp_path / "data")]}, "output_dir": "out",
                                 "song": {"threshold": 0.5}, "map": {"max_points": 1000}}))
    cfg = load_config(p)
    store = Store(cfg.db_path)
    rng = np.random.default_rng(0)
    song, call = rng.standard_normal(64), rng.standard_normal(64)
    paths, starts, embs = [], [], []
    for i in range(n_files):
        kind = "song" if i % 2 else "call"
        wav = tmp_path / f"{kind}_{i:02d}.wav"
        sf.write(wav, np.zeros(16000 * 10, np.float32), 16000)
        store.upsert_meta([{"path": str(wav), "source": "bird", "rec_time": f"2026-01-0{1 + i % 3} 08:00:00.000",
                            "name_fmt": "chirp", "size": 1, "mtime": 1.0, "duration": 10.0, "samplerate": 16000,
                            "channels": 1, "error": None}])
        rows = [(j, 5.0 * j, 0.9 if kind == "song" else 0.1, 2.0, 0.8) for j in range(2)]
        store.save_t2(str(wav), {"t2_skipped": 0, "t2_model": "fake+ref", "n_windows": 2,
                                 "song_score_max": rows[0][2], "is_song": int(kind == "song")}, rows)
        for j in range(2):
            paths.append(str(wav)); starts.append(5.0 * j)
            embs.append((song if kind == "song" else call) + 0.2 * rng.standard_normal(64))
    store.commit()
    (cfg.output_dir / "embeddings").mkdir(parents=True)
    np.savez(cfg.output_dir / "embeddings" / "x.npz", path=np.array(paths), start=np.array(starts, np.float32),
             embedding=np.array(embs, np.float16), model="m")
    return cfg, store


def test_map_build_load_and_page(tmp_path):
    cfg, store = _store_with_windows(tmp_path, 60)
    assert embedmap.needs_build(cfg, store)
    meta = embedmap.build(cfg, store, progress=lambda *_: None)
    assert meta["n_points"] == 120 and not embedmap.needs_build(cfg, store)
    m = embedmap.load(cfg, store)
    assert len(m) == 120 and {"x", "y", "cluster", "score", "time"} <= set(m.columns)
    # drawn in a fixed random order, not in time order (later windows would hide earlier ones)
    assert not m["time"].is_monotonic_increasing and m["path"].tolist() == embedmap.load(cfg, store)["path"].tolist()
    # song and call windows end up apart: each cluster is (almost) one kind
    for _, g in m[m["cluster"] >= 0].groupby("cluster"):
        assert (g["score"] > 0.5).mean() in (0.0, 1.0)

    from chirpwatcher.report import write_reports
    out = write_reports(cfg, store)
    page = (out / "index.html").read_text(encoding="utf-8")
    assert '<section class="cwsec" id="map">' in page and "cluster 1" in page
    assert page.count('id="cwspec"') == 1 and not (out / "map.html").exists()
    store.close()


def test_map_waits_for_enough_windows(tmp_path):
    cfg, store = _store_with_windows(tmp_path, 10)
    assert not embedmap.needs_build(cfg, store)
    from chirpwatcher.report import write_reports
    out = write_reports(cfg, store)
    page = (out / "index.html").read_text(encoding="utf-8")
    assert 'id="map"' not in page and not (out / "map.html").exists()
    store.close()


def test_sample_takes_preferred_rows_first():
    import numpy as np
    import pandas as pd
    from chirpwatcher.embedmap import sample
    days = np.repeat(pd.date_range("2026-01-01 08:00", periods=4, freq="D"), 50)
    w = pd.DataFrame({"rec_time": days.astype(str), "i": np.arange(200)})
    prefer = (w["i"] % 50) < 10  # ten a day
    s = sample(w, 60, prefer=prefer.to_numpy())
    assert len(s) == 60 and set(range(0, 200, 50)) <= set(s["i"])
    assert ((s["i"] % 50) < 10).sum() == 40  # all preferred rows, then 5 others a day
