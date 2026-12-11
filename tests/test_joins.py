"""Song bouts that run across back-to-back recordings (joins.py), no Perch needed."""
import numpy as np
import soundfile as sf
import yaml

from chirpwatcher import joins
from chirpwatcher.config import load_config
from chirpwatcher.db import Store

SR = 8000


def _setup(tmp_path, files, join=True):
    """files: (name, start seconds after 12:00:00, duration, bouts [(onset, offset, score)])."""
    data = tmp_path / "data"
    data.mkdir()
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump({"watch": {"roots": [str(data)]}, "output_dir": "out",
                                 "song": {"threshold": 0.5, "join_files": join}}))
    cfg = load_config(p)
    store = Store(cfg.db_path)
    rng = np.random.default_rng(0)
    for name, start, dur, bouts in files:
        wav = data / name
        sf.write(wav, (rng.standard_normal(int(dur * SR)) * 0.01).astype(np.float32), SR)
        s, ms = divmod(int(round(start * 1000)), 1000)
        store.upsert_meta([{"path": str(wav), "source": "bird", "name_fmt": "x", "size": 1, "mtime": 0,
                            "rec_time": f"2026-07-16 12:{s // 60:02d}:{s % 60:02d}.{ms:03d}",
                            "duration": dur, "samplerate": SR, "channels": 1, "error": None}])
        store.save_t1(str(wav), {"sound_sec": 1.0})
        store.save_t2(str(wav), {"t2_skipped": 0, "t2_model": "m+ref", "n_windows": 1, "song_score_max": 0.9,
                                 "song_windows": 1, "song_sec": 1.0, "is_song": int(bool(bouts)),
                                 "vocal_score_max": 0.9, "vocal_windows": 1},
                      [(0, 0.0, 0.9, 1.0, 0.9)], bouts)
    store.commit()
    return cfg, store, data


def _counts(store):
    return dict((p.split("\\")[-1].split("/")[-1], n) for p, n in
                store.con.execute("SELECT path, song_bouts FROM files"))


def test_bout_across_back_to_back_files_counts_once(tmp_path):
    cfg, store, data = _setup(tmp_path, [
        ("a.wav", 0, 60.0, [(10.0, 12.0, 0.8), (55.0, 59.9, 0.9)]),   # runs to the end ...
        ("b.wav", 60.0, 60.0, [(0.2, 6.0, 0.95), (30.0, 31.0, 0.7)]),  # ... and on: one bout
        ("c.wav", 120.05, 60.0, [(0.1, 2.0, 0.9)]),                    # 0.05 s later: joined too
        ("d.wav", 300.0, 60.0, [(0.0, 3.0, 0.9)]),                     # far after c: its own bout
    ])
    assert _counts(store) == {"a.wav": 2, "b.wav": 2, "c.wav": 1, "d.wav": 1}  # before linking
    assert joins.link(cfg, store) == 1
    assert _counts(store) == {"a.wav": 2, "b.wav": 1, "c.wav": 1, "d.wav": 1}
    assert joins.link(cfg, store) == 0  # idempotent
    b = store.bouts_df(joined=True).sort_values("time").reset_index(drop=True)
    assert len(b) == 5 and list(b["n_files"]) == [1, 2, 1, 1, 1]
    j = b.iloc[1]
    assert j["path"].endswith("a.wav") and abs(j["onset"] - 55.0) < 1e-6
    assert abs(j["offset"] - 66.0) < 1e-3 and abs(j["dur"] - 11.0) < 1e-3 and abs(j["score"] - 0.95) < 1e-6
    assert [p.split("\\")[-1].split("/")[-1] for p, _ in j["parts"]] == ["a.wav", "b.wav"]
    assert abs(j["parts"][1][1] - 60.0) < 1e-6
    # c's bout starts 0.1 s in, but b's last bout ended at 31 s: no join there
    assert b.iloc[3]["path"].endswith("c.wav")
    # the pieces are still there for the per-file views
    assert len(store.bouts_df()) == 6
    # the page links for the player
    fidx = {p: i for i, p in enumerate(sorted(store.paths()))}
    links = joins.page_links(b, fidx)
    assert links == {fidx[str(data / "a.wav")]: [fidx[str(data / "b.wav")], 60.0]}
    assert joins.part_paths(b) == {str(data / "a.wav"), str(data / "b.wav")}
    store.close()


def test_join_needs_back_to_back_files_and_a_short_silence(tmp_path):
    cfg, store, _ = _setup(tmp_path, [
        ("a.wav", 0, 60.0, [(50.0, 59.9, 0.9)]),
        ("b.wav", 60.3, 60.0, [(0.0, 5.0, 0.9)]),     # 0.3 s between the files: not back to back
        ("c.wav", 120.3, 60.0, [(0.45, 5.0, 0.9)]),   # back to back, but 0.1 + 0.45 s of silence
    ])
    assert joins.link(cfg, store) == 0
    assert len(store.bouts_df(joined=True)) == 3
    cfg["song"]["join_files_max_gap_seconds"] = 0.5
    assert joins.link(cfg, store) == 1  # now a and b join (0.1 + 0.3 + 0 s of silence); b and c still do not
    assert sorted(store.bouts_df(joined=True)["n_files"]) == [1, 2]
    cfg["song"]["join_files"] = False   # off: undone
    assert joins.link(cfg, store) == 1 and len(store.bouts_df(joined=True)) == 3
    assert set(_counts(store).values()) == {1}
    store.close()


def test_resaving_a_file_relinks(tmp_path):
    cfg, store, data = _setup(tmp_path, [("a.wav", 0, 10.0, [(5.0, 10.0, 0.9)]),
                                         ("b.wav", 10.0, 10.0, [(0.0, 3.0, 0.9)])])
    joins.link(cfg, store)
    assert _counts(store)["b.wav"] == 0
    store.save_bouts(str(data / "b.wav"), [(1.0, 3.0, 0.9)])  # re-cut (e.g. a new threshold)
    assert _counts(store)["b.wav"] == 1
    joins.link(cfg, store)
    assert _counts(store)["b.wav"] == 1 and len(store.bouts_df(joined=True)) == 2
    store.close()


def test_clip_of_a_joined_bout_reads_both_files(tmp_path):
    from chirpwatcher.exports import read_span
    data = tmp_path / "d"
    data.mkdir()
    sf.write(data / "a.wav", np.full(SR * 2, 0.25, np.float32), SR, subtype="PCM_16")
    sf.write(data / "b.wav", np.full(SR * 2, -0.25, np.float32), SR, subtype="PCM_16")
    x, sr = read_span(((str(data / "a.wav"), 0.0), (str(data / "b.wav"), 2.0)), 1.5, 3.0)
    assert sr == SR and x.shape == (int(1.5 * SR), 1)
    assert (x[:SR // 2, 0] > 0).all() and (x[SR // 2:, 0] < 0).all()


def test_report_pages_get_the_links(tmp_path):
    from chirpwatcher.report import write_reports
    cfg, store, _ = _setup(tmp_path, [("bird_a.wav", 0, 6.0, [(4.0, 6.0, 0.9)]),
                                      ("bird_b.wav", 6.0, 6.0, [(0.0, 2.0, 0.9)])])
    out = write_reports(cfg, store)  # links before writing: one bout of 4 s
    day = (out / "2026-07-16.html").read_text(encoding="utf-8")
    assert "window.CW_JOIN = {" in day and "audioSpan" in day and "4.0 s bout" in day
    assert "counts once" in day
    import csv
    rows = list(csv.DictReader(open(out / "data" / "bouts.csv", encoding="utf-8")))
    assert len(rows) == 1 and rows[0]["n_files"] == "2" and rows[0]["next_files"].endswith("bird_b.wav")
    store.close()
