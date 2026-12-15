"""Song bouts and the report pages built on them (no Perch needed)."""
import numpy as np
import soundfile as sf
import yaml

from chirpwatcher.config import load_config
from chirpwatcher.db import Store
from chirpwatcher.features import Tier1Result, song_bouts
from chirpwatcher.report import _sina, write_reports


def _t1(mask, dt=0.01):
    mask = np.asarray(mask, bool)
    return Tier1Result(0, 0, 0, 0, 0, 0, 0, 0, False, frame_times=(np.arange(mask.size) + 0.5) * dt,
                       sound_mask=mask)


def test_song_bouts_merge_gaps_and_need_song_windows():
    m = np.zeros(1500, bool)          # 15 s at 10 ms frames
    m[100:150] = m[170:220] = True    # 1.0-1.5 s, 1.7-2.2 s: gap 0.2 s -> one bout
    m[400:420] = True                 # 4.0-4.2 s: alone, 0.2 s long -> too short
    m[600:700] = True                 # 6.0-7.0 s: second bout
    m[1200:1300] = True               # 12-13 s: in a window below threshold -> not song
    vocal, bouts = song_bouts(_t1(m), [0, 5, 10], [0.9, 0.7, 0.2], 0.5, 5.0, gap_s=0.5, min_s=0.3)
    assert len(bouts) == 2
    (a0, b0, s0), (a1, b1, s1) = bouts
    assert abs(a0 - 1.0) < 0.02 and abs(b0 - 2.2) < 0.02 and s0 == np.float32(0.9)
    assert abs(a1 - 6.0) < 0.02 and abs(b1 - 7.0) < 0.02 and abs(s1 - 0.7) < 1e-6
    assert abs(vocal - 2.2) < 0.02     # all song-window sound, short bout included
    # A gap setting above the 1.8 s pauses joins everything into one bout.
    _, bouts = song_bouts(_t1(m), [0, 5, 10], [0.9, 0.7, 0.2], 0.5, 5.0, gap_s=2.0, min_s=0.3)
    assert len(bouts) == 1 and abs(bouts[0][0] - 1.0) < 0.02 and abs(bouts[0][1] - 7.0) < 0.02


def test_sina_spreads_dense_days_more():
    rng = np.random.default_rng(1)
    days = np.array(["a"] * 300 + ["b"] * 2)
    hours = np.r_[rng.normal(8, 0.3, 300), [8.0, 15.0]]
    off = _sina(days, hours, rng)
    assert np.abs(off[:300]).max() > 0.2 and np.abs(off).max() <= 0.42


def test_reports_with_bouts_and_examples(tmp_path):
    sr = 32000
    x = (np.random.default_rng(0).standard_normal(sr * 10) * 1e-3).astype(np.float32)
    t = np.arange(sr) / sr
    x[2 * sr:3 * sr] += 0.3 * np.sin(2 * np.pi * (2000 + 2000 * t) * t)
    wav = tmp_path / "data" / "bird_1784199905829_20260716_130505_829.wav"
    wav.parent.mkdir()
    sf.write(wav, x, sr)
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump({"watch": {"roots": [str(tmp_path / "data")]}, "output_dir": "out",
                                 "song": {"threshold": 0.5}}))
    cfg = load_config(p)
    store = Store(cfg.db_path)
    store.upsert_meta([{"path": str(wav), "source": "bird", "rec_time": "2026-07-16 13:05:05.829",
                        "name_fmt": "chirp", "size": 1, "mtime": 0, "duration": 10.0, "samplerate": sr,
                        "channels": 1, "error": None}])
    store.save_t1(str(wav), {"sound_sec": 1.0})
    store.save_t2(str(wav), {"t2_skipped": 0, "t2_model": "perch_v2_cpu+ref", "n_windows": 2,
                             "song_score_max": 0.9, "song_windows": 1, "song_sec": 1.0, "is_song": 1,
                             "vocal_score_max": 0.9, "vocal_windows": 1},
                  [(0, 0.0, 0.9, 1.0, 0.9), (1, 5.0, 0.1, 0.0, 0.1)], [(2.0, 3.0, 0.9)])
    store.commit()
    out = write_reports(cfg, store)
    day = (out / "2026-07-16.html").read_text(encoding="utf-8")
    assert "Song examples" in day and "song bouts" in day
    assert 'id="cwspec"' in day and "window.CW_FILES = " in day and 'data-cwopen="0"' in day and 'data-fi="0"' in day
    assert len(list((out / "examples").glob("*.png"))) == 1
    idx = (out / "index.html").read_text(encoding="utf-8")
    assert "histogram2d" in idx and "one dot per bout" in idx and "one per day" in idx
    assert "Song score over time" in idx and 'id="cwspec"' in idx and 'data-fi="0"' in idx
    assert (out / "recordings.js").exists() and not list(out.rglob("*.wav"))
    # contents: sections with their panels, the script that builds the sidebar
    import re
    secs = re.findall(r'<section class="cwsec" id="([^"]+)"><h2>', idx)
    assert secs[:3] == ["per-day", "time-of-day", "bouts"] and secs[-1] == "days"
    assert len(secs) == len(set(secs)) and 'data-toc="Song raster"' in idx and "cwtoc" in idx
    ids = re.findall(r' id="([^"]+)"', idx)
    assert len(ids) == len(set(ids))  # every jump target is unique
    store.close()


def test_ref_date_from_chirp_day_folders():
    import datetime as dt
    import pandas as pd
    from chirpwatcher.report import infer_ref_date
    t = pd.to_datetime(["2026-04-29 16:21", "2026-04-29 23:59", "2026-04-30 06:00", "2026-05-01 07:00"])
    p = ["D:/b/dph46/a.wav", "D:/b/dph46/b.wav", "D:/b/dph47/c.wav", "D:/b/dph48/d.wav"]
    assert infer_ref_date(p, t) == (dt.date(2026, 3, 14), "dph")
    assert infer_ref_date([x.replace("dph", "rec_day_") for x in p], t) == (dt.date(2026, 3, 14), "day")
    assert infer_ref_date(["D:/b/2026-04-29/a.wav"] * 4, t) is None           # not day folders
    assert infer_ref_date(["D:/b/x1/a.wav", "D:/b/x7/b.wav", "D:/b/x3/c.wav", "D:/b/x9/d.wav"], t) is None


def test_heatmap_colour_range_starts_at_zero():
    import pandas as pd
    from chirpwatcher.report import _heatmap, _tod
    rec = pd.Series(pd.to_datetime(["2026-07-16 10:00", "2026-07-16 10:03"]))
    d = pd.DataFrame({"day": rec.dt.date, "tod_ts": _tod(rec, 0), "status": ["calls only"] * 2,
                      "duration": [30.0, 30.0]})
    b = pd.DataFrame({"day": [], "tod_ts": pd.Series([], dtype="datetime64[ns]"), "dur": []})
    h = _heatmap(d, b, sorted(d["day"].unique()), 0, "t")
    import json, re
    fig = json.loads(re.search(r"Plotly.newPlot\(\s*\"[^\"]+\",\s*(\[.*?\]),\s*\{", h, re.S).group(1))
    assert [(t["zmin"], t["zmax"]) for t in fig] == [(0, 1.0), (0, 1.0), (0, 1.0), (0, 2.0), (0, 1.0)]


def test_requeue_files_without_embeddings(tmp_path):
    from chirpwatcher.rescore import requeue_missing_embeddings
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump({"watch": {"roots": [str(tmp_path / "data")]}, "output_dir": "out"}))
    cfg = load_config(p)
    store = Store(cfg.db_path)
    rows = [{"path": f"/x/{n}.wav", "source": "b", "rec_time": "2026-07-16 13:05:05", "name_fmt": "chirp",
             "size": 1, "mtime": 0, "duration": 5.0, "samplerate": 32000, "channels": 1, "error": None}
            for n in ("a", "b")]
    store.upsert_meta(rows)
    for r in rows:
        store.save_t1(r["path"], {"sound_sec": 1.0})
        store.save_t2(r["path"], {"t2_skipped": 0, "t2_model": "m", "n_windows": 1, "song_score_max": 0.9,
                                  "song_windows": 1, "song_sec": 1.0, "is_song": 1, "vocal_score_max": 0.9,
                                  "vocal_windows": 1}, [(0, 0.0, 0.9, 1.0, 0.9)], [(0.0, 1.0, 0.9)])
    store.commit()
    (cfg.output_dir / "embeddings").mkdir(parents=True)
    np.savez_compressed(cfg.output_dir / "embeddings" / "1.npz", path=np.array(["/x/a.wav"]),
                        start=np.array([0.0]), embedding=np.zeros((1, 4), np.float16), model="m")
    assert requeue_missing_embeddings(cfg, store) == 1
    done = dict(store.con.execute("SELECT path, t2_done FROM files"))
    assert done == {"/x/a.wav": 1, "/x/b.wav": 0}
    assert store.con.execute("SELECT COUNT(*) FROM bouts WHERE path='/x/b.wav'").fetchone()[0] == 0
    store.close()


def test_wsl_path():
    from chirpwatcher.perch import to_wsl_path
    assert to_wsl_path("D:/data/x y/a.wav") == "/mnt/d/data/x y/a.wav"


def test_reference_labels_keep_only_sure_windows(tmp_path):
    from chirpwatcher.rescore import reference_labels
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump({"watch": {"roots": [str(tmp_path / "data")]}, "output_dir": "out"}))
    cfg = load_config(p)
    store = Store(cfg.db_path)
    paths = ["/x/a.wav", "/x/b.wav", "/x/c.wav"]
    store.upsert_meta([{"path": q, "source": "b", "rec_time": "2026-07-16 13:05:05", "name_fmt": "chirp",
                        "size": 1, "mtime": 0, "duration": 10.0, "samplerate": 32000, "channels": 1,
                        "error": None} for q in paths])
    for q in paths:
        store.save_t1(q, {"sound_sec": 1.0})
        store.save_t2(q, {"t2_skipped": 0, "t2_model": "m", "n_windows": 2, "song_score_max": 0.9,
                          "song_windows": 1, "song_sec": 1.0, "is_song": 1, "vocal_score_max": 0.9,
                          "vocal_windows": 1}, [(0, 0.0, 0.9, 1.0, 0.9), (1, 5.0, 0.9, 1.0, 0.9)], [])
    store.commit()
    # The fake scorer's "reference score" is the first embedding value.
    first = {"/x/a.wav": [0.9, 0.5], "/x/b.wav": [0.1, 0.2], "/x/c.wav": [0.8, 0.0]}
    emb = np.array([[v, 1, 0, 0] for q in paths for v in first[q]], np.float32)
    (cfg.output_dir / "embeddings").mkdir(parents=True)
    np.savez_compressed(cfg.output_dir / "embeddings" / "1.npz", path=np.repeat(paths, 2),
                        start=np.tile([0.0, 5.0], 3), embedding=emb.astype(np.float16), model="m")

    class Fake:
        def score(self, e, logits, sources):
            assert set(sources) == {"b"}
            return e[:, 0].astype(np.float32)

    X, y, info = reference_labels(cfg, store, Fake(), song_above=0.7, not_song_below=0.3, n_not_song=2)
    assert info == {"windows": 6, "song": 2, "not_song": 2, "song_files": 2}
    assert y.tolist() == [1, 1, 0, 0]
    assert np.allclose(sorted(X[:2, 0]), [0.8, 0.9], atol=1e-3)     # 0.5 is unsure: left out
    assert all(v < 0.3 for v in X[2:, 0])                           # 2 of the 3 sure not-song
    store.close()


def test_recordings_list_is_front_coded_and_relative(tmp_path):
    import json
    from pathlib import Path
    from chirpwatcher.report import write_recordings
    root = tmp_path / "data" / "NG_152"
    paths = [str(root / "day_5" / f"bird_NG152_17775{i}_20260430.wav") for i in (10, 11, 2)] + ["X:/elsewhere/a.wav"]
    idx = write_recordings(tmp_path, paths, [str(root)])
    text = (tmp_path / "recordings.js").read_text(encoding="utf-8")
    d = json.loads(text[text.index("=") + 1:].strip().rstrip(";"))
    assert d["roots"] == [root.as_posix()]
    out, prev = [], ""
    for line in d["data"].split("\n"):  # the page's decoder, in Python
        n, rest = line.split(",", 1)
        prev = prev[:int(n)] + rest
        out.append(prev)
    for p, i in idx.items():
        r, rel = out[i].split(":", 1)
        if r == "0":
            assert root / rel == Path(p)
        else:
            assert r == "-1" and rel == "elsewhere/a.wav"
    assert sorted(idx.values()) == list(range(len(paths)))
    assert len(d["data"]) < sum(len(p) for p in paths) / 2   # shared prefixes stored once


def test_cumulative_song_by_time_of_day():
    import json, re
    import pandas as pd
    from chirpwatcher.report import _cumulative, _tod
    days = pd.date_range("2026-07-01", periods=20, freq="D")
    rec = pd.Series([d + pd.Timedelta(hours=h) for d in days for h in range(8, 19)])
    d = pd.DataFrame({"day": rec.dt.date, "tod_ts": _tod(rec, 0), "duration": 60.0})
    bt = pd.Series([d + pd.Timedelta(hours=9, minutes=k) for i, d in enumerate(days) for k in range(i)])
    b = pd.DataFrame({"day": bt.dt.date, "tod_ts": _tod(bt, 0), "dur": 30.0})
    h = _cumulative(d, b, sorted(d["day"].unique()), 0)
    m = re.search(r"Plotly.newPlot\(\s*\"[^\"]+\",\s*", h)
    dec = json.JSONDecoder()
    data, k = dec.raw_decode(h, m.end())
    layout, _ = dec.raw_decode(h, h.index("{", k))
    assert len(data) == 3 + 20                       # typical-day band (3 traces) + one line per day
    last = [v for v in data[-1]["y"] if v is not None]
    assert last[0] == 0 and abs(last[-1] - 19 * 0.5) < 1e-6   # 19 bouts of 30 s by the end of the day
    assert [t.get("visible", True) for t in data[3:]].count("legendonly") == 20 - 8
    menus = {m["name"]: m for m in layout["updatemenus"]}
    assert [b["label"] for b in menus["span"]["buttons"]] == ["last 8 days", "last 15 days", "all days"]
    assert "Jul 20" in layout["annotations"][0]["text"] and "higher than 7 of 7" in layout["annotations"][0]["text"]
    # any day can be the focus: the page script redraws from the curves of every metric in the layout
    focus = [b["label"] for b in menus["focus"]["buttons"]]
    assert focus[0] == "focus: Jul 20" and focus[-1] == "focus: Jul 01" and len(focus) == 20
    sf = layout["meta"]["sofar"]
    assert [m[0] for m in sf["metrics"]] == ["song time", "song bouts", "recorded"]
    assert len(sf["curves"]) == 3 and len(sf["curves"][1]) == 20 and sf["curves"][0][-1] == data[-1]["y"]
    assert 'class="cwsofar"' in h and "plotly_buttonclicked" in h
