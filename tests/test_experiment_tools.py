"""Experiment tools: events, alerts, digest, exports, song so far, song development and syllables
(no Perch needed)."""
import datetime as dt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import soundfile as sf
import yaml

from chirpwatcher.config import load_config
from chirpwatcher.db import Store

SR = 32000
DAYS = [dt.date(2026, 7, 16) + dt.timedelta(days=k) for k in range(4)]


def _cfg(tmp_path, **extra):
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump({"watch": {"roots": [str(tmp_path / "data")]}, "output_dir": "out",
                                 "song": {"threshold": 0.5}, **extra}))
    return load_config(p)


def _syllable(kind: str, rng) -> np.ndarray:
    """Three clearly different syllables: a 3 kHz whistle, a harmonic stack and a fast upsweep."""
    n = {"a": 0.06, "b": 0.12, "c": 0.03}[kind]
    t = np.arange(int(n * SR)) / SR
    if kind == "a":
        y = np.sin(2 * np.pi * 3000 * t)
    elif kind == "b":
        y = sum(np.sin(2 * np.pi * 700 * h * t) / h for h in range(1, 7))
    else:
        y = np.sin(2 * np.pi * (5000 * t + 40000 * t ** 2))
    env = np.hanning(len(t)) ** 0.3
    return (0.3 * y * env * (1 + 0.05 * rng.standard_normal())).astype(np.float32)


def _song(rng, motifs: int = 3) -> np.ndarray:
    gap = np.zeros(int(0.04 * SR), np.float32)
    parts = []
    for _ in range(motifs):
        for k in "abc":
            parts += [_syllable(k, rng), gap]
    return np.concatenate(parts)


def _store(tmp_path, cfg):
    """Four days, two recordings a day at 08:00 and 14:00, each with one song bout of three motifs."""
    rng = np.random.default_rng(0)
    (tmp_path / "data").mkdir(exist_ok=True)
    store = Store(cfg.db_path)
    for d in DAYS:
        for hh in (8, 14):
            x = (rng.standard_normal(SR * 6) * 1e-3).astype(np.float32)
            s = _song(rng)
            x[SR:SR + len(s)] += s
            name = f"bird_{d:%Y%m%d}_{hh:02d}0000.wav"
            wav = tmp_path / "data" / name
            sf.write(wav, x, SR)
            on, off = 1.0, 1.0 + len(s) / SR
            store.upsert_meta([{"path": str(wav), "source": "bird", "rec_time": f"{d} {hh:02d}:00:00",
                                "name_fmt": "chirp", "size": 1, "mtime": 0, "duration": 6.0, "samplerate": SR,
                                "channels": 1, "error": None}])
            store.save_t1(str(wav), {"sound_sec": off - on})
            store.save_t2(str(wav), {"t2_skipped": 0, "t2_model": "perch_v2_cpu+ref", "n_windows": 2,
                                     "song_score_max": 0.9, "song_windows": 1, "song_sec": off - on, "is_song": 1,
                                     "vocal_score_max": 0.9, "vocal_windows": 1},
                          [(0, 0.0, 0.9, off - on, 0.9), (1, 5.0, 0.1, 0.0, 0.1)], [(on, off, 0.9)])
    store.commit()
    return store


# ------------------------------------------------------------------ events --
def test_parse_events():
    from chirpwatcher.report import parse_events
    cfg = {"report": {"events": ["2026-07-18 tutor removed", "2026-07-17 09:30 - surgery",
                                 {"date": "2026-07-20", "label": "back to cage"}, "not a date", "2026-13-45 x"]}}
    ev = parse_events(cfg)
    assert [(str(t), timed, lab) for t, timed, lab in ev] == [
        ("2026-07-17 09:30:00", True, "surgery"), ("2026-07-18 00:00:00", False, "tutor removed"),
        ("2026-07-20 00:00:00", False, "back to cage")]


# ------------------------------------------------------------------ alerts --
def test_alerts_check_and_alerter(tmp_path):
    from chirpwatcher import alerts
    cfg = _cfg(tmp_path, alerts={"no_files_minutes": 30, "no_song_by": "10:00", "low_song_percent": 40,
                                 "low_song_method": "percent",
                                 "error_files": 5})
    now = dt.datetime(2026, 7, 16, 12, 0)
    s = {"newest_mtime": now.timestamp() - 2 * 3600, "files_today": 10, "so_far": {"so_far": 0}, "usual": 600,
         "errors_today": 7}
    got = alerts.check_bird(cfg, s, None, now)
    assert set(got) == {"no_files", "no_song", "low_song", "error_files"}
    assert "2.0 h" in got["no_files"] or "120" in got["no_files"]
    ok = {"newest_mtime": now.timestamp() - 60, "files_today": 10, "so_far": {"so_far": 500}, "usual": 600,
          "errors_today": 0}
    assert alerts.check_bird(cfg, ok, None, now) == {}
    assert "processing_stopped" in alerts.check_bird(cfg, ok, "disk full", now)
    # outside the active hours only errors count
    cfg["alerts"]["active_hours"] = [13, 20]
    assert set(alerts.check_bird(cfg, s, None, now)) == {"error_files"}

    a = alerts.Alerter(tmp_path)  # no check: everything stays on this PC
    pol = alerts.policy(cfg)
    assert a.update("ZF1", {"no_files": "no new recording"}, pol, now) == ["CRITICAL ZF1: no new recording"]
    assert a.update("ZF1", {"no_files": "no new recording"}, pol, now) == []  # still on: not sent again
    assert alerts.active(tmp_path) == {"ZF1": ["CRITICAL: no new recording"]}
    assert a.update("ZF1", {"low_song": "little song"}, pol, now) == ["ALERT ZF1: little song",
                                                                      "ok again ZF1: no new recording"]
    assert alerts.active(tmp_path) == {"ZF1": ["little song"]}
    assert len(alerts.log_lines(tmp_path, now.date())) == 3


# ------------------------------------------------------ song so far, digest --
def test_song_so_far_against_the_usual(tmp_path):
    from chirpwatcher.station_report import song_so_far
    cfg = _cfg(tmp_path)
    store = Store(cfg.db_path)
    today = dt.date(2026, 7, 20)
    for k in range(0, 8):
        d = today - dt.timedelta(days=k)
        p = f"f{k}.wav"
        store.upsert_meta([{"path": p, "source": "bird", "rec_time": f"{d} 08:00:00", "name_fmt": "chirp",
                            "size": 1, "mtime": 0, "duration": 120.0, "samplerate": SR, "channels": 1, "error": None}])
        store.save_t2(p, {"is_song": 1}, [], [(0.0, 30.0 if k == 0 else 60.0, 0.9)])
        late = f"g{k}.wav"  # song later in the day does not count before then
        store.upsert_meta([{"path": late, "source": "bird", "rec_time": f"{d} 16:00:00", "name_fmt": "chirp",
                            "size": 1, "mtime": 0, "duration": 120.0, "samplerate": SR, "channels": 1, "error": None}])
        store.save_t2(late, {"is_song": 1}, [], [(0.0, 100.0, 0.9)])
    store.commit()
    r = song_so_far(store.con, 0, now=dt.datetime(2026, 7, 20, 10, 0))
    assert r["today"] == today and r["so_far"] == 30 and r["usual"] == 60 and r["n_usual"] == 7
    assert r["curve_usual"][-1] == round(160 / 60, 2)
    store.close()


def test_digest(tmp_path):
    from chirpwatcher import digest
    cfg = _cfg(tmp_path)
    store = _store(tmp_path, cfg)
    store.close()
    r = digest.bird_day(cfg, DAYS[-1])
    assert r["files"] == 2 and r["bouts"] in (0, 2) and r["first"] == "08:00" and r["last"] == "14:00"
    st = SimpleNamespace(birds=[{"name": "ZF1"}, {"name": "off", "enabled": False}],
                         config_for=lambda b: cfg, root_dir=tmp_path)
    text, page = digest.build(st, DAYS[-1])
    assert text.startswith("ChirpWatcher digest") and "ZF1:" in text and "off" not in text
    assert "<table>" in page and "ZF1" in page


# ------------------------------------------------------------------ exports --
def test_export_tables_and_clips(tmp_path):
    from chirpwatcher import exports
    cfg = _cfg(tmp_path)
    store = _store(tmp_path, cfg)
    df, bouts = exports.prepared(cfg, store)
    days, bt = exports.tables(cfg, df, bouts)
    assert len(days) == 4 and len(bt) == 8
    paths = exports.write_tables(cfg, df, bouts, tmp_path / "tables")
    assert {p.name for p in paths} == {"days.csv", "bouts.csv"}
    idx = exports.export_clips(cfg, store, tmp_path / "clips", days=(DAYS[1], DAYS[2]), per_day=1, pad=0.2,
                               progress=lambda *_: None)
    clips = pd.read_csv(idx)
    assert len(clips) == 2 and sorted(clips["day"]) == [str(DAYS[1]), str(DAYS[2])]
    x, sr = sf.read(tmp_path / "clips" / clips["clip"][0])
    assert sr == SR and abs(len(x) / sr - (clips["bout_duration_s"][0] + 0.4)) < 0.01
    store.close()


# ------------------------------------------------------- song development --
def test_development_day_stats_converge():
    from chirpwatcher import development as dv
    rng = np.random.default_rng(0)
    final = rng.standard_normal(64)
    days, embs = [], []
    for k, d in enumerate(DAYS):  # each day closer to the final song, and less variable
        for _ in range(40):
            embs.append(final * (k + 1) + rng.standard_normal(64) * (6 - k))
            days.append(str(d))
    s = {"day": np.array(days), "emb": np.array(embs, np.float16), "seen": {}}
    cfg = _DictCfg(Path("does-not-exist"), {"development": {"target_days": 1, "tutor": []}})
    t, what = dv.day_stats(cfg, s)
    assert list(t["day"]) == DAYS and "last 1 day" in what
    assert t["sim_med"].is_monotonic_increasing and t["spread_med"].is_monotonic_decreasing
    assert t["change"].isna().iloc[0] and (t["change"].iloc[1:] > 0).all()


class _DictCfg(dict):
    def __init__(self, out, d):
        super().__init__(d)
        self.output_dir = out


def test_syllable_segmentation():
    from chirpwatcher import syllables as sy
    rng = np.random.default_rng(1)
    s = _song(rng, motifs=2)
    x = np.concatenate([np.zeros(SR // 2, np.float32), s, np.zeros(SR // 2, np.float32)])
    x += (rng.standard_normal(len(x)) * 1e-3).astype(np.float32)
    sc = {"threshold_db": 12.0, "min_syllable_ms": 15, "min_gap_ms": 5}
    got = sy.segment(x, SR, [500, 10000], sc, 0.5, 0.5 + len(s) / SR, 0.0)
    assert len(got) == 6
    ms = [round(g["dur"] * 1000) for g in got]
    for want, m in zip([60, 120, 30] * 2, ms):
        assert abs(m - want) <= 15, ms
    assert got[0]["patch"].shape == (sy.NF, sy.NT)
    assert got[1]["freq"] < got[0]["freq"] < got[2]["freq"]  # stack < whistle < upsweep


def test_syntax_measures():
    from chirpwatcher import syllables as sy
    fixed = [[0, 1, 2]] * 10                                 # always A B C: no uncertainty
    c = sy.transition_counts(fixed, 3)
    st = sy.syntax_stats(c)
    assert st["entropy"] == 0 and st["consistency"] == 1 and st["linearity"] == 1
    assert c[3, 0] == 10 and c[0, 1] == 10 and c[2, 3] == 10  # start -> A, A -> B, C -> end
    loose = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [0, 1, -1, 2]] * 5
    assert sy.syntax_stats(sy.transition_counts(loose, 3))["entropy"] > 0.5
    assert sy.syntax_distance(c, c) == 0
    assert sy.syntax_distance(c, sy.transition_counts([[0, 2, 1]] * 10, 3)) > 0.5
    assert sy.ngrams([[0, 1, -1, 2, 0, 1]], 2) == {(0, 1): 2, (2, 0): 1}
    t = pd.DataFrame({"bout": np.repeat(np.arange(10), 4), "onset": np.tile(np.arange(4.0), 10),
                      "type": np.tile([2, 0, 3, 1], 10), "day": np.repeat(DAYS[:2], 20)})
    assert sy.position_order(t) == [2, 0, 3, 1]              # the order of the song
    # a repeated motif (intro 3, then 0 1 2 0 1 2 ..., 2 -> 0 its weakest link) starts where the bird starts it
    seqs = [[3, 0, 1, 2, 0, 1, 2, 0, 1]] * 6
    m = pd.DataFrame({"bout": np.repeat(np.arange(6), 9), "onset": np.tile(np.arange(9.0), 6),
                      "type": np.concatenate(seqs), "day": DAYS[0]})
    assert sy.position_order(m) == [3, 0, 1, 2]
    # lettered in song order: intro = A; doing it again changes nothing
    r, _ = sy.song_letters(m)
    assert list(r["type"][:5]) == [0, 1, 2, 3, 1] and sy.song_letters(r)[0]["type"].equals(r["type"])
    r2, mm = sy.song_letters(m.assign(type=np.where(np.arange(len(m)) == 4, -1, m["type"])), np.arange(4.0)[:, None])
    assert r2["type"].iloc[4] == -1 and list(mm[:, 0]) == [3, 0, 1, 2]
    d, per = sy.day_syntax(t, 1)
    assert list(d["day"]) == DAYS[:2] and d["entropy"].eq(0).all() and d["change"].iloc[1] == 0
    assert d["entropy_prev"].eq(0).all() and d["change_prev"].iloc[1] == 0 and d["from_last_prev"].notna().all()


def test_previous_syllable():
    from chirpwatcher import syllables as sy
    # A goes on to B or C (a branch); both go on to D (where the branches meet)
    c = sy.transition_counts([[0, 1, 3]] * 10 + [[0, 2, 3]] * 10, 4)
    ts = sy.type_syntax(c).set_index("type")
    assert ts.loc[0, "entropy_next"] == 1 and ts.loc[0, "entropy_prev"] == 0 and ts.loc[0, "prev"] == 4  # start
    assert ts.loc[3, "entropy_next"] == 0 and ts.loc[3, "entropy_prev"] == 1 and ts.loc[3, "next"] == 4  # end
    assert ts.loc[1, "prev"] == 0 and ts.loc[1, "prev_share"] == 1 and ts.loc[3, "n"] == 20
    # reading the matrix backwards: what comes before D is uncertain, what comes before A is not
    nxt, prv = sy.syntax_stats(c), sy.syntax_stats(c.T)
    assert nxt["entropy"] > 0 and prv["entropy"] > 0
    # only the branch changes: B always after A -> the next of A changes, the previous of D changes
    c2 = sy.transition_counts([[0, 1, 3]] * 20, 4)
    assert sy.syntax_distance(c, c2) > 0 and sy.syntax_distance(c.T, c2.T) > 0
    # graph layout: start on the left, end on the right, the song in between, the same every time
    pos = sy.graph_layout(c, [0, 1, 2, 3])
    assert pos.shape == (6, 2) and pos.min() >= 0 and pos.max() <= 1
    assert pos[4, 0] == 0 and pos[5, 0] == 1 and pos[4, 0] < pos[0, 0] < pos[3, 0] < pos[5, 0]
    assert np.allclose(pos, sy.graph_layout(c, [0, 1, 2, 3]))
    # the typical syllable of a type: near the middle of its island and of about its usual length
    import pandas as pd
    tt = pd.DataFrame({"type": [0, 0, 0, 0, 1, 1, 1, -1], "x": [0, 1, 0.1, 5, 9, 10, 11, 3], "y": 0.0,
                       "dur": [0.05, 0.05, 0.2, 0.05, 0.1, 0.1, 0.1, 0.1], "bout": [0, 0, 0, 1, 1, 1, 2, 2],
                       "onset": [0, 0.1, 0.4, 0, 0.2, 0.4, 0, 0.3]})
    tt["offset"] = tt["onset"] + tt["dur"]
    rp = sy.representatives(tt, n=2)
    assert rp[0] == [1, 0] and rp[1][0] == 5 and -1 not in rp  # row 2 is too long, row 3 too far
    # the usual silence between two types within a bout (bout 0: 0->0 gaps 0.05 and 0.25)
    G, g0 = sy.transition_gaps(tt, 2, min_n=1)
    assert np.isclose(G[0, 0], 0.15) and np.isclose(G[1, 1], 0.1) and np.isnan(G[1, 0]) and g0 > 0


def test_syllable_types_in_the_report(tmp_path):
    from chirpwatcher import syllables as sy
    from chirpwatcher.report import write_reports
    cfg = _cfg(tmp_path)  # song development is on by default
    store = _store(tmp_path, cfg)
    assert sy.needs_build(cfg, store)
    meta = sy.build(cfg, store, progress=lambda *_: None)
    assert meta["syllables"] == 4 * 2 * 9 and meta["types"] >= 3
    assert not sy.needs_build(cfg, store)
    again = sy.build(cfg, store, progress=lambda *_: None)  # every bout from the cache: same result
    assert again["syllables"] == meta["syllables"] and again["types"] == meta["types"]
    # bouts re-cut (fewer, other times): the analysis is redone when a fifth of its bouts are gone
    import sqlite3
    con = sqlite3.connect(cfg.db_path)
    paths = [r[0] for r in con.execute("SELECT DISTINCT path FROM bouts ORDER BY path")]
    con.execute("UPDATE bouts SET onset = onset + 0.05 WHERE path = ?", (paths[0],)); con.commit()
    assert 0 < sy.gone_share(cfg, sy._song_bouts(cfg, store)) <= sy.REBUILD_GONE and not sy.needs_build(cfg, store)
    con.execute("UPDATE bouts SET onset = onset + 0.05 WHERE path IN (?, ?)", tuple(paths[1:3])); con.commit()
    assert sy.gone_share(cfg, sy._song_bouts(cfg, store)) > sy.REBUILD_GONE and sy.needs_build(cfg, store)
    con.close()
    sy.build(cfg, store, progress=lambda *_: None)
    assert sy.gone_share(cfg, sy._song_bouts(cfg, store)) == 0 and not sy.needs_build(cfg, store)
    t, mean, _ = sy.load(cfg)
    # the three kinds of syllable land in different types
    t["kind"] = np.tile(list("abc"), len(t) // 3)
    purity = t[t["type"] >= 0].groupby("type")["kind"].agg(lambda k: k.value_counts().iloc[0] / len(k))
    assert purity.min() == 1.0
    assert mean.shape[1:] == (sy.NF, sy.NT)
    idx = (write_reports(cfg, store) / "index.html").read_text(encoding="utf-8")
    assert 'id="syllables"' in idx and "Share of each syllable type per day" in idx and "data:image/png" in idx
    assert '"label":"by share, each day"' in idx and '"barmode":"overlay"' in idx  # the stack's order can be switched
    assert 'id="syntax"' in idx and "Previous syllable: what comes before" in idx and 'id="syn-types"' in idx and 'id="cwgraph"' in idx and "cwGraph(" in idx and "window.CW_SYL" in idx
    assert 'id="cwmapgraph"' in idx and '"reps"' in idx and '"gaps"' in idx and "window.cwSpec" in idx  # hearing the graph
    assert "window.CW_SYLDAYS" in idx and '"dragmode":"lasso"' in idx and "plotly_selected" in idx  # a region of the map
    seq = sy.sequences(t)["seq"]
    assert sy.syntax_stats(sy.transition_counts(seq, int(t["type"].max()) + 1))["consistency"] > 0.85  # every C but the last of a bout goes on to A
    assert 'id="cwcorr"' in idx and "window.CW_CORR" in idx and "Save corrections" in idx

    # corrections: the first day labelled by hand (kind b called "beta", kind a "alpha", kind c not a
    # syllable); the other days get their types from these labels when the syllables are redone
    import json
    first = t["day"] == t["day"].min()
    names = {"a": "alpha", "b": "beta", "c": "noise"}
    labels = [[p, round(float(o), 4), names[k]] for p, o, k in zip(t.loc[first, "path"], t.loc[first, "onset"], t.loc[first, "kind"])]
    sy.corrections_path(cfg).write_text(json.dumps({"version": 1, "saved": "2026-01-01T00:00:00Z", "labels": labels,
                                                    "names": ["", "beta", "alpha"]}))  # the page's colour order
    assert sy.corrections_pending(cfg) and sy.needs_build(cfg, store)
    m2 = sy.build(cfg, store, progress=lambda *_: None)
    assert not sy.corrections_pending(cfg) and not sy.needs_build(cfg, store)
    assert m2["names"] == ["beta", "alpha"] and m2["colours"] == [1, 2] and m2["assigned"]["1"] == len(labels)
    t2, _, _ = sy.load(cfg)
    t2["kind"] = np.tile(list("abc"), len(t2) // 3)
    later = t2["day"] != t2["day"].min()
    assert (t2.loc[later, "how"] == 2).all()  # typed from the labels, none unsure or far
    got = t2.groupby("kind")["type"].agg(lambda s: set(s.tolist()))
    assert got["c"] == {sy.NOISE} and len(got["a"]) == 1 and len(got["b"]) == 1
    assert {sy.type_name(next(iter(got["a"]))), sy.type_name(next(iter(got["b"])))} == {"alpha", "beta"}
    ref = sy.load_reference(cfg)
    assert len(ref["label"]) == len(labels) and ref["absorbed"] == "2026-01-01T00:00:00Z"
    # a second round: beta renamed; the reference follows, names stay as saved
    t2["name"] = [sy.type_name(c) if c >= 0 else "noise" for c in t2["type"]]
    labels2 = [[p, float(o), "B-song" if n == "beta" else n] for p, o, n in zip(t2["path"], t2["onset"], t2["name"])]
    sy.corrections_path(cfg).write_text(json.dumps({"version": 1, "saved": "2026-01-02T00:00:00Z", "labels": labels2,
                                                    "edits": [{"op": "rename", "from": "beta", "to": "B-song"}]}))
    m3 = sy.build(cfg, store, progress=lambda *_: None)
    assert m3["names"] == ["B-song", "alpha"] and m3["assigned"]["1"] == len(t2)
    assert m3["colours"] == m2["colours"]  # renamed, same colour
    idx = (write_reports(cfg, store) / "index.html").read_text(encoding="utf-8")
    assert "B-song" in idx and "typed from your corrections" in idx and "not syllables" in idx
    assert "Suggested merges" in idx and "Since your last correction" in idx and "window.cwCorr" in idx
    assert sy.neighbours(cfg).shape == (len(t2), sy.NBR) and "refd" in sy.load(cfg)[0]
    # starting over: without the corrections and their reference the syllables are redone from scratch
    sy.corrections_path(cfg).unlink(); sy._ref_path(cfg).unlink()
    assert sy.needs_build(cfg, store)
    assert "names" not in sy.build(cfg, store, progress=lambda *_: None)
    store.close()


def test_following_the_song_keeps_a_drifting_type():
    """A type whose syllables move a little further from the user's examples each day: without
    following, the last days are far (unsorted); with it, they keep the type (how 5), while a
    different type and a new sound close by are not pulled in."""
    from chirpwatcher import syllables as sy
    rng = np.random.default_rng(0)
    ref = {"label": np.array(["a"] * 80 + ["b"] * 80), "names": ["a", "b"],
           "path": np.array([f"ref{i}" for i in range(160)]), "onset": np.zeros(160)}
    Fr = np.vstack([rng.normal(0, 1, (80, 2)), rng.normal(0, 1, (80, 2)) + [40, 0]])
    days = np.repeat(np.arange(7), 80)
    F = np.vstack([rng.normal(0, 1, (560, 2)) + np.column_stack([0.8 * days, np.zeros(560)]),  # a drifts right
                   rng.normal(0, 1, (80, 2)) + [40, 0],      # b, as labelled
                   rng.normal(0, 0.4, (40, 2)) + [0, 5]])    # a new sound, next to where a started
    t = pd.DataFrame({"path": [f"s{i}" for i in range(len(F))], "onset": np.zeros(len(F))})
    cl = np.r_[np.zeros(560, int), np.ones(80, int), np.full(40, 2)]
    typ0, how0, *_ = sy._assign(t, F, ref, Fr, cl, min_new=15, follow=False)
    typ, how, names, _, dist = sy._assign(t, F, ref, Fr, cl, min_new=15, follow=True)
    last = days == 6
    assert (how0[:560][last] == 4).mean() > 0.8  # far from the user's examples without following
    assert (typ[:560][last] == names.index("a")).mean() > 0.95 and (how[:560][last] == 5).mean() > 0.8
    assert (typ[560:640] == names.index("b")).all()
    assert names[-1] == "new 1" and (typ[640:] == len(names) - 1).all()  # the new sound is not followed into a
    assert dist[:560][last].mean() > dist[:560][days == 0].mean() * 3  # the drift shows in the distance


def test_merge_suggestions_find_a_split_syllable():
    """Bouts X Y Z, with X split at random into types 0 and 1: 0 and 1 sound alike (each other's
    neighbours) and sit in the same place (after the start, before Y), so they are suggested; Y
    and Z, though always next to each other, sound different and are not."""
    from chirpwatcher import syllables as sy
    rng = np.random.default_rng(0)
    rows = []
    for b in range(60):
        for j, kind in enumerate("XYZ"):
            ty = int(rng.integers(0, 2)) if kind == "X" else {"Y": 2, "Z": 3}[kind]
            rows.append({"bout": b, "onset": float(j), "type": ty})
    t = pd.DataFrame(rows)
    ty = t["type"].to_numpy()
    pools = {0: np.flatnonzero(ty <= 1), 1: np.flatnonzero(ty <= 1), 2: np.flatnonzero(ty == 2), 3: np.flatnonzero(ty == 3)}
    nbr = np.stack([rng.choice(pools[c], 10) for c in ty])
    got = sy.merge_suggestions(t, nbr)
    assert [(r["a"], r["b"]) for r in got] == [(0, 1)]
    assert got[0]["sound"] > 0.3 and got[0]["context"] > 0.9
    assert sy.merge_suggestions(t, None) == [] and sy.merge_suggestions(t, nbr[:5]) == []
