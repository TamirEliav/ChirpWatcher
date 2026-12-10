"""Station (multi-bird) config, per-bird lock, and the shared watcher without Perch."""
import os
import time
import subprocess
from pathlib import Path
import sys

import pytest
import yaml

from chirpwatcher import runtime
from chirpwatcher.cli import main as cli
from chirpwatcher.station import Station, bird_from_config, load_station
from chirpwatcher.watcher import Watcher
from test_pipeline import _wav


def _station(tmp_path, **bird_extra):
    for b in ("ZF1", "BF1"):
        d = tmp_path / "data" / b / "2026-07-16"
        d.mkdir(parents=True)
        _wav(d / f"{b}_1784199905829_20260716_130505_829.wav", [0.5, 1.0])
        _wav(d / f"{b}_1784286305829_20260717_080505_829.wav", [])
    data = {
        "output_root": "out",
        "defaults": {"perch": {"enabled": False}, "watch": {"settle_seconds": 0},
                     "resources": {"max_threads": 3}},
        "birds": [
            {"name": "ZF1", "root": "data/ZF1", "species": "zebra finch", "threshold": 0.42,
             "reference": ["songs/ZF1"], **bird_extra},
            {"name": "BF1", "root": str(tmp_path / "data" / "BF1"), "species": "bengalese finch",
             "overrides": {"tier1": {"band_hz": [400, 9000]}, "resources": {"max_threads": 99}}},
        ],
    }
    p = tmp_path / "station.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


def test_bird_configs(tmp_path):
    st = load_station(_station(tmp_path))
    zf, bf = (st.config_for(b) for b in st.birds)
    assert zf.bird == "ZF1" and zf.output_dir == tmp_path / "out" / "ZF1"
    assert zf["watch"]["roots"] == [str(tmp_path / "data" / "ZF1")]  # relative to the station file
    assert zf["perch"]["target_labels"] == ["Taeniopygia guttata"]
    assert zf["song"]["threshold"] == 0.42
    assert zf["song"]["reference"]["default"] == [str(tmp_path / "songs" / "ZF1")]
    assert zf["filenames"]["source"] == "root"            # station default: bird id = its folder
    assert bf["perch"]["target_labels"] == ["Lonchura striata"]
    assert bf["tier1"]["band_hz"] == [400, 9000]          # per-bird override
    assert bf["resources"]["max_threads"] == 3            # station-only: override ignored
    assert bf["song"]["threshold"] is None
    assert st.index_path == tmp_path / "out" / "index.html"


def test_save_roundtrip_and_validation(tmp_path):
    p = _station(tmp_path)
    st = load_station(p)
    st.get("BF1")["enabled"] = False
    st.save()
    again = load_station(p)
    assert [b["name"] for b in again.select()] == ["ZF1"]
    assert again.get("ZF1")["threshold"] == 0.42
    assert again.select(["ZF1,BF1"]) == [again.get("ZF1"), again.get("BF1")]
    with pytest.raises(SystemExit):
        again.select(["nobody"])
    with pytest.raises(ValueError):
        Station({"birds": [{"name": "bad/name", "root": "x"}]})
    with pytest.raises(ValueError):
        Station({"birds": [{"name": "a", "root": "x", "thresold": 0.4}]})  # typo -> error, not silently ignored


def test_legacy_config_is_a_one_bird_station(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump({"watch": {"roots": [str(tmp_path / "data")]}, "output_dir": "outx"}))
    st = load_station(p)
    assert st.legacy is not None and len(st.birds) == 1
    cfg = st.config_for(st.birds[0])
    assert cfg.output_dir == tmp_path / "outx" == st.root_dir
    assert cfg.bird is None  # reports and messages look as before


def test_import_old_config(tmp_path):
    old = tmp_path / "NG_1.yaml"
    old.write_text(yaml.safe_dump({
        "watch": {"roots": [str(tmp_path / "data" / "NG_1")], "settle_seconds": 0},
        "output_dir": "output_NG_1",
        "filenames": {"source": "root"},
        "perch": {"target_labels": ["Luscinia megarhynchos", "Luscinia luscinia"]},
        "resources": {"max_threads": 10},
        "song": {"threshold": 0.4, "reference": {"by_source": {"NG_1": ["clips/NG_1"]}}},
        "tier1": {"gate_min_sound_sec": 0.2},
    }))
    st = Station({"output_root": "out"}, tmp_path / "station.yaml")
    b = bird_from_config(old, st)
    assert b["name"] == "NG_1" and b["species"] == "nightingale" and b["threshold"] == 0.4
    assert b["reference"] == ["clips/NG_1"]
    assert Path(b["output"]) == tmp_path / "output_NG_1"    # keeps its database: nothing re-analysed
    assert b["overrides"] == {"watch": {"settle_seconds": 0}, "tier1": {"gate_min_sound_sec": 0.2}}


def test_bird_lock(tmp_path):
    d = tmp_path / "bird"
    assert runtime.try_hold_bird(d, "scan")
    assert runtime.try_hold_bird(d, "scan")  # same process: re-entrant
    assert runtime.bird_holder(d) == (os.getpid(), "scan")
    runtime.release_bird(d)
    assert runtime.bird_holder(d) is None
    (d / "busy.lock").write_text("999999 ghost")  # dead PID: stale lock is taken over
    assert runtime.try_hold_bird(d, "watcher")
    runtime.release_bird(d)


def test_watcher_round_robin_and_pause(tmp_path):
    p = _station(tmp_path)
    w = Watcher(p)
    w.sync(first=True)
    assert set(w.runs) == {"ZF1", "BF1"}
    for r in w.runs.values():
        w.discover(r)
        assert r.pending == 2
    # Another process (a tool) holds BF1: the watcher skips it and keeps going with ZF1.
    tool = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        bf = w.runs["BF1"]
        (bf.dir / "busy.lock").write_text(f"{tool.pid} rescore")
        assert w.process(w.runs["ZF1"]) == 2
        assert w.process(bf) == 0 and bf.info["state"] == "paused (rescore)"
    finally:
        tool.kill()
        tool.wait()
    assert w.process(bf) == 2 and bf.paused_for is None
    for r in w.runs.values():
        w.reports(r, force=True)
        assert (r.dir / "reports" / "index.html").exists()
        assert "All birds" in (r.dir / "reports" / "index.html").read_text(encoding="utf-8")
    page = (tmp_path / "out" / "index.html").read_text(encoding="utf-8")
    assert "ZF1" in page and "BF1" in page

    # Disabling a bird in the file takes effect at the next sync, without a restart.
    st = load_station(p)
    st.get("BF1")["enabled"] = False
    st.save()
    os.utime(p, (w.mtime + 5, w.mtime + 5))
    w.sync()
    assert set(w.runs) == {"ZF1"}
    for r in w.runs.values():
        r.close()


def test_cli_add_edit_remove(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "A").mkdir(parents=True)
    cli(["add-bird", "--name", "A", "--root", "data/A", "--species", "canary", "--output-root", "res"])
    cli(["edit-bird", "A", "--threshold", "0.4", "--disable"])
    st = load_station(tmp_path / "station.yaml")
    assert st.get("A") == {"name": "A", "root": "data/A", "species": "canary", "threshold": 0.4,
                           "enabled": False}
    assert st.root_dir == tmp_path / "res"
    cli(["birds"])
    assert "canary" in capsys.readouterr().out
    cli(["remove-bird", "A"])
    assert load_station(tmp_path / "station.yaml").birds == []


def test_ref_date_setting(tmp_path):
    st = load_station(_station(tmp_path, ref_date="2026-03-14", day_label="dph"))
    zf, bf = (st.config_for(b) for b in st.birds)
    assert zf["report"]["ref_date"] == "2026-03-14" and zf["report"]["day_label"] == "dph"
    assert bf["report"]["ref_date"] is None
    with pytest.raises(ValueError, match="not a date"):
        load_station(_station(tmp_path / "bad", ref_date="14/03/2026"))


def test_stop_now_or_after_out_of_date_reports(tmp_path, monkeypatch):
    p = _station(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    runtime.request_stop(out)
    assert runtime.stop_requested(out) and runtime.stop_wants_reports(out)
    runtime.request_stop(out, reports=False)
    assert not runtime.stop_wants_reports(out)
    assert runtime.reports_behind({"birds": {"A": {"last_processed": "2026-12-10 10:05:00",
                                                   "last_report": "2026-12-10 10:00:00"},
                                             "B": {"last_processed": "2026-12-10 09:00:00",
                                                   "last_report": "2026-12-10 10:00:00"},
                                             "C": {"state": "idle"}}}) == {"A": "2026-12-10 10:05:00"}

    # At stop, only days with new results are written, and nothing when the reports are up to date.
    import chirpwatcher.report as report
    w = Watcher(p)
    w.sync(first=True)
    r = w.runs["ZF1"]
    w.discover(r)
    w.process(r)
    import time
    time.sleep(1.1)  # (results in the same second as the last report count as new, so none is missed)
    w.reports(r, force=True)
    calls = []
    real = report.write_reports
    monkeypatch.setattr(report, "write_reports", lambda *a, **k: calls.append(k) or real(*a, **k))
    w.reports(r, catch_up=True)
    assert calls == []                                   # up to date: nothing rewritten
    time.sleep(1.1)
    r.store.con.execute("UPDATE files SET updated_at=datetime('now','localtime')")  # new results, as analysis
    r.store.con.commit()
    w.reports(r, catch_up=True)
    assert len(calls) == 1 and calls[0]["only_days"] and calls[0]["overview"]
    for x in w.runs.values():
        x.close()

    # The whole stop: "now" writes no reports, the default brings them up to date.
    for mode, expect in ((False, 0), (True, 2)):
        w = Watcher(p)
        seen = []
        monkeypatch.setattr(w, "reports", lambda r, force=False, catch_up=False, **k: seen.append(catch_up))
        monkeypatch.setattr(w, "start_reports", lambda r: None)  # (start: tested below)
        import threading
        t = threading.Thread(target=w.run)
        t.start()
        time.sleep(1.5)  # running (a stop file from before the start is cleared when it starts)
        runtime.request_stop(out, reports=mode)
        t.join(60)
        assert not t.is_alive()
        assert seen.count(True) == expect and not runtime.stop_requested(out)


def test_start_writes_only_what_changed_while_off(tmp_path, monkeypatch, capsys):
    import json
    import time

    import chirpwatcher.report as report
    p = _station(tmp_path)
    calls = []
    real = report.write_reports
    monkeypatch.setattr(report, "write_reports",
                        lambda cfg, *a, **k: calls.append((cfg.bird, k.get("only_days"))) or real(cfg, *a, **k))

    def start():
        calls.clear()
        w = Watcher(p)
        w.sync(first=True)
        for r in w.runs.values():
            w.discover(r)
            w.process(r)
        calls.clear()  # (what processing wrote on its own does not count)
        time.sleep(1.1)  # (results in the same second as a report count as new once more)
        for r in w.runs.values():
            w.start_reports(r)
        for r in w.runs.values():
            r.close()
        return sorted(calls, key=str)

    first = start()
    assert first == [("BF1", None), ("ZF1", None)]          # never written: every page
    assert start() == []                                     # nothing changed while off: nothing written

    st = load_station(p)
    db = st.config_for(st.get("ZF1")).db_path
    time.sleep(1.1)
    import sqlite3
    con = sqlite3.connect(db)
    con.execute("UPDATE files SET updated_at=datetime('now','localtime') WHERE rec_time LIKE '2026-07-16%'")
    con.commit()
    con.close()
    (bird, days), = start()                                   # results came in while off (e.g. Stop now)
    assert bird == "ZF1" and [str(d) for d in days] == ["2026-07-16"]

    f = st.config_for(st.get("BF1")).output_dir / "reports" / report.STATE
    f.write_text(json.dumps(dict(json.loads(f.read_text()), version="0.0.1")))
    assert start() == [("BF1", set())]                       # ChirpWatcher updated: the overview only

    st.get("BF1")["threshold"] = 0.77
    st.save()
    assert start() == [("BF1", None)]                        # a setting the pages show: every page
    assert "settings that change the pages" in capsys.readouterr().out


def test_start_with_reports_from_before_their_state_was_kept(tmp_path):
    import chirpwatcher.report as report
    p = _station(tmp_path)
    w = Watcher(p)
    w.sync(first=True)
    r = w.runs["ZF1"]
    w.discover(r)
    w.process(r)
    w.reports(r, force=True)
    (r.dir / "reports" / report.STATE).unlink()          # as written by an older ChirpWatcher
    old = time.time() - 3600
    os.utime(r.dir / "reports" / "index.html", (old, old))
    calls = []
    real = report.write_reports
    report.write_reports = lambda *a, **k: calls.append(k.get("only_days")) or real(*a, **k)
    try:
        w.start_reports(r)
    finally:
        report.write_reports = real
    assert calls and calls[0] is not None                # not every page: what came after + the overview
    assert report.reports_state(r.cfg)                   # and from now on it is remembered
    for x in w.runs.values():
        x.close()
