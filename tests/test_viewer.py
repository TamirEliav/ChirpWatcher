"""The report viewer: finding moved recordings, spectrograms and sound on request, nothing on disk."""
import json
import shutil
import threading
import urllib.error
import urllib.request

import numpy as np
import soundfile as sf
import yaml

from chirpwatcher.config import load_config
from chirpwatcher.db import Store
from chirpwatcher.report import write_reports
from chirpwatcher.station import load_station
from chirpwatcher.viewer import Locator, file_id, make_server


def _bird(tmp_path):
    sr = 32000
    x = (np.random.default_rng(0).standard_normal(sr * 10) * 1e-3).astype(np.float32)
    rec = tmp_path / "data" / "bird" / "day_3"
    rec.mkdir(parents=True)
    wav = rec / "bird_1784199905829_20260716_130505_829.wav"
    sf.write(wav, x, sr)
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump({"watch": {"roots": [str(tmp_path / "data" / "bird")]}, "output_dir": "out",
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
    write_reports(cfg, store)
    store.close()
    return p, cfg, wav


def test_locator_finds_moved_recordings(tmp_path):
    old = tmp_path / "old" / "data" / "bird" / "day_3" / "a.wav"
    new_root = tmp_path / "new" / "data"
    (new_root / "bird" / "day_3").mkdir(parents=True)
    (new_root / "bird" / "day_3" / "a.wav").write_bytes(b"x")
    (new_root / "bird" / "day_3" / "b.wav").write_bytes(b"x")
    loc = Locator([new_root])
    assert loc.find(str(old)) == new_root / "bird" / "day_3" / "a.wav"
    assert loc.moves  # the move is learned and tried first next time
    assert loc.find(str(old.with_name("b.wav"))).name == "b.wav"
    assert loc.find(str(old.with_name("c.wav"))) is None
    # An explicit OLD=NEW mapping, with no base folders at all.
    loc = Locator([], remaps=[(str(tmp_path / "old"), str(tmp_path / "new"))])
    assert loc.find(str(old)) is not None


def test_report_has_score_plot_and_spectrogram_switch(tmp_path):
    _, cfg, _ = _bird(tmp_path)
    idx = (cfg.output_dir / "reports" / "index.html").read_text(encoding="utf-8")
    assert "Song score over time" in idx and 'id="cwspec"' in idx and "CW_BIRD" in idx
    files = {p.name for p in (cfg.output_dir / "reports").rglob("*")}
    assert not any(n.endswith(".wav") for n in files)


def _get(port, path, headers=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def test_viewer_serves_spectrograms_and_sound(tmp_path):
    p, cfg, wav = _bird(tmp_path)
    def listing():  # SQLite's own -shm/-wal companions come and go with any reader
        return sorted(x.name for x in cfg.output_dir.rglob("*") if "sqlite-" not in x.name)
    before = listing()
    srv, viewer = make_server(load_station(p), 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        fid = file_id(str(wav))
        code, _, body = _get(port, "/api/ping")
        assert code == 200 and json.loads(body)["viewer"] == "chirpwatcher"
        code, _, body = _get(port, f"/api/file?bird=_&id={fid}")
        info = json.loads(body)
        assert code == 200 and info["found"] and not info["moved"]
        assert info["bouts"] == [[2.0, 3.0, 0.9]] and info["focus"] == [2.0, 3.0]
        code, h, body = _get(port, f"/api/spec?bird=_&id={fid}&a=1&b=4&pps=60&h=110")
        assert code == 200 and body[:4] == b"\x89PNG" and h["Content-Type"] == "image/png"
        code, h, body = _get(port, f"/api/audio?bird=_&id={fid}", {"Range": "bytes=100-199"})
        assert code == 206 and len(body) == 100 and h["Content-Range"].startswith("bytes 100-199/")
        assert _get(port, "/reports/index.html")[0] == 200
        assert _get(port, "/chirpwatcher.sqlite")[0] == 404          # only report files are served
        assert _get(port, "/api/file?bird=_&id=0000000000")[0] == 404
        assert _get(port, "/api/ping", {"Host": "evil.example:80"})[0] == 403

        # The recordings move (folder renamed): found again under the bird's recordings folder's parent.
        shutil.move(str(tmp_path / "data"), str(tmp_path / "moved_data"))
        cfg_text = p.read_text().replace(str(tmp_path / "data"), str(tmp_path / "moved_data"))
        p.write_text(cfg_text)
        viewer.load(load_station(p))
        info = json.loads(_get(port, f"/api/file?bird=_&id={fid}")[2])
        assert info["found"] and info["moved"]
        assert _get(port, f"/api/audio?bird=_&id={fid}")[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()
    assert listing() == before  # nothing written
