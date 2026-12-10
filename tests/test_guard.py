"""The recordings are never changed: everything ChirpWatcher does leaves them byte for byte as they
were, and any write aimed inside a bird's recordings (folder or archive) is refused."""
import hashlib
import os
import time
import zipfile

import numpy as np
import pytest
import soundfile as sf
import yaml

from chirpwatcher import guard
from chirpwatcher.db import Store
from chirpwatcher.exports import export_clips, write_tables
from chirpwatcher.filenames import FilenameParser
from chirpwatcher.pipeline import Processor, discover
from chirpwatcher.report import write_reports
from chirpwatcher.station import load_station

SR = 44100


def _wav(path, tones):
    x = (np.random.default_rng(0).standard_normal(SR * 3) * 1e-3).astype(np.float32)
    t = np.arange(int(0.1 * SR)) / SR
    for s in tones:
        i = int(s * SR)
        x[i:i + t.size] += 0.3 * np.sin(2 * np.pi * 3000 * t)
    sf.write(path, x, SR)


def _snapshot(*roots):
    """Every file and folder under the roots: name, size, dates and content hash."""
    out = {}
    for r in roots:
        items = [r] + sorted(r.rglob("*")) if r.is_dir() else [r]
        for p in items:
            st = p.stat()
            out[str(p)] = (p.is_dir(), st.st_size, st.st_mtime_ns,
                           None if p.is_dir() else hashlib.sha256(p.read_bytes()).hexdigest())
    return out


def _station(tmp_path, data, arc):
    st = tmp_path / "station" / "station.yaml"
    st.parent.mkdir()
    st.write_text(yaml.safe_dump({"output_root": "out", "defaults": {"perch": {"enabled": False},
                                                                      "watch": {"settle_seconds": 0}},
                                  "birds": [{"name": "A", "root": str(data)}, {"name": "B", "root": str(arc)}]}))
    return load_station(st)


@pytest.fixture
def setup(tmp_path):
    data = tmp_path / "rec" / "A"
    (data / "day_0").mkdir(parents=True)
    _wav(data / "day_0" / "bird1_1784199905829_20260716_130505_829.wav", [0.5, 1.0])
    _wav(data / "day_0" / "bird1_1784286305829_20260717_080505_829.wav", [1.0])
    arc = tmp_path / "rec" / "B.zip"
    with zipfile.ZipFile(arc, "w") as z:
        z.write(data / "day_0" / "bird1_1784199905829_20260716_130505_829.wav", "B/day_0/x_1784199905829_20260716_130505_829.wav")
    old = time.time() - 3600
    for p in [*data.rglob("*"), data, arc]:
        os.utime(p, (old, old))
    return data, arc, _station(tmp_path, data, arc)


def test_a_full_run_leaves_the_recordings_untouched(setup, tmp_path):
    data, arc, st = setup
    before = _snapshot(data, arc)
    for name in ("A", "B"):
        cfg = st.config_for(st.get(name))
        store = Store(cfg.db_path)
        assert discover(cfg, store, FilenameParser(cfg, cfg["watch"]["roots"])) >= 1
        Processor(cfg, store).run(progress=False)
        write_reports(cfg, store)  # also writes the tables (days.csv, bouts.csv)
        export_clips(cfg, store, cfg.output_dir / "clips")
        store.close()
    assert _snapshot(data, arc) == before
    assert not list((tmp_path / "rec").rglob("*.sqlite")) and not list((tmp_path / "rec").rglob("*.html"))


def test_writes_inside_recordings_are_refused(setup, tmp_path):
    data, arc, st = setup
    cfg = st.config_for(st.get("A"))
    for p in (data, data / "day_0" / "x.wav", data / "new" / "deeper", arc, str(arc) + "/B/day_0/y.wav"):
        with pytest.raises(guard.DataWriteRefused):
            guard.refuse(p, cfg)
    # bird A's writes are refused in bird B's recordings too (every bird of the station is protected)
    with pytest.raises(guard.DataWriteRefused):
        guard.refuse(arc)
    guard.refuse(tmp_path / "rec" / "elsewhere.txt")      # next to them is fine
    guard.refuse(st.config_for(st.get("A")).output_dir)  # and the output folder
    with pytest.raises(guard.DataWriteRefused):
        Store(data / "chirpwatcher.sqlite")
    before = _snapshot(data, arc)
    store = Store(cfg.db_path)
    discover(cfg, store, FilenameParser(cfg, cfg["watch"]["roots"]))
    with pytest.raises(guard.DataWriteRefused):
        export_clips(cfg, store, data / "clips")
    with pytest.raises(guard.DataWriteRefused):
        write_tables(cfg, store.files_df(), store.files_df().iloc[:0], data)
    store.close()
    assert _snapshot(data, arc) == before


def test_station_with_output_inside_recordings_is_not_saved(setup, tmp_path):
    data, arc, st = setup
    st.get("A")["output"] = str(data / "out")
    with pytest.raises(ValueError, match="inside a bird's recordings"):
        st.save()
    st.get("A").pop("output")
    st.defaults.setdefault("song", {}).setdefault("reference", {})["species_dir"] = str(data / "lib")
    with pytest.raises(ValueError, match="species song library"):
        st.save()
    st.defaults["song"]["reference"]["species_dir"] = ""
    st.save()
    with pytest.raises(ValueError, match="station file"):
        st.save(data / "station.yaml")
    assert not (data / "station.yaml").exists()
