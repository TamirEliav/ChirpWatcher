"""End-to-end without Perch: discovery, tier 1, database, reports."""
import os
import time

import numpy as np
import soundfile as sf
import yaml

from chirpwatcher.config import load_config
from chirpwatcher.db import Store
from chirpwatcher.filenames import FilenameParser
from chirpwatcher.pipeline import Processor, discover
from chirpwatcher.report import write_reports

SR = 44100


def _wav(path, tones):
    x = (np.random.default_rng(0).standard_normal(SR * 3) * 1e-3).astype(np.float32)
    t = np.arange(int(0.1 * SR)) / SR
    for s in tones:
        i = int(s * SR)
        x[i:i + t.size] += 0.3 * np.sin(2 * np.pi * 3000 * t)
    sf.write(path, x, SR)
    old = time.time() - 60
    os.utime(path, (old, old))


def test_scan_and_report(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _wav(data / "bird1_1784199905829_20260716_130505_829.wav", [0.5, 1.0])
    _wav(data / "bird1_1784286305829_20260717_080505_829.wav", [])
    _wav(data / "24250_45517.10002000_8_13_2_46_42.wav", [])  # whole second: no fraction in ISO time
    _wav(data / "24250_45517.10002944_8_13_2_46_42.wav", [1.0])
    (data / "bird1_1784199905829_20260716_130505_829.wav.123.tmp").write_bytes(b"x")
    # A WAV still being written: header present, data missing. Recent -> retried, not flagged.
    partial = data / "bird1_1784199999999_20260716_130639_999.wav"
    full = (data / "bird1_1784286305829_20260717_080505_829.wav").read_bytes()
    partial.write_bytes(full[:2000])
    t = time.time() - 30
    os.utime(partial, (t, t))

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "watch": {"roots": [str(data)], "settle_seconds": 0},
        "output_dir": "out",
        "perch": {"enabled": False},
    }))
    cfg = load_config(cfg_path)
    store = Store(cfg.db_path)
    parser = FilenameParser(cfg["filenames"], cfg["watch"]["roots"])

    assert discover(cfg, store, parser) == 4
    assert discover(cfg, store, parser) == 0  # nothing new the second time
    stats = Processor(cfg, store).run(progress=False)
    assert stats["t1"] == 4 and stats["errors"] == 0

    df = store.files_df()
    assert df["rec_time"].notna().all()
    assert set(df["source"]) == {"bird1", "24250"}
    syl = df.sort_values("rec_time")["n_syllables"].tolist()
    assert syl == [0, 1, 2, 0]  # two 2024 SAP files, then the two Chirp days

    # Once older than the grace period, the truncated file is registered as an error.
    t = time.time() - 3600
    os.utime(partial, (t, t))
    assert discover(cfg, store, parser) == 1
    err = store.files_df().set_index("path").loc[str(partial), "error"]
    assert "truncated" in err

    out = write_reports(cfg, store)
    pages = sorted(p.name for p in out.glob("*.html"))
    assert pages == ["2024-08-13.html", "2026-07-16.html", "2026-07-17.html", "index.html"]
    assert (out / "plotly.min.js").exists()
    store.close()
