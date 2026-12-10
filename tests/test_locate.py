"""A bird analysed on one PC, its data compressed and moved, its output folder copied, its settings
imported on another station: nothing is taken for new, recordings are read where they are now."""
import os
import shutil
import time
import zipfile

import numpy as np
import soundfile as sf
import yaml

from chirpwatcher import audio, locate
from chirpwatcher.birdfile import export_bird, import_bird, read_bird_file
from chirpwatcher.db import Store
from chirpwatcher.filenames import FilenameParser
from chirpwatcher.pipeline import discover
from chirpwatcher.report import recordings_data
from chirpwatcher.station import load_station

NAMES = ["1784897916320_20260724_145836_320_BF_X.wav", "1784897949237_20260724_145909_237_BF_X.wav",
         "1784984316320_20260725_145836_320_BF_X.wav"]


def _recordings(folder):
    sr = 16000
    for i, n in enumerate(NAMES):
        d = folder / ("day_0" if i < 2 else "day_1")
        d.mkdir(parents=True, exist_ok=True)
        sf.write(d / n, (np.sin(np.arange(sr) * (0.1 + i / 10)) * 0.2).astype(np.float32), sr)


def _station(path, birds=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"output_root": "out", "birds": list(birds)}), encoding="utf-8")
    return load_station(path)


def _discover(st, name):
    cfg = st.config_for(st.get(name))
    cfg["watch"]["settle_seconds"] = 0
    store = Store(cfg.db_path)
    n = discover(cfg, store, FilenameParser(cfg, cfg["watch"]["roots"]))
    return cfg, store, n


def test_bird_moves_to_another_station_with_its_data_in_an_archive(tmp_path):
    # PC A: the bird's recordings in a folder, analysed
    rec = tmp_path / "pcA" / "rec" / "BF_X"
    _recordings(rec)
    a = _station(tmp_path / "pcA" / "station.yaml",
                 [{"name": "BF_X", "root": str(rec), "species": "bengalese finch",
                   "reference": ["out/BF_X/song_reference"], "threshold": 0.4, "ref_date": "2026-07-20"}])
    (a.bird_dir(a.get("BF_X")) / "song_reference").mkdir(parents=True)
    cfg, store, n = _discover(a, "BF_X")
    assert n == 3
    analysed = sorted(store.paths())
    for p in analysed:
        store.save_t1(p, {"sound_sec": 1.0})
    store.commit()
    store.close()
    f = export_bird(a, "BF_X")
    assert f == a.bird_dir(a.get("BF_X")) / "bird_settings.yaml"
    assert read_bird_file(f)["bird"]["reference"] == ["<output>/song_reference"]

    # the data compressed (with its top folder) and taken away; the output folder copied to PC B
    arc = tmp_path / "pcB" / "data" / "BF_X.zip"
    arc.parent.mkdir(parents=True)
    with zipfile.ZipFile(arc, "w") as z:
        for q in sorted(rec.rglob("*.wav")):
            z.write(q, "BF_X/" + q.relative_to(rec).as_posix())
    shutil.rmtree(tmp_path / "pcA" / "rec")
    b = _station(tmp_path / "pcB" / "station.yaml")
    shutil.copytree(a.bird_dir(a.get("BF_X")), b.root_dir / "BF_X")
    locate.clear()  # a fresh process on PC B

    bird, notes = import_bird(b, read_bird_file(b.root_dir / "BF_X"), root=str(arc))
    b.save()
    assert bird["reference"] == ["out/BF_X/song_reference"] and bird["threshold"] == 0.4
    assert any("3 analysed recordings found in their new place" in n for n in notes), notes

    locate.clear()
    b = load_station(tmp_path / "pcB" / "station.yaml")
    cfg, store, n = _discover(b, "BF_X")
    assert n == 0 and sorted(store.paths()) == analysed      # nothing new, saved paths untouched
    assert audio.info(analysed[0])["samplerate"] == 16000     # read from the archive
    data, idx = recordings_data(b.root_dir / "BF_X" / "reports", analysed, cfg["watch"]["roots"])
    assert set(idx) == set(analysed) and "0:BF_X/day_0/" in data["data"]
    # a new recording in the archive's place is analysed as new
    with zipfile.ZipFile(arc, "a") as z:
        z.writestr("BF_X/day_2/1785070716320_20260726_145836_320_BF_X.wav", _wav_bytes())
    os.utime(arc, (time.time() - 100, time.time() - 100))  # settled
    store.close()
    locate.clear()
    cfg, store, n = _discover(b, "BF_X")
    assert n == 1 and len(store.paths()) == 4
    store.close()


def _wav_bytes():
    import io
    buf = io.BytesIO()
    sf.write(buf, np.zeros(1600, np.float32), 16000, format="WAV")
    return buf.getvalue()


def test_unrelated_root_does_not_reanalyse_everything(tmp_path, capsys):
    rec = tmp_path / "rec" / "BF_X"
    _recordings(rec)
    st = _station(tmp_path / "station.yaml", [{"name": "BF_X", "root": str(rec)}])
    _, store, n = _discover(st, "BF_X")
    assert n == 3
    store.close()
    other = tmp_path / "other" / "BF_Y"  # recordings with other names
    other.mkdir(parents=True)
    sf.write(other / "1790000000000_20260901_100000_000_BF_Y.wav", np.zeros(1600, np.float32), 16000)
    st.get("BF_X")["root"] = str(other)
    locate.clear()
    _, store, n = _discover(st, "BF_X")
    assert n == 0 and len(store.paths()) == 3
    assert "none of its 3 analysed recordings" in capsys.readouterr().out
    store.close()
