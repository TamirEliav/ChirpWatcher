"""Recordings read in place from .7z / .zip archives."""
import lzma
import os
import shutil
import struct
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from chirpwatcher import archives, audio
from chirpwatcher.config import load_config
from chirpwatcher.db import Store
from chirpwatcher.filenames import FilenameParser
from chirpwatcher.pipeline import Processor, discover, iter_audio_files

SR = 32000
NAMES = ["bird1_1784199905829_20260716_130505_829.wav", "bird1_1784286305829_20260717_080505_829.wav",
         "bird1_1784286405829_20260717_080645_829.wav"]


def _wavs(folder: Path) -> dict[str, bytes]:
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for k, n in enumerate(NAMES):
        x = (np.random.default_rng(k).standard_normal(SR * (2 + k)) * 0.05).astype(np.float32)
        sub = folder / f"day{k}"
        sub.mkdir(exist_ok=True)
        sf.write(sub / n, x, SR, subtype="PCM_16")
        out[f"day{k}/{n}"] = (sub / n).read_bytes()
    return out


def _num(v: int) -> bytes:
    for n in range(9):
        if n == 8 or v < (1 << (8 * n + 7 - n)):
            first = ((0xFF00 >> n) & 0xFF) | (v >> (8 * n) if n < 8 else 0)
            return bytes([first]) + (v & ((1 << (8 * n)) - 1)).to_bytes(n, "little")


def _make_7z(path: Path, files: dict[str, bytes]):
    """Non-solid 7z, one Delta(2)+LZMA2 block per file, plain (unencoded) header."""
    packs = [lzma.compress(d, format=lzma.FORMAT_RAW, filters=[
        {"id": lzma.FILTER_DELTA, "dist": 2}, {"id": lzma.FILTER_LZMA2, "preset": 1}]) for d in files.values()]
    h = bytearray(b"\x01\x04")
    h += b"\x06" + _num(0) + _num(len(packs)) + b"\x09" + b"".join(_num(len(p)) for p in packs) + b"\x00"
    h += b"\x07\x0b" + _num(len(packs)) + b"\x00"
    for _ in packs:  # coder 0: Delta (dist 2), coder 1: LZMA2 (16 MiB dict); Delta reads LZMA2's output
        h += _num(2) + b"\x21\x03" + _num(1) + b"\x01" + b"\x21\x21" + _num(1) + bytes([24]) + _num(0) + _num(1)
    h += b"\x0c" + b"".join(_num(len(d)) + _num(len(d)) for d in files.values()) + b"\x00"
    h += b"\x00"
    names = b"".join(n.encode("utf-16-le") + b"\x00\x00" for n in files)
    h += b"\x05" + _num(len(files)) + b"\x11" + _num(len(names) + 1) + b"\x00" + names + b"\x00"
    h += b"\x00"
    body = b"".join(packs)
    start = struct.pack("<QQI", len(body), len(h), 0)
    path.write_bytes(b"7z\xbc\xaf\x27\x1c\x00\x04" + struct.pack("<I", 0) + start + body + bytes(h))


def _seven_zip():
    for p in (shutil.which("7z"), r"C:\Program Files\7-Zip\7z.exe"):
        if p and os.path.isfile(p):
            return p
    return None


def _check(archive: Path, files: dict[str, bytes], prefix=""):
    found = {archives.split(v)[1]: v for v, _, _ in archives.walk(archive)}
    assert sorted(found) == sorted(prefix + n for n in files)
    for n, data in files.items():
        v = found[prefix + n]
        assert archives.read_bytes(v) == data
        assert archives.stat(v)[0] == len(data)
        assert archives.read_head(v, 100) == data[:100]
        i = audio.info(v)
        assert i["samplerate"] == SR and i["channels"] == 1 and i["frames"] == (len(data) - 44) // 2
        x, sr = audio.load_mono(v)
        assert sr == SR and x.size == i["frames"]


def test_hand_built_7z(tmp_path):
    files = _wavs(tmp_path / "src")
    _make_7z(tmp_path / "rec.7z", files)
    _check(tmp_path / "rec.7z", files)


def test_zip_deflated_and_stored(tmp_path):
    files = _wavs(tmp_path / "src")
    with zipfile.ZipFile(tmp_path / "rec.zip", "w") as z:
        for k, (n, d) in enumerate(files.items()):
            z.writestr("bird/" + n, d, compress_type=zipfile.ZIP_STORED if k == 1 else zipfile.ZIP_DEFLATED)
    _check(tmp_path / "rec.zip", files, prefix="bird/")


@pytest.mark.skipif(_seven_zip() is None, reason="7-Zip not installed")
@pytest.mark.parametrize("solid", ["off", "on"])
def test_real_7z(tmp_path, solid):
    files = _wavs(tmp_path / "bird")
    a = tmp_path / f"rec_{solid}.7z"
    subprocess.run([_seven_zip(), "a", "-bd", "-y", f"-ms={solid}", "-m0=Delta:2", "-m1=LZMA2", str(a), "bird"],
                   cwd=tmp_path, check=True, capture_output=True)
    _check(a, files, prefix="bird/")


def test_scan_reads_recordings_inside_an_archive(tmp_path):
    files = _wavs(tmp_path / "src")
    data = tmp_path / "data"
    data.mkdir()
    with zipfile.ZipFile(data / "bird1.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for n, d in files.items():
            z.writestr(n, d)
    old = time.time() - 60
    os.utime(data / "bird1.zip", (old, old))
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump({"watch": {"roots": [str(data)], "settle_seconds": 0},
                                        "output_dir": "out", "perch": {"enabled": False}}))
    cfg = load_config(cfg_path)
    assert len(iter_audio_files(cfg)) == 3
    store = Store(cfg.db_path)
    parser = FilenameParser(cfg["filenames"], cfg["watch"]["roots"])
    assert discover(cfg, store, parser) == 3
    assert discover(cfg, store, parser) == 0
    stats = Processor(cfg, store).run(progress=False)
    assert stats["t1"] == 3 and stats["errors"] == 0
    df = store.files_df()
    assert df["error"].isna().all()
    assert all(".zip" + os.sep in p for p in df["path"])
    assert sorted(df["duration"].round(3)) == [2.0, 3.0, 4.0]
    store.close()


def test_archive_acts_as_a_folder_named_without_suffix():
    from chirpwatcher.filenames import _label
    assert _label("BF_25-127.7z") == "BF_25-127" and _label("box.ZIP") == "box" and _label("day1") == "day1"
