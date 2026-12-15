"""The clip chooser (off-screen): playing parts of a spectrogram. Skipped without PyQt5."""
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("PyQt5")
pytest.importorskip("PyQt5.QtMultimedia")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import QPoint, Qt  # noqa: E402
from PyQt5.QtTest import QTest  # noqa: E402
from PyQt5.QtWidgets import QApplication, QMessageBox, QWidget  # noqa: E402

from chirpwatcher.config import load_config  # noqa: E402
from chirpwatcher.gui import clips  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class Field:
    def __init__(self, v=None):
        self.v = list(v or [])

    def get(self):
        return self.v


class Page(QWidget):
    def __init__(self, refs=None):
        super().__init__()
        self.f_ref = Field(refs)
        self.used = []

    def use_reference_folder(self, folder, saved):
        self.used.append((Path(folder), saved))


def _cfg(tmp_path):
    cfg = load_config(None)
    cfg["output_dir"] = str(tmp_path / "out")
    return cfg


def _wav(path: Path, seconds: float = 10.0, sr: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * sr)) / sr
    sf.write(path, (0.1 * np.sin(2 * np.pi * 2000 * t)).astype(np.float32), sr)
    return path


@pytest.fixture
def chooser(app, tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: QMessageBox.Ok)
    page = Page()
    dlg = clips.ClipChooser(page, _cfg(tmp_path), "ZF1")
    played = []
    monkeypatch.setattr(dlg, "play", lambda clip, img=None, a=0.0, b=None: played.append((clip, img, a, b)))
    dlg.played = played
    yield dlg
    dlg.close()


def _thumbs(dlg):
    while dlg.thumb_timer.isActive():
        dlg._next_thumb()


def test_click_and_drag_on_a_spectrogram_play_from_a_point_or_a_part(chooser, tmp_path):
    rec = _wav(tmp_path / "rec.wav")
    chooser.add([clips.Clip(str(rec), 2.0, 5.0, "a window"), clips.Clip(str(rec), 7.0, 3.0, "another")])
    _thumbs(chooser)
    row = chooser.rows[1]
    img = row.img
    assert img.pixmap() is not None and img.pixmap().width() == int(3.0 * clips.PPS)
    y = img.height() // 2

    QTest.mouseClick(img, Qt.LeftButton, pos=QPoint(60, y))  # a click: play on from 1 s, row 2 current
    clip, im, a, b = chooser.played[-1]
    assert clip is row.clip and im is img and a == pytest.approx(1.0) and b is None
    assert chooser.list.currentRow() == 1 and img.sel is None

    QTest.mousePress(img, Qt.LeftButton, pos=QPoint(120, y))  # a drag, right to left: that part
    QTest.mouseMove(img, QPoint(90, y))
    QTest.mouseMove(img, QPoint(30, y))
    QTest.mouseRelease(img, Qt.LeftButton, pos=QPoint(30, y))
    clip, im, a, b = chooser.played[-1]
    assert (a, b) == (pytest.approx(0.5), pytest.approx(2.0)) and img.sel == (a, b)

    QTest.mouseClick(img, Qt.LeftButton, pos=QPoint(150, y))  # a click keeps the mark
    assert img.sel == (pytest.approx(0.5), pytest.approx(2.0)) and chooser.played[-1][2:] == (2.5, None)

    QTest.keyClick(chooser.list, Qt.Key_Return)  # Enter: the marked part again
    assert chooser.played[-1][2:] == (pytest.approx(0.5), pytest.approx(2.0))
    texts = [t for t, _ in img.menu_actions()]
    assert texts[0].startswith("Play the marked part") and "Clear the mark" in texts
    dict(img.menu_actions())["Clear the mark"]()
    assert img.sel is None
    QTest.keyClick(chooser.list, Qt.Key_Return)  # no mark: the whole clip
    assert chooser.played[-1][2:] == (0.0, None)


def test_play_reads_just_the_part(app, tmp_path, monkeypatch):
    dlg = clips.ClipChooser(Page(), _cfg(tmp_path), "ZF1")
    try:
        rec = _wav(tmp_path / "rec.wav")
        read = []
        real = clips.audio.read
        monkeypatch.setattr(clips.audio, "read", lambda p, start=0, stop=None, **k: read.append((start, stop))
                            or real(p, start=start, stop=stop, **k))
        dlg.play(clips.Clip(str(rec), 2.0, 5.0, "w"), None, 1.0, 2.5)
        assert read[-1] == (3 * 16000, int(4.5 * 16000)) and dlg.play_off == 1.0
        dlg.play(clips.Clip(str(rec), 2.0, 5.0, "w"), None, 4.0, None)  # to the clip's end
        assert read[-1] == (6 * 16000, 7 * 16000)
    finally:
        dlg.close()
