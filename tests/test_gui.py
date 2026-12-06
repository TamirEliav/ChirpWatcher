"""GUI smoke tests (off-screen). Skipped when PyQt5 is not installed."""
import os

import pytest
import yaml

pytest.importorskip("PyQt5")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication  # noqa: E402

from chirpwatcher.config import load_config  # noqa: E402
from chirpwatcher.gui.main import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _write_cfg(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump({
        "watch": {"roots": [str(tmp_path / "data")], "poll_seconds": 17},
        "output_dir": "out",
        "song": {"threshold": 0.55, "reference": {"by_source": {"24250": [str(tmp_path / "songs")]}}},
        "tier1": {"band_hz": [400, 9000]},
    }))
    return p


def test_settings_roundtrip_and_save(app, tmp_path, monkeypatch):
    monkeypatch.setattr("chirpwatcher.gui.main.QSettings.setValue", lambda *a: None)
    p = _write_cfg(tmp_path)
    w = MainWindow(str(p))
    original = dict(load_config(p))
    assert w.settings.collect(w.base) == original  # loading then collecting changes nothing
    assert not w.dirty

    w.settings.fields["watch.poll_seconds"].set(42)
    w.settings.fields["song.threshold"].set(None)
    w._changed()
    assert w.dirty
    assert w.save()
    again = load_config(p)
    assert again["watch"]["poll_seconds"] == 42
    assert again["song"]["threshold"] is None
    assert again["song"]["reference"]["by_source"] == {"24250": [str(tmp_path / "songs")]}
    assert again["tier1"]["band_hz"] == [400, 9000]
    w.close()


def test_run_tab_without_output(app, tmp_path, monkeypatch):
    monkeypatch.setattr("chirpwatcher.gui.main.QSettings.setValue", lambda *a: None)
    w = MainWindow(str(_write_cfg(tmp_path)))
    w.run_tab.refresh()
    w.run_tab.refresh_table()
    assert "Not running" in w.run_tab.state.text()
    assert w.run_tab.btn_start.isEnabled() and not w.run_tab.btn_stop.isEnabled()
    w.dirty = False
    w.close()
