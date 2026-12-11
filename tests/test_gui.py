"""GUI smoke tests (off-screen). Skipped when PyQt5 is not installed."""
import json
import os

import pytest
import yaml

pytest.importorskip("PyQt5")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication, QMessageBox  # noqa: E402

from chirpwatcher.gui.main import MainWindow  # noqa: E402
from chirpwatcher.station import load_station  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def no_prefs(monkeypatch):
    monkeypatch.setattr("chirpwatcher.gui.main.QSettings.setValue", lambda *a: None)
    monkeypatch.setattr("chirpwatcher.gui.main.QSettings.value", lambda *a, **k: None)


def _write_station(tmp_path):
    p = tmp_path / "station.yaml"
    p.write_text(yaml.safe_dump({
        "output_root": "out",
        "defaults": {"watch": {"poll_seconds": 17}, "tier1": {"band_hz": [400, 9000]}},
        "birds": [
            {"name": "ZF1", "root": str(tmp_path / "data" / "ZF1"), "species": "zebra finch", "threshold": 0.55,
             "reference": [str(tmp_path / "songs")], "overrides": {"report": {"day_start_hour": 6}}},
            {"name": "NG1", "root": str(tmp_path / "data" / "NG1"), "species": "nightingale", "enabled": False},
        ],
    }))
    return p


def test_load_edit_save_station(app, tmp_path):
    p = _write_station(tmp_path)
    before = load_station(p).to_dict()
    w = MainWindow(str(p))
    assert w.list.count() == 4  # overview, defaults, two birds

    # Visiting every page without touching anything changes nothing.
    for row in range(w.list.count()):
        w.list.setCurrentRow(row)
    w.commit_page()
    assert w.station.to_dict() == before and not w.dirty

    w.select_bird("ZF1")
    page = w.bird_page
    assert page.f_thr.get() == 0.55 and page.f_species.get() == "zebra finch"
    assert page.form.checks["report.day_start_hour"].isChecked()          # its own override
    assert not page.form.checks["tier1.band_hz"].isChecked()             # inherited...
    assert page.form.fields["tier1.band_hz"].get() == [400, 9000]         # ...from the station defaults
    assert "resources.max_threads" not in page.form.fields               # station-only: not per bird

    page.form.checks["tier1.band_hz"].setChecked(True)
    page.form.fields["tier1.band_hz"].set([300, 8000])
    page.form.checks["report.day_start_hour"].setChecked(False)
    page.f_thr.set(0.4)
    assert w.dirty

    w.list.setCurrentRow(1)  # station defaults
    w.defaults_page.form.fields["watch.poll_seconds"].set(42)
    assert w.save()

    st = load_station(p)
    zf = st.get("ZF1")
    assert zf["threshold"] == 0.4
    assert zf["overrides"] == {"tier1": {"band_hz": [300, 8000]}}
    assert st.defaults["watch"]["poll_seconds"] == 42
    assert st.get("NG1")["enabled"] is False
    w.dirty = False
    w.close()


def test_enable_checkbox_and_remove(app, tmp_path, monkeypatch):
    from PyQt5.QtCore import Qt
    p = _write_station(tmp_path)
    w = MainWindow(str(p))
    ng = w.list.item(3)
    assert ng.checkState() == Qt.Unchecked
    ng.setCheckState(Qt.Checked)
    assert w.station.get("NG1").get("enabled", True) is True and w.dirty
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    w.select_bird("NG1")
    w.remove_bird()
    assert w.station.names() == ["ZF1"] and w.list.count() == 3
    w.dirty = False
    w.close()


def test_refresh_without_output(app, tmp_path):
    w = MainWindow(str(_write_station(tmp_path)))
    w.refresh()
    w.refresh_slow()
    assert "not running" in w.state.text()
    assert w.btn_start.isEnabled() and not w.btn_stop.isEnabled()
    assert w.station_page.table.rowCount() == 2
    w.close()


def test_open_old_config_as_is(app, tmp_path, monkeypatch):
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump({"watch": {"roots": [str(tmp_path / "data")]}, "output_dir": "out"}))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.No)
    w = MainWindow(str(p))
    assert w.station.legacy is not None and w.station.names() == ["config"]
    w.select_bird("config")
    assert w.bird_page.cfg().output_dir == tmp_path / "out"
    w.close()


def test_new_station_asks_first(app, tmp_path, monkeypatch):
    p = _write_station(tmp_path)
    w = MainWindow(str(p))
    asked = []
    monkeypatch.setattr("chirpwatcher.gui.main.confirm", lambda *a, **k: asked.append(a[1]) or False)
    w.new()
    assert asked == ["New station?"] and w.station.names() == ["ZF1", "NG1"] and w.path
    monkeypatch.setattr("chirpwatcher.gui.main.confirm", lambda *a, **k: True)
    w.new()
    assert w.station.names() == [] and w.path is None
    assert len(load_station(p).birds) == 2  # the file on disk is untouched
    w.close()


def test_what_opens_on_start(app, tmp_path, monkeypatch):
    from chirpwatcher.gui.main import startup_choice
    here, other = tmp_path / "here", tmp_path / "other"
    here.mkdir()
    other.mkdir()
    last = _write_station(other)
    pick = other / "picked.yaml"
    pick.write_text(last.read_text())
    assert startup_choice("empty", str(pick), str(last), here) == (None, "")
    assert startup_choice("last", None, str(last), here) == (str(last), "")
    assert startup_choice("file", str(pick), str(last), here) == (str(pick), "")
    p, note = startup_choice("file", str(here / "gone.yaml"), str(last), here)
    assert p is None and "not there" in note
    # station.yaml in the start folder; without one, the last station used (and a note saying so)
    p, note = startup_choice("station", None, str(last), here)
    assert p == str(last) and "No station.yaml" in note
    own = _write_station(here)
    assert startup_choice("station", None, str(last), here) == (str(own), "")
    assert startup_choice(None, None, None, here) == (str(own), "")  # the default: station.yaml here
    assert startup_choice("last", None, None, here)[0] is None
    # the window follows the saved choice when no file is given, and a given file wins
    prefs = {"start_mode": "file", "start_file": str(pick), "last_config": str(last)}
    monkeypatch.setattr("chirpwatcher.gui.main.QSettings.value", lambda self, k, *a, **kw: prefs.get(k))
    monkeypatch.chdir(here)
    w = MainWindow(None)
    assert w.path == str(pick.resolve()) and w.start_actions["file"].isChecked()
    assert str(pick) in w.start_actions["file"].text()
    w.close()
    w = MainWindow(str(last))
    assert w.path == str(last.resolve())
    w.close()
    prefs["start_mode"] = "empty"
    w = MainWindow(None)
    assert w.path is None and w.list.count() == 2  # overview and defaults only
    w.close()


def test_recent_stations(app, tmp_path, monkeypatch):
    from chirpwatcher.gui.main import RECENT_N, recent_add, recent_read
    assert recent_read(None) == [] and recent_read("not json") == [] and recent_read('{"a": 1}') == []
    files = [str((tmp_path / f"s{i}.yaml").resolve()) for i in range(RECENT_N + 2)]
    r = []
    for f in files:
        r = recent_add(r, f)
    assert r[0] == files[-1] and len(r) == RECENT_N  # newest first, at most RECENT_N
    r = recent_add(r, files[-3].upper() if os.name == "nt" else files[-3])
    assert len(r) == RECENT_N and len({os.path.normcase(f) for f in r}) == RECENT_N  # the same file once
    # the window: opening or saving puts the station first; the menu lists those still there
    prefs = {}
    monkeypatch.setattr("chirpwatcher.gui.main.QSettings.value", lambda self, k, *a, **kw: prefs.get(k))
    monkeypatch.setattr("chirpwatcher.gui.main.QSettings.setValue", lambda self, k, v: prefs.__setitem__(k, v))
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    sa, sb = _write_station(a), _write_station(b)
    w = MainWindow(str(sa))
    w.load(str(sb))
    assert recent_read(prefs["recent"]) == [str(sb.resolve()), str(sa.resolve())]
    assert prefs["last_config"] == str(sb.resolve())
    prefs["recent"] = json.dumps([str(sb.resolve()), str(tmp_path / "gone.yaml"), str(sa.resolve())])
    w._recent_menu_update()
    items = [x for x in w.recent_menu.actions() if x.isCheckable()]
    assert [x.toolTip() for x in items] == [str(sb.resolve()), str(sa.resolve())]  # the missing one dropped
    assert items[0].isChecked() and not items[1].isChecked()  # the open one is ticked
    items[1].trigger()
    assert w.path == str(sa.resolve()) and recent_read(prefs["recent"])[0] == str(sa.resolve())
    w.close()


def test_theme_dark_and_back(app):
    from PyQt5.QtGui import QPalette
    from chirpwatcher.gui import theme
    light = app.palette().color(QPalette.Window).lightness()
    assert theme.apply("dark", app) and theme.is_dark()
    assert app.palette().color(QPalette.Window).lightness() < 80
    assert theme.mpl_colors()["face"] != "white"
    assert not theme.apply("light", app) and not theme.is_dark()
    assert app.palette().color(QPalette.Window).lightness() == light


def test_report_pages_have_the_theme_switch():
    from chirpwatcher.report import CSS, THEME_JS, _page
    page = _page("t", "<p>x</p>")
    assert THEME_JS in page and page.index(THEME_JS) < page.index("plotly.min.js")  # before the page is drawn
    assert ":root[data-theme=dark]" in CSS and "cw-theme" in THEME_JS
