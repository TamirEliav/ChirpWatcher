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


def test_clip_names_say_where_in_the_recording():
    assert clips.parse_name("rec_01__12.35-14.80s.wav") == ("rec_01", 12.35, 14.8)
    assert clips.parse_name("rec_01__15s.wav") == ("rec_01", 15.0, None)
    assert clips.parse_name("0.812__rec_01__15s.wav") == ("rec_01", 15.0, None)  # a starter clip
    assert clips.parse_name("my song.wav") is None
    assert clips.Clip("D:/x/rec.wav", 10.0, 5.0, "").out_name() == "rec__10.00-15.00s.wav"
    assert clips.Clip("D:/ref/rec__10.00-15.00s.wav", 1.5, 2.0, "", src=("rec", 10.0)).out_name() == "rec__11.50-13.50s.wav"
    assert clips.Clip("D:/x/rec.wav", 10.0, 5.0, "").out_name("ZF1__") == "ZF1__rec__10.00-15.00s.wav"


def test_marked_part_is_what_is_saved_and_trims_the_reference(app, tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    page = Page()
    cfg = _cfg(tmp_path)
    dlg = clips.ClipChooser(page, cfg, "ZF1")
    try:
        rec = _wav(tmp_path / "rec.wav")
        dlg.add([clips.Clip(str(rec), 2.0, 5.0, "a window"), clips.Clip(str(rec), 7.0, 3.0, "another")])
        dlg.rows[0].img.set_sel((1.0, 2.5))
        assert "only this part is saved" in dlg.rows[0].txt.text() and "1 with a marked part" in dlg.count.text()
        dlg.save_reference()
        ref = Path(cfg.output_dir) / "song_reference"
        assert sorted(f.name for f in ref.glob("*.wav")) == ["rec__3.00-4.50s.wav", "rec__7.00-10.00s.wav"]
        assert sf.info(ref / "rec__3.00-4.50s.wav").duration == pytest.approx(1.5)
        assert page.used and page.used[-1][0] == ref

        # the reference itself: keep just a marked part of a clip; the whole clip is moved out, not deleted
        dlg.load_folder(ref)
        row = next(r for r in dlg.rows if Path(r.clip.path).name == "rec__7.00-10.00s.wav")
        assert row.clip.whole_file and row.clip.src == ("rec", 7.0)
        row.img.set_sel((0.5, 1.25))
        dlg.save_reference()
        assert sorted(f.name for f in ref.glob("*.wav")) == ["rec__3.00-4.50s.wav", "rec__7.50-8.25s.wav"]
        assert sf.info(ref / "rec__7.50-8.25s.wav").duration == pytest.approx(0.75)
        assert [f.name for f in (ref.parent / clips.REMOVED / ref.name).rglob("*.wav")] == ["rec__7.00-10.00s.wav"]
    finally:
        dlg.close()


def test_current_reference_in_its_list_and_as_stars_on_the_map(app, tmp_path, monkeypatch):
    from test_embedmap import _store_with_windows

    from chirpwatcher import embedmap, refclips
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    cfg, store = _store_with_windows(tmp_path, 60)
    embedmap.build(cfg, store, progress=lambda *_: None)
    store.close()

    class RefPage(Page):  # saving makes the folder the bird's reference
        def use_reference_folder(self, folder, saved):
            super().use_reference_folder(folder, saved)
            if str(folder) not in self.f_ref.v:
                self.f_ref.v.append(str(folder))

    page = RefPage()
    dlg = clips.ClipChooser(page, cfg, "ZF1")
    try:
        assert dlg.map is not None and not dlg.ref_rows and "no song reference yet" in dlg.ref_head.text()
        song = str(tmp_path / "song_01.wav")
        dlg.add([clips.Clip(song, 5.0, 5.0, "a song window")])
        dlg.save_reference()
        ref = cfg.output_dir / "song_reference"
        name = "song_01__5.00-10.00s.wav"
        assert (ref / name).exists() and (ref / refclips.EMB).exists()  # the window's embedding, no Perch run
        assert refclips.read_sources(ref)[name] == {"recording": song, "start": 5.0, "end": 10.0}

        # the list below shows it, and the map a star right on the window's own dot
        assert len(dlg.ref_rows) == 1 and not dlg.ref_rows[0].cb.isVisible() and not dlg.ref_embed.isVisibleTo(dlg)
        m = dlg.map.m
        j = int(np.flatnonzero((m["path"] == song).to_numpy() & (m["start"] == 5.0).to_numpy())[0])
        assert np.allclose(dlg.map.refs[ref / name], dlg.map.xy[j])
        assert dlg.map.ref_art is not None and "cannot be picked" in dlg.map.info.text()

        # a clip copied in by hand: listed, not on the map until embedded; then among the song windows
        _wav(ref / "by_hand.wav", 3.0)
        dlg.load_current()
        assert len(dlg.ref_rows) == 2 and dlg.ref_embed.isVisibleTo(dlg) and dlg.ref_embed.text() == "Embed 1…"
        assert set(dlg.map.refs) == {ref / name}
        from chirpwatcher.embstore import open_embeddings
        with open_embeddings(cfg.output_dir) as db:
            e = db.get(str(tmp_path / "song_03.wav"))[1][:1].astype(np.float32)
        refclips.put(cfg, {ref / "by_hand.wav": e})
        dlg.load_current()
        assert not dlg.ref_embed.isVisibleTo(dlg) and set(dlg.map.refs) == {ref / name, ref / "by_hand.wav"}
        p = dlg.map.refs[ref / "by_hand.wav"][0]
        is_song = (m["score"] > 0.5).to_numpy()
        d = np.linalg.norm(dlg.map.xy - p, axis=1)
        assert is_song[np.argsort(d)[:5]].all()

        # stars are not dots: the map's own picking is unchanged, and they can be hidden
        assert len(dlg.map.xy) == len(m)
        dlg.ref_list.setCurrentRow(1)
        assert dlg.map.ref_ring is not None
        dlg.ref_show_map.setChecked(False)
        assert dlg.map.ref_art is None and not dlg.map.refs
        dlg.ref_show_list.setChecked(False)
        assert not dlg.ref_list.isVisibleTo(dlg)
    finally:
        dlg.close()


def test_reference_clips_that_are_analysed_windows_need_no_perch(app, tmp_path):
    from test_embedmap import _store_with_windows

    from chirpwatcher import embedmap, refclips
    cfg, store = _store_with_windows(tmp_path, 60)
    embedmap.build(cfg, store, progress=lambda *_: None)
    store.close()
    ref = tmp_path / "starter"
    _wav(ref / "0.912__song_05__5s.wav", 5.0)       # a starter clip: named after its window
    _wav(ref / "song_07__0.00-2.00s.wav", 2.0)      # a part: needs Perch
    dlg = clips.ClipChooser(Page([str(ref)]), cfg, "ZF1")
    try:
        assert len(dlg.ref_rows) == 2 and dlg.ref_embed.text() == "Embed 1…"
        assert set(dlg.map.refs) == {ref / "0.912__song_05__5s.wav"} and (ref / refclips.EMB).exists()
    finally:
        dlg.close()


def test_song_bouts_in_the_list_and_from_the_map(app, tmp_path, monkeypatch):
    from test_embedmap import _store_with_windows

    from chirpwatcher import embedmap
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.Ok)
    cfg, store = _store_with_windows(tmp_path, 60)
    embedmap.build(cfg, store, progress=lambda *_: None)
    s1, s3 = str(tmp_path / "song_01.wav"), str(tmp_path / "song_03.wav")
    store.con.executemany("INSERT INTO bouts (path, idx, onset, offset, score) VALUES (?,?,?,?,?)",
                          [(s1, 0, 6.0, 8.5, 0.9), (s1, 1, 9.0, 9.8, 0.8), (s3, 0, 1.0, 3.0, 0.7), (s3, 1, 4.5, 7.0, 0.7)])
    store.commit()
    store.close()
    dlg = clips.ClipChooser(Page(), cfg, "ZF1")
    try:
        dlg.add([clips.Clip(s1, 5.0, 5.0, "2026-01-02 08:00:05 · w")])
        row = dlg.rows[0]
        assert row.img.bouts == [(pytest.approx(1.0), pytest.approx(3.5)), (pytest.approx(4.0), pytest.approx(4.8))]
        acts = dict(row.img.menu_actions())
        dict(acts)["Mark the song bout 6.00-8.50 s (2.5 s)"]()
        assert row.img.sel == (pytest.approx(1.0), pytest.approx(3.5)) and row.to_save().out_name() == "song_01__6.00-8.50s.wav"
        assert "Replace this clip by the whole song bout 9.00-9.80 s (0.8 s)" in acts

        # the whole list: each window becomes the bouts in it (a bout running past the window: all of it)
        dlg.add([clips.Clip(s3, 0.0, 5.0, "w")])
        dlg.rows_to_bouts()
        got = sorted((Path(r.clip.path).name, r.clip.start, round(r.clip.dur, 2)) for r in dlg.rows)
        assert got == [("song_01.wav", 6.0, 2.5), ("song_01.wav", 9.0, 0.8), ("song_03.wav", 1.0, 2.0), ("song_03.wav", 4.5, 2.5)]
        assert dlg.rows[0].clip.label.startswith("2026-01-02 08:00:06 · song bout")
        # the map circles every window a clip overlaps: song_03's bout 4.5-7 s touches both its windows
        m = dlg.map.m
        k = sorted(zip(m["path"], m["start"]))
        circled = sorted(zip(dlg.map.marked.get_offsets()[:, 0], dlg.map.marked.get_offsets()[:, 1]))
        want = [(p, st) for p, st in k if (p, st) in {(s1, 5.0), (s3, 0.0), (s3, 5.0)}]
        assert len(circled) == len(want) == 3

        # the map adds the bouts of the windows drawn around
        dlg.clear()
        dlg.map.add_as.setCurrentIndex(1)
        idx = np.flatnonzero(m["path"].isin([s1, s3]).to_numpy())
        dlg.map.add_rows(idx)
        assert len(dlg.rows) == 4 and "4 song bouts added" in dlg.map.info.text() and "windows without a song bout: 1" in dlg.map.info.text()
    finally:
        dlg.close()


def test_the_window_can_be_maximized(app, tmp_path):
    dlg = clips.ClipChooser(Page(), _cfg(tmp_path), "ZF1")
    try:
        assert dlg.windowFlags() & Qt.WindowMaximizeButtonHint and dlg.windowFlags() & Qt.WindowMinimizeButtonHint
    finally:
        dlg.close()


def test_the_bout_map_in_the_chooser(app, tmp_path, monkeypatch):
    from test_boutmap import SpectrumModel, song_store

    from chirpwatcher import boutmap
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    cfg, store = song_store(tmp_path)
    boutmap.build(cfg, store, SpectrumModel(), progress=lambda *_: None)
    store.close()

    class RefPage(Page):
        def use_reference_folder(self, folder, saved):
            if str(folder) not in self.f_ref.v:
                self.f_ref.v.append(str(folder))

    dlg = clips.ClipChooser(RefPage(), cfg, "ZF1")
    try:
        assert dlg.map is None  # the sound map first: none built here (the bout map is)
        dlg.map_kind.setCurrentIndex(1)
        mp = dlg.map
        assert mp is not None and mp.bouts and len(mp.m) == 60 and not mp.add_as.isVisibleTo(dlg)
        assert "bout length" in [mp.colour.itemText(i) for i in range(mp.colour.count())]
        mp.colour.setCurrentText("bout length")

        c = mp._clip(0)
        r = mp.m.iloc[0]
        assert (c.path, c.start, round(c.dur, 2)) == (r["path"], r["start"], round(r["end"] - r["start"], 2))
        assert "song bout" in c.label
        song = np.flatnonzero((mp.m["score"] > 0.5).to_numpy())
        mp.n_add.setValue(3)
        mp.add_rows(song)
        assert len(dlg.rows) == 3 and "3 bouts added" in mp.info.text()
        assert len(mp.marked.get_offsets()) == 3  # each bout circles its own dot

        # saved as the reference: a star right on its dot, no Perch needed
        for row in dlg.rows[1:]:
            row.cb.setChecked(False)
        dlg.save_reference()
        f = next((cfg.output_dir / "song_reference").glob("*.wav"))
        j = int(np.flatnonzero((mp.m["path"] == dlg.rows[0].clip.path).to_numpy())[0])
        assert np.allclose(mp.refs[f], mp.xy[j:j + 1])

        dlg.map_kind.setCurrentIndex(0)  # back: no sound map built in this test
        assert dlg.map is None
    finally:
        dlg.close()
