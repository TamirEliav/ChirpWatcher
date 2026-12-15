"""Choose song clips for a bird: a list of clips with spectrograms and a tick box each, filled
from a folder (starter clips, the bird's reference, the species library) or from the sound map.

Click a clip to hear it; click its spectrogram to play from that point, drag over it to play just
that part (Enter: again). A marked part is what is saved of that clip (to leave out calls or noise
next to the song). Untick what is not song, then save the ticked clips as the bird's
song reference (<output>/song_reference) and/or add them to the species library. The sound
map places the bird's analysed windows by similarity: point at a dot to see it, click to hear
it, draw around dots (lasso) or pick a cluster to add some of them to the list.

Song bouts (from the bird's database) show as green bars under each clip taken from a recording:
right-click a clip to mark a bout, or to replace a window by its whole bout; "Windows -> song
bouts" does that for the whole list, and the map can add the bouts of the windows drawn around
rather than the windows (so a reference can be just song, cut where the song starts and ends).

The map can also be the bout map (boutmap): one dot per song bout, heard from its start with the
sound around it masked, so a dot is a bout and adding it adds just that bout.

Below the list, the bird's current reference (the clips it is scored against now), to look at and
listen to; on the map, stars show where those clips land (from their Perch embeddings, kept next to
them by refclips; clips without them can be embedded from here). They cannot be picked.
"""
from __future__ import annotations

import datetime as dt
import shutil
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QSize, Qt, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel, QListWidget,
                             QListWidgetItem, QMenu, QMessageBox, QPushButton, QSpinBox, QSplitter, QVBoxLayout,
                             QWidget)

from chirpwatcher import archives, audio, refclips
from chirpwatcher.refclips import parse_name

PPS, H = 60, 90          # list thumbnails: pixels per second, height
MAX_THUMB = 30.0         # seconds of a clip shown in the list (a longer one is still saved whole)
REMOVED = "_removed_clips"


@dataclass
class Clip:
    path: str             # recording or clip file (may be inside an archive)
    start: float          # seconds
    dur: float
    label: str
    score: float = float("nan")
    whole_file: bool = False  # a clip file (copied as is), not a window of a recording
    src: tuple[str, float] | None = None  # a clip file cut from a recording: (its stem or path, where the clip starts in it)

    @property
    def key(self):
        return (self.path, round(self.start, 2))

    def out_name(self, prefix: str = "") -> str:
        """<recording>__<start>-<end>s.wav, in seconds of the recording it was cut from (a whole clip
        file keeps its name)."""
        if self.whole_file:
            return f"{prefix}{Path(self.path).stem}.wav"
        stem, t0 = (Path(self.src[0]).stem, self.src[1] + self.start) if self.src else (Path(self.path).stem, self.start)
        if prefix and stem.startswith(prefix):
            prefix = ""
        return f"{prefix}{stem}__{t0:.2f}-{t0 + self.dur:.2f}s.wav"


def spectrogram_pixmap(path: str, a: float, b: float, pps: int = PPS, height: int = H) -> QPixmap:
    from chirpwatcher.examples import spectrogram_image
    from chirpwatcher.gui import theme
    img = spectrogram_image(path, a, b, pps=pps, height=height)
    if theme.is_dark():  # dark paper, light ink
        img = img.point(lambda v: int(26 + (255 - v) * (230 - 26) / 255))
    data = img.tobytes()
    q = QImage(data, img.width, img.height, img.width, QImage.Format_Grayscale8).copy()
    return QPixmap.fromImage(q)


class Spectro(QLabel):
    """A spectrogram with a moving play line, as in the report pages' player: click it to play from
    that point (clicked), drag over it to play just that part (dragged); the part stays marked
    (sel, seconds from the left edge) until it is cleared from the right-click menu."""
    clicked = pyqtSignal(float)
    dragged = pyqtSignal(float, float)
    marked = pyqtSignal()  # sel changed

    def __init__(self):
        super().__init__()
        self.pos_s: float | None = None
        self.pps = PPS
        self.sel: tuple[float, float] | None = None
        self._down: tuple[int, tuple | None] | None = None  # press x, and the mark before it
        self.bouts: list[tuple[float, float]] = []  # song bouts, s from the left edge: green bars at the bottom
        self.extra_menu = None  # () -> more (text, function) for the right-click menu

    def set_pos(self, s: float | None):
        self.pos_s = s
        self.update()

    def set_sel(self, sel: tuple[float, float] | None):
        self.sel = sel
        self.update()
        self.marked.emit()

    def _has_image(self) -> bool:
        return self.pixmap() is not None and not self.pixmap().isNull()

    def _t(self, x: int) -> float:
        return max(0, min(x, self.pixmap().width())) / self.pps

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton or not self._has_image():
            return super().mousePressEvent(e)
        self._down = (e.x(), self.sel)
        e.accept()

    def mouseMoveEvent(self, e):
        if self._down is None:
            return super().mouseMoveEvent(e)
        x0 = self._down[0]
        if abs(e.x() - x0) >= 4:
            a, b = sorted((self._t(x0), self._t(e.x())))
            self.sel = (a, b)
            self.update()

    def mouseReleaseEvent(self, e):
        if self._down is None:
            return super().mouseReleaseEvent(e)
        x0, before = self._down
        self._down = None
        if abs(e.x() - x0) < 4:  # a click: play on from there (the mark stays)
            self.clicked.emit(self._t(e.x()))
            return
        a, b = sorted((self._t(x0), self._t(e.x())))
        if b - a < 0.02:
            self.set_sel(before)
            return
        self.set_sel((a, b))
        self.dragged.emit(a, b)

    def contextMenuEvent(self, e):
        if not self._has_image():
            return
        m = QMenu(self)
        for text, fn in self.menu_actions():
            if text is None:
                m.addSeparator()
            else:
                m.addAction(text, fn)
        if not m.isEmpty():
            m.exec_(e.globalPos())

    def menu_actions(self) -> list:
        """(text, function) for the right-click menu; None as text: a separator."""
        out = [] if self.sel is None else [
            (f"Play the marked part ({self.sel[0]:.2f}-{self.sel[1]:.2f} s)", lambda: self.dragged.emit(*self.sel)),
            ("Clear the mark", lambda: self.set_sel(None))]
        more = self.extra_menu() if self.extra_menu else []
        return out + ([(None, None)] if out and more else []) + more

    def paintEvent(self, e):
        super().paintEvent(e)
        if not self._has_image() or (self.pos_s is None and self.sel is None and not self.bouts):
            return
        p = QPainter(self)
        w = self.pixmap().width()
        for a, b in self.bouts:  # song bouts: bars along the bottom
            x0, x1 = max(0, int(a * self.pps)), min(w, int(b * self.pps))
            if x1 > x0:
                p.fillRect(x0, self.height() - 5, max(2, x1 - x0), 5, QColor(46, 160, 67, 220))
        if self.sel is not None:
            x0, x1 = int(self.sel[0] * self.pps), int(self.sel[1] * self.pps)
            p.fillRect(x0, 0, max(1, x1 - x0), self.height(), QColor(30, 136, 229, 55))
            p.setPen(QPen(QColor(30, 136, 229, 200), 1))
            p.drawLine(x0, 0, x0, self.height())
            p.drawLine(x1, 0, x1, self.height())
        if self.pos_s is not None:
            p.setPen(QPen(QColor("#1f77b4"), 2))
            x = int(self.pos_s * self.pps)
            p.drawLine(x, 0, x, self.height())
        p.end()


class ClipRow(QWidget):
    def __init__(self, clip: Clip, checked: bool = True):
        super().__init__()
        self.clip = clip
        self.cb = QCheckBox()
        self.cb.setChecked(checked)
        self.cb.setToolTip("ticked = song: keep it")
        self.img = Spectro()
        self.img.setFixedHeight(H)
        self.img.setMinimumWidth(int(min(clip.dur, MAX_THUMB) * PPS))
        self.img.setText("…")
        self.txt = QLabel(clip.label)
        self.txt.setWordWrap(True)
        self.txt.setStyleSheet("color:#777; font-size:11px")
        self.img.marked.connect(self.show_mark)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.addWidget(self.cb)
        v = QVBoxLayout()
        v.setSpacing(1)
        v.addWidget(self.img)
        v.addWidget(self.txt)
        lay.addLayout(v, 1)

    def show_mark(self):
        sel = self.img.sel
        if sel is None:
            self.txt.setText(self.clip.label)
            return
        from html import escape
        self.txt.setText(f"{escape(self.clip.label)} &middot; <b style='color:#1e88e5'>marked {sel[0]:.2f}&ndash;"
                         f"{sel[1]:.2f} s ({sel[1] - sel[0]:.2f} s): only this part is saved</b>")

    def to_save(self) -> Clip:
        """The clip as it is saved: just its marked part, if a part is marked."""
        c, sel = self.clip, self.img.sel
        if sel is None:
            return c
        a, b = max(0.0, sel[0]), min(c.dur, sel[1])
        return Clip(c.path, c.start + a, b - a, c.label, c.score, src=c.src)


class ClipChooser(QDialog):
    def __init__(self, page, cfg, bird: str | None, folder: Path | None = None):
        super().__init__(page)
        self.page, self.cfg, self.bird = page, cfg, bird
        self.setAttribute(Qt.WA_DeleteOnClose)
        # a dialog gets no maximize / minimize buttons by default (Windows): this one is worth a whole screen
        self.setWindowFlags(self.windowFlags() | Qt.WindowMaximizeButtonHint | Qt.WindowMinimizeButtonHint)
        self.setSizeGripEnabled(True)
        self.setWindowTitle(f"Choose song clips{' - ' + bird if bird else ''}")
        self.resize(1400, 860)
        self.tmp = Path(tempfile.mkdtemp(prefix="chirpwatcher_clips_"))
        self.rows: list[ClipRow] = []
        self.keys: set = set()
        self.source_folder: Path | None = None
        self._ntmp = 0

        from PyQt5.QtMultimedia import QMediaContent, QMediaPlayer
        self._content = QMediaContent
        self.player = QMediaPlayer(self)
        self.player.setNotifyInterval(40)
        self.player.positionChanged.connect(self._play_pos)
        self.playing: Spectro | None = None
        self.play_off = 0.0  # where in the clip what plays now starts (s)
        self._bout_cache: dict[str, list] = {}

        # ---------- right: the list
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self._just, self._just_t = -1, 0.0
        self.list.currentRowChanged.connect(self._row_selected)
        self.list.itemClicked.connect(lambda it: self._row_selected(self.list.row(it), click=True))
        self.count = QLabel()
        src = QHBoxLayout()
        src.addWidget(QLabel("Load:"))
        for text, fn, tip in (
                ("Starter clips", self.load_starter, "This bird's starter clips (Make starter clips first)."),
                ("This bird's reference", self.load_reference, "The clips this bird is scored against now."),
                ("Species library", self.load_species, "Song examples shared by all birds of the species.")):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            src.addWidget(b)
        b = QPushButton("Clear list")
        b.clicked.connect(self.clear)
        src.addWidget(b)
        src.addStretch()
        tick = QHBoxLayout()
        for text, v in (("Tick all", True), ("Untick all", False)):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, v=v: [r.cb.setChecked(v) for r in self.rows])
            tick.addWidget(b)
        tick.addWidget(self.count)
        tick.addStretch()
        self.btn_remove = QPushButton("Move unticked out of the folder")
        self.btn_remove.setToolTip(f"Unticked clips go to a '{REMOVED}' folder next to it (not deleted).")
        self.btn_remove.clicked.connect(self.remove_unticked)
        tick.addWidget(self.btn_remove)
        b = QPushButton("Windows → song bouts")
        b.setToolTip("Replace each clip taken from a recording by the song bout(s) in it, cut where the song starts "
                     "and ends (bouts from the bird's database). Clips without a bout stay as they are.")
        b.clicked.connect(self.rows_to_bouts)
        tick.addWidget(b)
        save = QHBoxLayout()
        b = QPushButton("Save ticked as this bird's song reference…")
        b.setDefault(True)
        b.clicked.connect(self.save_reference)
        save.addWidget(b)
        b = QPushButton("Add ticked to the species library")
        b.clicked.connect(self.save_species)
        save.addWidget(b)
        save.addStretch()
        b = QPushButton("Close")
        b.clicked.connect(self.close)
        save.addWidget(b)
        help_ = QLabel("Click a clip to hear it (arrow keys: next/previous, space: tick/untick). Click its "
                       "spectrogram to play from there, drag over it to play just that part (Enter: again; "
                       "right-click: clear the mark). "
                       "Untick everything that is not this bird's song: calls, noise, other birds. A clip with a "
                       "marked part is saved as just that part: mark the song to leave out calls or noise next "
                       "to it.")
        help_.setWordWrap(True)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addLayout(src)
        rl.addWidget(help_)
        rl.addWidget(self.list, 1)
        rl.addLayout(tick)
        rl.addLayout(save)

        # ---------- right, below: the current reference (to look at only)
        self.ref_rows: list[ClipRow] = []
        self.ref_files: list[Path] = []
        self.ref_emb: dict[Path, np.ndarray] = {}
        self.ref_sources: dict[Path, dict] = {}
        self._stems: dict | None = None
        self.ref_list = QListWidget()
        self.ref_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.ref_list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.ref_list.currentRowChanged.connect(self._ref_selected)
        self.ref_list.itemClicked.connect(lambda it: self._ref_selected(self.ref_list.row(it)))
        self.ref_head = QLabel()
        self.ref_head.setWordWrap(True)
        self.ref_head.setStyleSheet("color:#777; font-size:11px")
        self.ref_show_list = QCheckBox("list")
        self.ref_show_list.setChecked(True)
        self.ref_show_list.toggled.connect(self.ref_list.setVisible)
        self.ref_show_map = QCheckBox("on the map")
        self.ref_show_map.setChecked(True)
        self.ref_show_map.setToolTip("Stars where the reference clips land on the sound map (they cannot be picked).")
        self.ref_show_map.toggled.connect(lambda _=False: self._ref_map())
        self.ref_embed = QPushButton("Embed…")
        self.ref_embed.setToolTip("Run Perch on the reference clips that have no stored embeddings yet "
                                  "(clips copied into the folder by hand, or parts of windows), to place them on the map.")
        self.ref_embed.clicked.connect(self.embed_refs)
        self.ref_embed.hide()
        b = QPushButton("Reload")
        b.clicked.connect(self.load_current)
        rh = QHBoxLayout()
        rh.addWidget(QLabel("<b>Current reference</b>"))
        rh.addStretch()
        rh.addWidget(QLabel("Show:"))
        rh.addWidget(self.ref_show_list)
        rh.addWidget(self.ref_show_map)
        rh.addWidget(self.ref_embed)
        rh.addWidget(b)
        ref_box = QWidget()
        rb = QVBoxLayout(ref_box)
        rb.setContentsMargins(0, 4, 0, 0)
        rb.addLayout(rh)
        rb.addWidget(self.ref_head)
        rb.addWidget(self.ref_list, 1)
        rsplit = QSplitter(Qt.Vertical)
        rsplit.addWidget(right)
        rsplit.addWidget(ref_box)
        rsplit.setSizes([560, 260])

        # ---------- left: the sound map
        self.map_box = QWidget()
        self.map_lay = QVBoxLayout(self.map_box)
        self.map_lay.setContentsMargins(0, 0, 0, 0)
        self.map = None
        self.map_kind = QComboBox()
        self.map_kind.addItem("5 s windows (sound map)", "windows")
        self.map_kind.addItem("song bouts (bout map)", "bouts")
        self.map_kind.setToolTip("Sound map: the bird's analysed 5 s windows, cut at fixed times. Bout map: its "
                                 "song bouts, one dot each, heard from their start with the sound around them "
                                 "masked (built on request: it needs a Perch run).")
        self.map_kind.currentIndexChanged.connect(lambda _=0: self.load_map())
        mk = QHBoxLayout()
        mk.addWidget(QLabel("Map:"))
        mk.addWidget(self.map_kind)
        mk.addStretch()
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addLayout(mk)
        ll.addWidget(self.map_box, 1)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(rsplit)
        split.setSizes([760, 640])
        lay = QVBoxLayout(self)
        lay.addWidget(split)

        self.thumb_timer = QTimer(self)
        self.thumb_timer.timeout.connect(self._next_thumb)
        self.list.installEventFilter(self)
        self.load_map()
        if folder is not None:
            self.load_folder(folder)
        self._update_count()
        self.load_current()

    # ----------------------------------------------------------------- list --
    def add(self, clips: list[Clip], checked: bool = True) -> int:
        n = 0
        for c in clips:
            if c.key in self.keys:
                continue
            self.keys.add(c.key)
            row = ClipRow(c, checked)
            row.cb.stateChanged.connect(self._update_count)
            row.img.clicked.connect(lambda t, r=row: self._spec_play(r, t, None))
            row.img.dragged.connect(lambda a, b, r=row: self._spec_play(r, a, b))
            row.img.marked.connect(self._update_count)
            row.span = self._span(c)
            row.img.bouts = [(a, b) for a, b, *_ in self._clip_bouts(c, row.span)]
            row.img.extra_menu = lambda r=row: self._bout_menu(r)
            it = QListWidgetItem()
            it.setSizeHint(QSize(row.sizeHint().width(), H + 40))
            self.list.addItem(it)
            self.list.setItemWidget(it, row)
            self.rows.append(row)
            n += 1
        if n:
            self.thumb_timer.start(0)
        self._update_count()
        if self.map is not None:
            self.map.mark()
        return n

    def clear(self):
        self.player.stop()
        self.list.clear()
        self.rows, self.keys, self.source_folder = [], set(), None
        self._update_count()
        if self.map is not None:
            self.map.mark()

    def _next_thumb(self):
        for r in self.rows + self.ref_rows:
            if r.img.pixmap() is None or r.img.pixmap().isNull():
                c = r.clip
                try:
                    r.img.setPixmap(spectrogram_pixmap(c.path, c.start, c.start + min(c.dur, MAX_THUMB)))
                except Exception as err:
                    r.img.setText(f"cannot read: {err}")
                    r.img.setPixmap(QPixmap())
                    r.img.setProperty("failed", True)
                    continue
                return
        self.thumb_timer.stop()

    def _update_count(self):
        n = sum(r.cb.isChecked() for r in self.rows)
        k = sum(r.cb.isChecked() and r.img.sel is not None for r in self.rows)
        self.count.setText(f"{n} of {len(self.rows)} ticked" + (f" ({k} with a marked part: only that is saved)"
                                                                 if k else ""))
        self.btn_remove.setEnabled(self.source_folder is not None and n < len(self.rows))

    def _row_selected(self, i: int, click: bool = False):
        import time
        if click and self._just == i and time.monotonic() - self._just_t < 1.0:
            self._just = -1  # the selection change of this click already played it
            return
        self._just, self._just_t = (-1, 0.0) if click else (i, time.monotonic())
        if 0 <= i < len(self.rows):
            r = self.rows[i]
            self.play(r.clip, r.img)

    def _spec_play(self, row: ClipRow, a: float, b: float | None):
        """A click (b None: play on from a) or a drag (a to b) on a row's spectrogram: that row
        becomes the current one (without playing it from the start)."""
        if row not in self.rows:
            return
        self.list.blockSignals(True)
        self.list.setCurrentRow(self.rows.index(row))
        self.list.blockSignals(False)
        self.list.setFocus()
        self.play(row.clip, row.img, a, b)

    def eventFilter(self, obj, e):
        from PyQt5.QtCore import QEvent
        if obj is self.list and e.type() == QEvent.KeyPress and e.key() in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            i = self.list.currentRow()
            if 0 <= i < len(self.rows):
                r = self.rows[i]
                if e.key() == Qt.Key_Space:
                    r.cb.setChecked(not r.cb.isChecked())
                else:  # Enter: the marked part again (else the whole clip)
                    self.play(r.clip, r.img, *(r.img.sel or (0.0, None)))
            return True
        return super().eventFilter(obj, e)

    # ----------------------------------------------------------------- play --
    def play(self, clip: Clip, img: Spectro | None = None, a: float = 0.0, b: float | None = None):
        """Play the clip, or the part of it from a to b (seconds from its start; b None: to its end)."""
        import soundfile as sf
        a = max(0.0, min(float(a), clip.dur))
        b = clip.dur if b is None else max(a, min(float(b), clip.dur))
        if b - a < 0.01:
            a, b = 0.0, clip.dur
        try:
            sr = audio.info(clip.path)["samplerate"]
            i = int((clip.start + a) * sr)
            x, sr = audio.read(clip.path, start=i, stop=i + int((b - a) * sr), always_2d=True)
        except Exception as err:
            QMessageBox.warning(self, "Cannot play", f"{clip.path}\n{err}")
            return
        self.player.stop()
        self._ntmp += 1
        f = self.tmp / f"play{self._ntmp % 4}.wav"
        sf.write(f, x, sr)
        if self.playing is not None:
            self.playing.set_pos(None)
        self.playing = img
        self.play_off = a
        self.player.setMedia(self._content(QUrl.fromLocalFile(str(f))))
        self.player.play()

    def _play_pos(self, ms: int):
        if self.playing is not None:
            self.playing.set_pos(self.play_off + ms / 1000 if self.player.state() else None)

    # -------------------------------------------------------------- sources --
    def _folder_clips(self, folder: Path) -> list[Clip]:
        from chirpwatcher.song import _audio_files
        out = []
        for f in _audio_files([str(folder)]):
            if REMOVED in Path(f).parts:
                continue
            try:
                d = float(audio.info(f)["duration"])
            except Exception:
                continue
            nm = parse_name(Path(f).name)
            out.append(Clip(str(f), 0.0, min(d, 30.0), f"{Path(f).name} · {d:.1f} s", whole_file=True,
                            src=(nm[0], nm[1]) if nm else None))
        return out

    def load_folder(self, folder: Path):
        folder = Path(folder)
        clips = self._folder_clips(folder) if folder.exists() else []
        if not clips:
            QMessageBox.information(self, "No clips", f"No audio clips in\n{folder}")
            return
        self.clear()
        self.source_folder = folder
        self.add(clips)
        self.setWindowTitle(f"Choose song clips - {self.bird or ''} - {folder}")

    def load_starter(self):
        base = self.cfg.output_dir / "starter_reference"
        dirs = [p for p in sorted(base.glob("*")) if p.is_dir() and p.name != REMOVED] if base.exists() else []
        if not dirs:
            QMessageBox.information(self, "No starter clips", f"No starter clips in {base} yet: "
                                    "use 'Make starter clips' on the Song reference tab first.")
            return
        self.load_folder(dirs[0] if len(dirs) == 1 else base)

    def load_reference(self):
        refs = [Path(p) for p in self.page.f_ref.get()]
        own = self.cfg.output_dir / "song_reference"
        folders = refs or ([own] if own.exists() else [])
        if not folders:
            QMessageBox.information(self, "No reference", "This bird has no song reference yet.")
            return
        if len(folders) == 1:
            self.load_folder(folders[0])
        else:
            self.clear()
            for f in folders:
                self.add(self._folder_clips(f))

    def load_species(self):
        from chirpwatcher.song import ensure_species_folder
        f = ensure_species_folder(self.cfg)
        if f is None:
            QMessageBox.information(self, "No species", "Set this bird's species first (Settings tab).")
            return
        self.load_folder(f)

    # ------------------------------------------------------------------ map --
    def load_map(self):
        while self.map_lay.count():
            w = self.map_lay.takeAt(0).widget()
            if w:
                w.deleteLater()
        self.map = None
        from chirpwatcher import boutmap, embedmap
        bouts = self.map_kind.currentData() == "bouts"
        mod = boutmap if bouts else embedmap
        m = None
        err = ""
        if mod.map_path(self.cfg).exists():
            try:
                con = sqlite3.connect(f"file:{self.cfg.db_path.as_posix()}?mode=ro", uri=True, timeout=30)
                try:
                    m = mod.load(self.cfg, type("S", (), {"con": con})())
                finally:
                    con.close()
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
        if m is None or not len(m):
            what = ("<b>No bout map yet.</b><br>It places this bird's song bouts by similarity, one dot per bout. "
                    "Each bout is heard by Perch from its start, with the sound around it (calls, noise) masked, "
                    "so similar songs land together however they fell in the recording's 5 s windows, and a dot "
                    "you add is just that bout. Building it runs Perch on a sample of the bouts (map.bout_max_points; "
                    "about 1-3 inputs per bout: minutes on a GPU, longer on a CPU); later builds embed only new bouts."
                    if bouts else
                    "<b>No sound map yet.</b><br>It places this bird's analysed 5 s windows by similarity "
                    "(song, each call type and noise form islands), so you can pick song windows from it. "
                    "It is built with the overview report once there are enough analysed windows, or now:")
            msg = QLabel(what + (f"<br><span style='color:#c0392b'>{err}</span>" if err else ""))
            msg.setWordWrap(True)
            b = QPushButton("Build bout map" if bouts else "Build sound map")
            b.clicked.connect(self.build_map)
            r = QPushButton("Reload")
            r.clicked.connect(self.load_map)
            self.map_lay.addWidget(msg)
            h = QHBoxLayout()
            h.addWidget(b)
            h.addWidget(r)
            h.addStretch()
            w = QWidget()
            w.setLayout(h)
            self.map_lay.addWidget(w)
            self.map_lay.addStretch()
            return
        self.map = MapPanel(self, m)
        self.map_lay.addWidget(self.map)
        self.map.mark()
        self._ref_map()

    def build_map(self):
        cmds = self.page.win.commands
        cmds.finished.connect(self._map_built)
        cmds.run(["bout-map"] if self.map_kind.currentData() == "bouts" else ["map"], bird=self.bird)

    def _map_built(self, cmd: str, code: int):
        if cmd in ("map", "bout-map"):
            try:
                self.page.win.commands.finished.disconnect(self._map_built)
            except TypeError:
                pass
            self.load_map()

    # ------------------------------------------------------------- song bouts --
    def _span(self, c: Clip) -> tuple[str, float, float] | None:
        """(recording, start, end) of the sound a clip holds, when known."""
        try:
            src = self._source(c)
        except Exception:  # noqa: BLE001
            src = None
        return None if src is None else (src[0], src[1], src[1] + c.dur)

    def _bouts_of(self, rec: str) -> list[tuple[float, float, float]]:
        """The song bouts of a recording: (onset, offset, score), from the bird's database."""
        cache = self._bout_cache
        if rec not in cache:
            cache[rec] = []
            try:
                con = sqlite3.connect(f"file:{self.cfg.db_path.as_posix()}?mode=ro", uri=True, timeout=30)
                try:
                    cache[rec] = [(float(a), float(b), float("nan") if s is None else float(s)) for a, b, s in con.execute(
                        "SELECT onset, offset, score FROM bouts WHERE path=? ORDER BY onset", (rec,))]
                finally:
                    con.close()
            except Exception:  # noqa: BLE001
                pass
        return cache[rec]

    def _clip_bouts(self, c: Clip, span=None) -> list[tuple[float, float, float, float, float]]:
        """The bouts in a clip: (start, end in the clip, onset, offset in the recording, score)."""
        span = self._span(c) if span is None else span
        if span is None:
            return []
        rec, t0, t1 = span
        return [(on - t0, off - t0, on, off, sc) for on, off, sc in self._bouts_of(rec) if off > t0 + 1e-3 and on < t1 - 1e-3]

    def bout_clip(self, rec: str, on: float, off: float, sc: float, like: Clip | None = None) -> Clip:
        when = ""
        if like is not None and " · " in like.label and like.label[:4].isdigit():  # a map window: its date and time
            try:
                t = dt.datetime.strptime(like.label[:19], "%Y-%m-%d %H:%M:%S") + dt.timedelta(seconds=on - like.start)
                when = f"{t:%Y-%m-%d %H:%M:%S} · "
            except ValueError:
                pass
        return Clip(rec, on, off - on, f"{when}song bout {on:.2f}-{off:.2f} s ({off - on:.1f} s)"
                    + ("" if sc != sc else f" · score {sc:.2f}") + f" · {Path(rec).name}", sc)

    def bout_clips(self, clips: list[Clip]) -> tuple[list[Clip], int]:
        """The song bouts in these clips (each once), and how many clips had none."""
        out, seen, none = [], set(), 0
        for c in clips:
            span = self._span(c)
            bs = self._clip_bouts(c, span)
            if not bs:
                none += 1
            for _, _, on, off, sc in bs:
                if (span[0], round(on, 2)) not in seen:
                    seen.add((span[0], round(on, 2)))
                    out.append(self.bout_clip(span[0], on, off, sc, c))
        return out, none

    def _bout_menu(self, r: ClipRow) -> list:
        acts = []
        for a, b, on, off, sc in self._clip_bouts(r.clip, r.span):
            what = f"song bout {on:.2f}-{off:.2f} s ({off - on:.1f} s)"
            if a >= -0.01 and b <= r.clip.dur + 0.01:
                acts.append((f"Mark the {what}", lambda a=a, b=b: r.img.set_sel((max(0.0, a), min(r.clip.dur, b)))))
            if not (abs(a) < 0.01 and abs(b - r.clip.dur) < 0.01):
                acts.append((f"Replace this clip by the whole {what}",
                             lambda on=on, off=off, sc=sc: self._replace(r, [self.bout_clip(r.span[0], on, off, sc, r.clip)])))
        return acts

    def _replace(self, r: ClipRow, new: list[Clip]) -> int:
        """Put these clips in the list in place of row r (ticked as it was)."""
        i = self.rows.index(r)
        self.list.takeItem(i)
        self.rows.pop(i)
        self.keys.discard(r.clip.key)
        return self.add(new, r.cb.isChecked())

    def rows_to_bouts(self):
        rows = [r for r in self.rows if r.span is not None]
        n_rows = n_new = n_none = 0
        for r in rows:
            new, none = self.bout_clips([r.clip])
            if none or not new:
                n_none += 1
                continue
            n_rows += 1
            n_new += self._replace(r, new)
        QMessageBox.information(
            self, "Song bouts",
            f"{n_rows} clips replaced by {n_new} song bouts." + (f" {n_none} clips have no song bout and stay as they are."
                                                                  if n_none else "")
            + ("" if len(rows) == len(self.rows) else f" {len(self.rows) - len(rows)} clips are not from a known "
               "recording (clips copied in by hand)."))

    # ----------------------------------------------------- current reference --
    def load_current(self):
        """The clips the bird is scored against now (its own reference, else the species library)."""
        from chirpwatcher.song import _audio_files
        self.ref_list.clear()
        self.ref_rows = []
        own = [r for r in self.page.f_ref.get() if r]
        folders, which = refclips.reference_folders(self.cfg, own or None)  # none in the field: as in the settings
        files = [f for f in _audio_files([str(f) for f in folders]) if REMOVED not in Path(f).parts]
        self.ref_files = files
        try:
            self.ref_emb = refclips.stored(self.cfg, files)
            if len(self.ref_emb) < len(files):  # exact analysed windows: their stored embeddings, no Perch
                self.ref_emb.update(refclips.fill_from_windows(self.cfg, files, self._by_stem(), self.ref_emb))
        except Exception:  # noqa: BLE001
            self.ref_emb = {}
        self.ref_sources = {Path(f): refclips.read_sources(f) for f in folders}
        for f in files:
            try:
                d = float(audio.info(f)["duration"])
            except Exception:  # noqa: BLE001
                continue
            src = refclips.source_of(f, self.ref_sources.get(Path(f).parent, {}))
            nm = parse_name(Path(f).name)
            where = (f" · from {Path(src[0]).name} at {src[1]:.2f} s" if src else
                     f" · from {nm[0]} at {nm[1]:.2f} s" if nm else "")
            label = f"{Path(f).name} · {d:.1f} s{where}" + ("" if f in self.ref_emb else " · no embedding yet: not on the map")
            row = ClipRow(Clip(str(f), 0.0, min(d, 30.0), label, whole_file=True), checked=True)
            row.cb.hide()
            row.img.clicked.connect(lambda t, r=row: self._ref_play(r, t, None))
            row.img.dragged.connect(lambda a, b, r=row: self._ref_play(r, a, b))
            it = QListWidgetItem()
            it.setSizeHint(QSize(row.sizeHint().width(), H + 40))
            self.ref_list.addItem(it)
            self.ref_list.setItemWidget(it, row)
            self.ref_rows.append(row)
        missing = len(files) - len(self.ref_emb)
        where = "; ".join(str(f) for f in folders)
        self.ref_head.setText(
            "This bird has no song reference yet: save clips from the list above." if not files else
            f"{len(files)} clips in {where}" + (" (the species library: this bird has no reference of its own)"
                                               if which == "species" else "") +
            (f". {missing} have no stored Perch embeddings, so they are not on the map: Embed… computes them."
             if missing else "."))
        self.ref_embed.setText(f"Embed {missing}…")
        self.ref_embed.setVisible(missing > 0)
        if self.ref_rows:
            self.thumb_timer.start(0)
        self._ref_map()

    def _ref_play(self, row: ClipRow, a: float, b: float | None):
        if row not in self.ref_rows:
            return
        self.ref_list.blockSignals(True)
        self.ref_list.setCurrentRow(self.ref_rows.index(row))
        self.ref_list.blockSignals(False)
        self.play(row.clip, row.img, a, b)
        if self.map is not None:
            self.map.highlight_ref(Path(row.clip.path))

    def _ref_selected(self, i: int):
        if 0 <= i < len(self.ref_rows):
            r = self.ref_rows[i]
            self.play(r.clip, r.img, *(r.img.sel or (0.0, None)))
            if self.map is not None:
                self.map.highlight_ref(Path(r.clip.path))

    def _by_stem(self) -> dict:
        if self._stems is None:
            self._stems = {}
            try:
                con = sqlite3.connect(f"file:{self.cfg.db_path.as_posix()}?mode=ro", uri=True, timeout=30)
                try:
                    self._stems = refclips.recordings_by_stem(con)
                finally:
                    con.close()
            except Exception:  # noqa: BLE001
                pass
        return self._stems

    def _ref_map(self):
        if self.map is None:
            return
        if not self.ref_show_map.isChecked() or not self.ref_files or (not self.ref_emb and not self.map.bouts):
            self.map.show_refs({})
            return
        from PyQt5.QtWidgets import QApplication
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.map.show_refs(self.map.ref_places(self.ref_files, self.ref_emb, self.ref_sources, self._by_stem()))
        except Exception as e:  # noqa: BLE001
            self.map.show_refs({})
            self.map.info.setText(f"The reference clips could not be placed on the map: {type(e).__name__}: {e}")
        finally:
            QApplication.restoreOverrideCursor()

    def embed_refs(self):
        cmds = self.page.win.commands
        cmds.finished.connect(self._refs_embedded)
        cmds.run(["embed-reference"], bird=self.bird)

    def _refs_embedded(self, cmd: str, code: int):
        if cmd == "embed-reference":
            try:
                self.page.win.commands.finished.disconnect(self._refs_embedded)
            except TypeError:
                pass
            self.load_current()

    # ----------------------------------------------------------------- save --
    def _ticked(self) -> list[Clip]:
        """The ticked clips as they are saved (a marked part instead of its whole clip)."""
        return [r.to_save() for r in self.rows if r.cb.isChecked()]

    def _write(self, clips: list[Clip], folder: Path, prefix: str = "") -> int:
        import soundfile as sf
        from chirpwatcher import guard
        try:
            guard.refuse(folder, self.cfg, "save clips in")
        except guard.DataWriteRefused as e:
            QMessageBox.warning(self, "Not saved", str(e))
            return 0
        folder.mkdir(parents=True, exist_ok=True)
        n = 0
        sources, embs = {}, {}
        for c in clips:
            dest = folder / c.out_name(prefix)
            if dest.exists():
                continue
            try:
                if c.whole_file and archives.split(c.path) is None:
                    if Path(c.path).resolve().parent == folder.resolve():
                        continue
                    shutil.copy2(c.path, dest)
                else:
                    sr = audio.info(c.path)["samplerate"]
                    a = int(c.start * sr)
                    stop = None if c.whole_file else a + int(c.dur * sr)
                    x, sr = audio.read(c.path, start=a, stop=stop, always_2d=True)
                    sf.write(dest, x, sr)
                n += 1
            except Exception as err:
                QMessageBox.warning(self, "Not saved", f"{c.path}\n{err}")
                continue
            try:
                src = self._source(c)
                if src is not None:
                    d = float(audio.info(dest)["duration"])
                    sources[dest.name] = {"recording": src[0], "start": round(src[1], 3), "end": round(src[1] + d, 3)}
                e = self._window_embedding(c)
                if e is not None:
                    embs[dest] = e
            except Exception:  # noqa: BLE001 - only bookkeeping
                pass
        try:  # where each clip comes from, and the embeddings Perch already made of exact 5 s windows
            refclips.add_sources(self.cfg, folder, sources)
            if embs:
                refclips.put(self.cfg, embs)
        except Exception:  # noqa: BLE001
            pass
        return n

    def _source(self, c: Clip) -> tuple[str, float] | None:
        """(recording, where in it) a clip about to be saved comes from."""
        if c.whole_file or c.src is not None:  # a clip file: its own record, else its name
            known = refclips.source_of(c.path, refclips.read_sources(Path(c.path).parent), self._by_stem()) \
                if archives.split(c.path) is None else None
            if known is None and c.src is not None:
                known = (self._by_stem().get(Path(c.src[0]).stem, c.src[0]), c.src[1])
            return None if known is None else (known[0], known[1] + (0.0 if c.whole_file else c.start))
        return c.path, c.start  # a window or part of a recording

    def _window_embedding(self, c: Clip) -> np.ndarray | None:
        """The stored Perch embedding of a clip that is exactly one analysed 5 s window."""
        from chirpwatcher.embstore import FILE, open_embeddings
        w = float(self.cfg["perch"]["window_seconds"])
        if c.whole_file or c.src is not None or abs(c.dur - w) > 1e-3 or not (Path(self.cfg.output_dir) / FILE).exists():
            return None
        with open_embeddings(Path(self.cfg.output_dir)) as db:
            got = db.get(c.path)
        if got is None:
            return None
        starts, emb = got
        i = np.flatnonzero(np.abs(starts - c.start) < 0.01)
        return emb[i[:1]].astype(np.float32) if len(i) else None

    def save_reference(self):
        clips = self._ticked()
        if not clips:
            QMessageBox.information(self, "Nothing ticked", "Tick the clips that are this bird's song.")
            return
        folder = self.cfg.output_dir / "song_reference"
        here = [p for p in folder.glob("*") if p.suffix.lower() in (".wav", ".flac")] if folder.exists() else []
        if self.source_folder is not None and folder.exists() and self.source_folder.resolve() == folder.resolve():
            marked = [r for r in self.rows if r.cb.isChecked() and r.img.sel is not None and r.clip.whole_file]
            if not marked:
                QMessageBox.information(self, "Already the reference", "These clips are the reference already. Use "
                                        "'Move unticked out of the folder' to drop the unticked ones, or mark a "
                                        "part of a clip to keep just that part.")
                return
            if QMessageBox.question(
                    self, "Trim reference clips?",
                    f"Keep just the marked part of {len(marked)} clip{'s' if len(marked) > 1 else ''} in\n{folder}?\n\n"
                    f"The whole clips go to {folder.parent / REMOVED / folder.name} (not deleted).") != QMessageBox.Yes:
                return
            self.player.stop()
            n = self._write([r.to_save() for r in marked], folder)
            _move_out([Path(r.clip.path) for r in marked if r.to_save().out_name() != Path(r.clip.path).name
                       and (folder / r.to_save().out_name()).exists()], folder)
            self.load_folder(folder)
            self.page.use_reference_folder(folder, f"{n} clips trimmed to their marked parts in\n{folder}")
            self.load_current()
            return
        replace = False
        if here:
            box = QMessageBox(self)
            box.setWindowTitle("Song reference")
            box.setText(f"{folder}\nalready has {len(here)} clips.")
            add = box.addButton(f"Add these {len(clips)}", QMessageBox.AcceptRole)
            rep = box.addButton("Replace them", QMessageBox.DestructiveRole)
            box.addButton(QMessageBox.Cancel)
            box.exec_()
            if box.clickedButton() not in (add, rep):
                return
            replace = box.clickedButton() is rep
        if replace:
            _move_out(here, folder)
        n = self._write(clips, folder)
        self.page.use_reference_folder(folder, f"{n} clips saved to\n{folder}")
        self.load_current()

    def save_species(self):
        from chirpwatcher.song import ensure_species_folder
        clips = self._ticked()
        f = ensure_species_folder(self.cfg)
        if f is None:
            QMessageBox.information(self, "No species", "Set this bird's species first (Settings tab).")
            return
        if not clips:
            QMessageBox.information(self, "Nothing ticked", "Tick the clips to add.")
            return
        n = self._write(clips, f, prefix=f"{self.bird}__" if self.bird else "")
        self.load_current()
        QMessageBox.information(self, "Species library",
                                f"{n} clips added to\n{f}\n\nBirds of this species without their own reference "
                                "are scored against this library: re-score them to apply it to earlier files.")

    def remove_unticked(self):
        folder = self.source_folder
        drop = [r for r in self.rows if not r.cb.isChecked() and r.clip.whole_file]
        if folder is None or not drop:
            return
        from chirpwatcher import guard
        if guard.data_root_of(folder, self.cfg):
            QMessageBox.warning(self, "Not moved", f"{folder} is inside a bird's recordings: ChirpWatcher never "
                                "moves or changes recordings. Untick them and save the rest to a reference instead.")
            return
        if QMessageBox.question(self, "Move unticked clips?",
                                f"Move {len(drop)} unticked clips out of\n{folder}\ninto "
                                f"{folder.parent / REMOVED / folder.name}?") != QMessageBox.Yes:
            return
        self.player.stop()
        _move_out([Path(r.clip.path) for r in drop], folder)
        self.load_folder(folder)

    def closeEvent(self, e):
        self.player.stop()
        self.thumb_timer.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)
        super().closeEvent(e)


def _move_out(files: list[Path], folder: Path):
    """Move clips out of a reference folder (kept in <parent>/_removed_clips/<folder>/<time>/)."""
    from chirpwatcher import guard
    guard.refuse(folder, what="move clips out of")
    dest = guard.refuse(folder.parent / REMOVED / folder.name / dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        if Path(f).exists():
            shutil.move(str(f), dest / Path(f).name)


REF_HELP = "Stars: the current reference clips, where they land (to look at; they cannot be picked). "
HELP = ("Point at a dot: its spectrogram below (click or drag over it there to play from a point or a part). "
        "Click: play it. Draw around dots: add them to the list "
        "(the toolbar's magnifier and cross zoom and pan; click them again to draw).")


class MapPanel(QWidget):
    """The sound map (matplotlib): hover = spectrogram below, click = play, lasso = add to the list."""

    def __init__(self, dlg: ClipChooser, m):
        super().__init__()
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
        from matplotlib.figure import Figure
        from matplotlib.widgets import LassoSelector
        from scipy.spatial import cKDTree
        self._kdtree = cKDTree
        self.dlg, self.m = dlg, m.reset_index(drop=True)
        self.meta = m.attrs.get("meta", {})
        self.bouts = self.meta.get("kind") == "bouts"  # the bout map: a dot is a song bout (start-end)
        self.win = float(self.meta.get("window", 5.0))
        self.ends = (self.m["end"] if self.bouts else self.m["start"] + self.win).to_numpy(np.float64)
        self.noun = "bouts" if self.bouts else "windows"
        self.xy = self.m[["x", "y"]].to_numpy(np.float64)
        from chirpwatcher.gui import theme
        self.mc = theme.mpl_colors()
        self.fig = Figure(figsize=(6, 6), tight_layout=True, facecolor=self.mc["face"])
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor(self.mc["face"])
        for sp in self.ax.spines.values():
            sp.set_color(self.mc["grid"])
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.colour = QComboBox()
        self.colour.addItems(["song score", "cluster", "day", "bout length" if self.bouts else "bird-sound score"])
        self.colour.currentIndexChanged.connect(self.draw)
        self.n_add = QSpinBox()
        self.n_add.setRange(1, 500)
        self.n_add.setValue(20)
        self.n_add.setToolTip("At most this many dots are added per lasso or cluster, spread over the days.")
        self.cluster = QComboBox()
        cl = sorted(int(c) for c in self.m["cluster"].unique() if c >= 0)
        thr = dlg.cfg["song"].get("threshold") or 0.5
        for c in cl:
            g = self.m[self.m["cluster"] == c]
            self.cluster.addItem(f"cluster {c + 1}: {len(g)} {self.noun}" + ("" if self.bouts else
                                 f", {100 * (g['score'] >= thr).mean():.0f}% song"), c)
        self.add_as = QComboBox()
        self.add_as.addItems(["as 5 s windows", "as their song bouts"])
        self.add_as.setToolTip("What a lasso or a cluster adds to the list: the map's 5 s windows, or the song "
                               "bouts in them (cut where the song starts and ends; windows without a bout are left out).")
        b = QPushButton("Add from cluster")
        b.clicked.connect(lambda: self.add_rows(np.flatnonzero(self.m["cluster"].to_numpy() == self.cluster.currentData())))
        top = QHBoxLayout()
        top.addWidget(QLabel("Colour:"))
        top.addWidget(self.colour)
        top.addSpacing(12)
        top.addWidget(QLabel("Add up to"))
        top.addWidget(self.n_add)
        top.addWidget(self.cluster, 1)
        top.addWidget(b)
        top.addWidget(self.add_as)
        self.add_as.setVisible(not self.bouts)
        self.info = QLabel(HELP)
        self.info.setWordWrap(True)
        self.prev_txt = QLabel(" ")
        self.prev_txt.setStyleSheet("color:#777; font-size:11px")
        self.prev = Spectro()
        self.prev.pps = 80
        self.prev.setFixedHeight(110)
        self.prev.clicked.connect(lambda t: self.prev_clip and self.dlg.play(self.prev_clip, self.prev, t, None))
        self.prev.dragged.connect(lambda a, b: self.prev_clip and self.dlg.play(self.prev_clip, self.prev, a, b))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(top)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.info)
        lay.addWidget(self.prev_txt)
        lay.addWidget(self.prev)
        self.marked = None
        self.sc = None
        self.labels: list = []
        self.prev_clip: Clip | None = None
        self.hover_i = -1
        self.hover_timer = QTimer(self)
        self.hover_timer.setSingleShot(True)
        self.hover_timer.timeout.connect(self._show_hover)
        self.canvas.mpl_connect("motion_notify_event", self._motion)
        self.canvas.mpl_connect("draw_event", lambda e: setattr(self, "tree", None))
        self.lasso = LassoSelector(self.ax, self._lasso, props=dict(color="#333", linewidth=1))
        self.tree = None
        self.refs: dict[Path, np.ndarray] = {}
        self.ref_art = None
        self.ref_ring = None
        self._memb = None
        self.draw()

    def draw(self):
        import matplotlib.colors as mcolors
        m, mode = self.m, self.colour.currentText()
        if self.sc is None:
            self.sc = self.ax.scatter(m["x"], m["y"], s=4, linewidths=0, alpha=0.7)
        for t in self.labels:
            t.remove()
        self.labels = []
        if mode == "cluster":
            from chirpwatcher.report import CLUSTER_COLORS
            self.sc.set_array(None)
            self.sc.set_facecolor([CLUSTER_COLORS[k % len(CLUSTER_COLORS)] if k >= 0 else "#c0c4c9"
                                   for k in m["cluster"]])
            for k, g in m[m["cluster"] >= 0].groupby("cluster"):
                self.labels.append(self.ax.annotate(str(k + 1), (g["x"].median(), g["y"].median()), fontsize=10,
                                                    weight="bold", ha="center", va="center", color=self.mc["edge"]))
        elif mode == "bout length":
            d = self.ends - m["start"].to_numpy()
            self.sc.set_cmap("viridis")
            self.sc.set_array(d)
            self.sc.set_clim(0, max(1.0, float(np.quantile(d, 0.95))))
        elif mode == "day":
            d = ((m["time"] - m["time"].min()).dt.total_seconds() / 86400).to_numpy()
            self.sc.set_cmap("viridis")
            self.sc.set_array(d)
            self.sc.set_clim(0, max(1.0, float(d.max())))
        else:
            col = "score" if mode == "song score" else "vocal"
            self.sc.set_cmap(mcolors.LinearSegmentedColormap.from_list("s", ["#c9ccd1", "#f0b8bf", "#d1495b"])
                             if col == "score" else "Blues")
            self.sc.set_array(m[col].fillna(0).to_numpy())
            self.sc.set_clim(0, 1)
        self.info.setText({"day": "Colour: dark = first days, yellow = last days.",
                           "cluster": "Colour: clusters (islands found automatically), numbered by size.",
                           "bout length": "Colour: bout length, dark = short, yellow = long."}
                          .get(mode, "Colour: grey = 0, red = 1.") + " " + (REF_HELP if self.refs else "") + HELP)
        self.mark()

    def mark(self, keys=None):
        """Circle the dots whose window overlaps a clip in the list (a window, a part, a bout)."""
        if self.marked is not None:
            self.marked.remove()
            self.marked = None
        spans: dict[str, list] = {}
        for r in self.dlg.rows:
            sp = getattr(r, "span", None)
            if sp is not None:
                spans.setdefault(sp[0], []).append(sp[1:])
        k = [any(s < b - 1e-3 and e > a + 1e-3 for a, b in spans.get(p, ()))
             for p, s, e in zip(self.m["path"], self.m["start"], self.ends)]
        sel = self.m[np.array(k, bool)] if len(k) else self.m.iloc[:0]
        if len(sel):
            self.marked = self.ax.scatter(sel["x"], sel["y"], s=30, facecolors="none", edgecolors=self.mc["edge"],
                                          linewidths=0.9)
        self.canvas.draw_idle()

    # ---- the current reference clips: stars, to look at only (not in xy: never hovered or picked)
    def ref_places(self, files, embs: dict, sources: dict, by_stem: dict) -> dict[Path, np.ndarray]:
        """Where each reference clip's windows land: on the dot of the very window it was cut as,
        else among its most similar windows of the map."""
        from chirpwatcher import embedmap
        cfg = self.dlg.cfg
        w = float(cfg["perch"]["window_seconds"])
        exact = {(p, round(float(s), 2)): i for i, (p, s) in enumerate(zip(self.m["path"], self.m["start"]))}
        if self.bouts:
            return self._ref_places_bouts(files, embs, sources, by_stem, exact)
        out: dict[Path, np.ndarray] = {}
        for f in files:
            f = Path(f)
            e = embs.get(f)
            if e is None or not len(e):
                continue
            xy = np.full((len(e), 2), np.nan, np.float32)
            src = refclips.source_of(f, sources.get(f.parent, {}), by_stem)
            if src is not None:
                try:
                    ws = refclips.window_starts(cfg, f)
                    long_enough = float(audio.info(f)["duration"]) >= w - 0.01
                except Exception:  # noqa: BLE001
                    ws, long_enough = [], False
                if long_enough and len(ws) == len(e):
                    for k, t in enumerate(ws):
                        j = exact.get((src[0], round(src[1] + float(t), 2)))
                        if j is not None:
                            xy[k] = self.xy[j]
            need = np.flatnonzero(np.isnan(xy[:, 0]))
            if len(need):
                if self._memb is None:
                    ok, E = embedmap._embeddings(Path(cfg.output_dir), self.m)
                    self._memb = (np.flatnonzero(ok), E)
                idx, E = self._memb
                if not len(idx):
                    continue
                xy[need] = refclips.place(self.xy[idx], E[idx], e[need])
            out[f] = xy
        return out

    def _ref_places_bouts(self, files, embs, sources, by_stem, exact) -> dict[Path, np.ndarray]:
        """On the bout map a reference clip is one star: on the bout it was cut as, else among the
        bouts most like it (the mean of its windows' embeddings)."""
        from chirpwatcher import boutmap
        from chirpwatcher.song import _unit
        out: dict[Path, np.ndarray] = {}
        for f in files:
            f = Path(f)
            src = refclips.source_of(f, sources.get(f.parent, {}), by_stem)
            j = None if src is None else exact.get((src[0], round(src[1], 2)))
            if j is not None:
                try:
                    d = float(audio.info(f)["duration"])
                except Exception:  # noqa: BLE001
                    d = -1.0
                if abs(d - (self.ends[j] - float(self.m["start"].iloc[j]))) < 0.05:
                    out[f] = self.xy[j:j + 1].astype(np.float32)
                    continue
            e = embs.get(f)
            if e is None or not len(e):
                continue
            if self._memb is None:
                ok, E = boutmap.embeddings_of(self.dlg.cfg, self.m)
                self._memb = (np.flatnonzero(ok), E)
            idx, E = self._memb
            if len(idx):
                out[f] = refclips.place(self.xy[idx], E[idx], _unit(_unit(e).mean(0, keepdims=True)))
        return out

    def show_refs(self, refs: dict):
        for a in (self.ref_art, self.ref_ring):
            if a is not None:
                a.remove()
        self.ref_art = self.ref_ring = None
        self.refs = refs
        if refs:
            xy = np.concatenate(list(refs.values()))
            self.ref_art = self.ax.scatter(xy[:, 0], xy[:, 1], marker="*", s=120, facecolors="#ffb300",
                                           edgecolors=self.mc["edge"], linewidths=0.7, zorder=5)
        self.draw()

    def highlight_ref(self, f: Path):
        if self.ref_ring is not None:
            self.ref_ring.remove()
            self.ref_ring = None
        xy = self.refs.get(Path(f))
        if xy is not None and len(xy):
            self.ref_ring = self.ax.scatter(xy[:, 0], xy[:, 1], s=320, facecolors="none", edgecolors="#1e88e5",
                                            linewidths=2, zorder=6)
        self.canvas.draw_idle()

    def _nearest(self, e) -> int:
        if e.inaxes is not self.ax or e.x is None:
            return -1
        if self.tree is None:
            self.tree = self._kdtree(self.ax.transData.transform(self.xy))
        d, i = self.tree.query([e.x, e.y])
        return int(i) if d <= 6 else -1

    def _motion(self, e):
        i = self._nearest(e)
        if i != self.hover_i:
            self.hover_i = i
            if i >= 0:
                self.hover_timer.start(120)

    def _clip(self, i: int) -> Clip:
        r = self.m.iloc[i]
        if self.bouts:
            on, off = float(r["start"]), float(self.ends[i])
            return Clip(r["path"], on, off - on,
                        f"{r['time']:%Y-%m-%d %H:%M:%S} · song bout {on:.2f}-{off:.2f} s ({off - on:.1f} s) · "
                        f"score {r['score']:.2f} · "
                        f"{'cluster ' + str(r['cluster'] + 1) if r['cluster'] >= 0 else 'no cluster'} · "
                        f"{Path(r['path']).name}", float(r["score"]))
        return Clip(r["path"], float(r["start"]), self.win,
                    f"{r['time']:%Y-%m-%d %H:%M:%S} · song {r['score']:.2f} · "
                    f"{'cluster ' + str(r['cluster'] + 1) if r['cluster'] >= 0 else 'no cluster'} · "
                    f"{Path(r['path']).name}", float(r["score"]))

    def _show_hover(self):
        i = self.hover_i
        if i < 0:
            return
        c = self._clip(i)
        try:
            self.prev.pps = int(max(20, min(80, 720 / max(c.dur, 0.1))))  # a long bout: narrower, not wider
            self.prev.setPixmap(spectrogram_pixmap(c.path, c.start, c.start + c.dur, pps=self.prev.pps, height=110))
            self.prev.set_pos(None)
            self.prev.set_sel(None)
            self.prev_txt.setText(c.label)
        except Exception as err:
            self.prev_txt.setText(f"cannot read {c.path}: {err}")
        self.prev_clip = c

    def _lasso(self, verts):
        if self.toolbar.mode:
            return
        from matplotlib.path import Path as MPath
        v = np.asarray(verts)
        px = self.ax.transData.transform(v)
        if len(v) < 3 or np.ptp(px[:, 0]) + np.ptp(px[:, 1]) < 6:  # a click, not a lasso
            i = self.hover_i
            if i >= 0:
                if self.prev_clip is None or self.prev_clip.key != self._clip(i).key:
                    self._show_hover()
                self.dlg.play(self._clip(i), self.prev)
            return
        inside = np.flatnonzero(MPath(v).contains_points(self.xy))
        self.add_rows(inside)

    def add_rows(self, idx: np.ndarray):
        if not len(idx):
            return
        n = int(self.n_add.value())
        if len(idx) > n:  # spread over time
            idx = idx[np.argsort(self.m["time"].to_numpy()[idx], kind="stable")]
            idx = idx[np.unique(np.linspace(0, len(idx) - 1, n).round().astype(int))]
        clips = [self._clip(int(i)) for i in idx]
        if self.add_as.currentIndex() == 1 and not self.bouts:
            bouts, none = self.dlg.bout_clips(clips)
            added = self.dlg.add(bouts)
            self.info.setText(f"{added} song bouts added to the list from {len(idx)} windows ({len(bouts) - added} "
                              f"were in it already; windows without a song bout: {none}).")
            return
        added = self.dlg.add(clips)
        self.info.setText(f"{added} {self.noun} added to the list ({len(idx) - added} were in it already).")
