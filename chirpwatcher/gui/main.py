"""ChirpWatcher control panel for a station of birds.

The GUI never analyses audio itself. It edits the station file (shared
defaults + one entry per bird), starts/stops the one watcher process that
serves every bird (it keeps running if the GUI is closed), runs one-off
commands for a bird, and shows whether each bird is healthy. Analysis results
live in the HTML reports, opened in the browser.
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path

from PyQt5.QtCore import QDate, QProcess, QProcessEnvironment, QSettings, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QTextCursor
from PyQt5.QtWidgets import (QAction, QActionGroup, QApplication, QCheckBox, QDialog, QDialogButtonBox, QFileDialog,
                             QFormLayout, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                             QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPlainTextEdit,
                             QPushButton, QScrollArea, QSpinBox, QSplitter, QStackedWidget, QTableWidget,
                             QTableWidgetItem, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from chirpwatcher import __version__, runtime
from chirpwatcher.config import DEFAULTS, _merge
from chirpwatcher.gui.fields import SECTIONS, get_key, make_field, set_key
from chirpwatcher.station import (BIRD_FIELDS, NAME_RE, SPECIES, STATION_FILE_DEFAULTS, STATION_ONLY, Station,
                                  _diff, _has_key, _pop_key, _prune, bird_from_config, is_station_file,
                                  load_station)

NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
DETACHED = (0x00000008 | 0x00000200) if sys.platform == "win32" else 0  # DETACHED_PROCESS | NEW_PROCESS_GROUP

OK_C, WARN_C, BAD_C, MUTED_C = "#33a066", "#d08a00", "#d0453a", "#868b90"  # readable on light and dark

# What the GUI opens when started without a file (a file given on the command line always wins)
START_MODES = ("empty", "station", "last", "file")
START_DEFAULT = "station"


def startup_choice(mode: str | None, start_file: str | None, last: str | None, cwd: str | os.PathLike):
    """(station file to open or None for an empty station, a note when the choice could not be
    followed). Modes: "empty"; "station" = station.yaml (else config.yaml) in the folder the GUI is
    started from, else the last station used; "last" = the last station used; "file" = start_file."""
    mode = mode if mode in START_MODES else START_DEFAULT
    ok = lambda f: bool(f) and Path(f).is_file()
    if mode == "empty":
        return None, ""
    if mode == "file":
        if ok(start_file):
            return str(start_file), ""
        return None, f"The start file {start_file or '(none chosen)'} is not there; started with an empty station."
    note = ""
    if mode == "station":
        for cand in ("station.yaml", "config.yaml"):
            if (Path(cwd) / cand).is_file():
                return str(Path(cwd) / cand), ""
        note = f"No station.yaml in {cwd}; "
    if ok(last):
        return str(last), (note + "opened the last station used.") if note else ""
    return None, (note or "No station used before; ") + "started with an empty station."


RECENT_N = 10  # station files kept in Open > recent


def recent_read(v) -> list[str]:
    """The recent station files as kept in the settings (a JSON list; tolerant of anything else)."""
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v if x]
    try:
        got = json.loads(v) if v else []
    except (TypeError, ValueError):
        return []
    return [str(x) for x in got if x] if isinstance(got, list) else []


def recent_add(recent: list[str], path, n: int = RECENT_N) -> list[str]:
    """``path`` first, then the others (each once, the same file in any spelling counted once), at most n."""
    key = lambda f: os.path.normcase(os.path.abspath(f))
    out = [str(Path(path).resolve())]
    for f in recent:
        if key(f) not in {key(o) for o in out}:
            out.append(f)
    return out[:n]


SPARK = "▁▂▃▄▅▆▇█"


def python_exe() -> str:
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        exe = exe.with_name("python.exe")
    return str(exe)


#: `python -m` puts the working folder first on the import path, and a station folder can hold a folder
#: named "chirpwatcher" (outputs of a single-bird config): -P (Python 3.11+) keeps it from shadowing the package.
SAFE_PATH = ["-P"] if sys.version_info >= (3, 11) else []


def open_path(p: Path, anchor: str = ""):
    if not p.exists():
        QMessageBox.information(None, "Not there yet", f"{p}\ndoes not exist yet.")
        return
    if p.suffix.lower() == ".html":  # the page reads its recordings where they were analysed through it
        from chirpwatcher import recserve
        recserve.ensure_running(python_exe())
    if anchor:  # a place in a page: through the browser (a file opened by the OS loses the #part)
        import webbrowser
        webbrowser.open(p.resolve().as_uri() + "#" + anchor)
        return
    if sys.platform == "win32":
        os.startfile(str(p))  # noqa: S606
    else:
        subprocess.Popen(["xdg-open" if sys.platform.startswith("linux") else "open", str(p)])


def _fmt_age(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    if seconds < 2 * 86400:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / 86400:.1f} days"


def _ago(ts) -> str:
    if not ts:
        return "-"
    try:
        age = (dt.datetime.now() - dt.datetime.fromisoformat(ts)).total_seconds()
    except ValueError:
        return str(ts)
    return f"{ts[11:19]}  ({_fmt_age(age)} ago)"


def _gb(n) -> str:
    return f"{n / 1e9:.0f} GB"


def _spark(values: list[float]) -> str:
    peak = max(values, default=0) or 1
    return "".join(SPARK[min(7, int(v / peak * 7.999))] if v > 0 else "·" for v in values)


def _health(cfg, summary: dict, enabled: bool, error: str | None) -> tuple[str, str]:
    """(colour, short text) for a bird's dot."""
    if not enabled:
        return MUTED_C, "disabled"
    if error:
        return BAD_C, "error"
    if not summary.get("newest_mtime"):
        return MUTED_C, "no files yet"
    age = dt.datetime.now().timestamp() - float(summary["newest_mtime"])
    stale = float(cfg["watch"].get("stale_minutes", 60)) * 60
    return (OK_C if age < stale else WARN_C if age < 3 * stale else BAD_C), f"newest file {_fmt_age(age)} ago"


def _table(headers: list[str]) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    t.horizontalHeader().setStretchLastSection(True)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QTableWidget.NoEditTriggers)
    t.setSelectionBehavior(QTableWidget.SelectRows)
    return t


def confirm(parent, title: str, text: str, ok: str = "Continue") -> bool:
    """'Are you sure?' for actions that change or delete data. Cancel is the default (Enter/Esc)."""
    box = QMessageBox(QMessageBox.Warning, title, text, parent=parent)
    yes = box.addButton(ok, QMessageBox.AcceptRole)
    cancel = box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    box.exec_()
    return box.clickedButton() is yes


def _muted(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setStyleSheet(f"color:{MUTED_C}")
    lab.setWordWrap(True)
    return lab


# ============================================================ settings form ==
class SettingsForm(QWidget):
    """Fields from SECTIONS. In override mode each row has a checkbox: unchecked
    rows show (greyed) the value inherited from the station defaults."""

    changed = pyqtSignal()

    def __init__(self, keep, override: bool = False, mark_station_only: bool = False):
        super().__init__()
        self.override = override
        self.fields: dict[str, object] = {}
        self.checks: dict[str, QCheckBox] = {}
        self.inherited: dict = {}
        self.advanced_boxes: list[QGroupBox] = []
        self._loading = False
        inner = QWidget()
        col = QVBoxLayout(inner)
        self.extra = QVBoxLayout()
        col.addLayout(self.extra)
        for title, advanced, items in SECTIONS:
            items = [it for it in items if keep(it[0])]
            if not items:
                continue
            box = QGroupBox(title)
            form = QFormLayout(box)
            form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
            for key, label, kind, opts, help_ in items:
                w = make_field(kind, opts)
                w.changed.connect(self._changed)
                if mark_station_only and any(key == s or key.startswith(s + ".") for s in STATION_ONLY):
                    label += " (all birds)"
                    help_ = (help_ + "\n" if help_ else "") + ("Shared by all birds (one watcher, one model). "
                                                               "Takes effect when the watcher restarts.")
                lab = QLabel(label + (" ⓘ" if help_ else ""))
                if help_:
                    w.setToolTip(help_)
                    lab.setToolTip(help_)
                if override:
                    cb = QCheckBox()
                    cb.setToolTip("Tick to give this bird its own value instead of the station default")
                    cb.toggled.connect(partial(self._toggle, key))
                    holder = QWidget()
                    row = QHBoxLayout(holder)
                    row.setContentsMargins(0, 0, 0, 0)
                    row.addWidget(cb)
                    row.addWidget(w, 1)
                    form.addRow(lab, holder)
                    self.checks[key] = cb
                else:
                    form.addRow(lab, w)
                self.fields[key] = w
            col.addWidget(box)
            if advanced:
                self.advanced_boxes.append(box)
        col.addStretch()
        scroll = QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        self.show_adv = QCheckBox("Show advanced settings")
        self.show_adv.stateChanged.connect(self._toggle_adv)
        top = QHBoxLayout()
        top.addWidget(self.show_adv)
        top.addStretch()
        top.addWidget(_muted("Tick a box to override the station default for this bird. Hover ⓘ for help."
                             if override else "Hover a label marked ⓘ for help."))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(top)
        lay.addWidget(scroll)
        self._toggle_adv()

    def _toggle_adv(self):
        for b in self.advanced_boxes:
            b.setVisible(self.show_adv.isChecked())

    def _changed(self):
        if not self._loading:
            self.changed.emit()

    def _toggle(self, key, on):
        self.fields[key].setEnabled(on)
        if not on and _has_key(self.inherited, key):
            was, self._loading = self._loading, True
            self.fields[key].set(get_key(self.inherited, key))
            self._loading = was
        self._changed()

    def load(self, values: dict, overrides: dict | None = None):
        self._loading = True
        self.inherited = values
        try:
            for key, w in self.fields.items():
                own = self.override and _has_key(overrides or {}, key)
                w.set(get_key(overrides, key) if own else get_key(values, key))
                if self.override:
                    self.checks[key].setChecked(own)
                    w.setEnabled(own)
        finally:
            self._loading = False

    def collect(self, base: dict) -> dict:
        data = copy.deepcopy(base)
        for key, w in self.fields.items():
            set_key(data, key, w.get())
        return data

    def collect_overrides(self, original: dict | None) -> dict:
        out = copy.deepcopy(original or {})
        for key in self.fields:
            _pop_key(out, key)
        for key, w in self.fields.items():
            if self.checks[key].isChecked():
                set_key(out, key, w.get())
        return _prune(out)


# =========================================================== command panel ==
class CommandPanel(QGroupBox):
    """Runs one `chirpwatcher ...` command at a time and shows its output."""
    finished = pyqtSignal(str, int)  # command, exit code

    def __init__(self, win: "MainWindow"):
        super().__init__("Command output")
        self.win = win
        self.proc: QProcess | None = None
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        self.out.setFont(QFont("Consolas", 9))
        self.btn_kill = QPushButton("Stop this command")
        self.btn_kill.clicked.connect(self.kill)
        self.btn_kill.setEnabled(False)
        self.label = QLabel("")
        r = QHBoxLayout()
        r.addWidget(self.label)
        r.addStretch()
        r.addWidget(self.btn_kill)
        lay = QVBoxLayout(self)
        lay.addLayout(r)
        lay.addWidget(self.out)

    def run(self, args: list[str], bird: str | None = None):
        if self.proc is not None:
            QMessageBox.information(self, "Busy", "Another command is still running.")
            return
        path = self.win.ensure_saved("run this command")
        if not path:
            return
        full = args[:1] + ["-c", str(path)] + (["--bird", bird] if bird else []) + args[1:]
        self.cmd = args[0]
        self.out.clear()
        self.out.appendPlainText(f"$ chirpwatcher {' '.join(full)}\n")
        p = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        p.setProcessEnvironment(env)
        p.setProcessChannelMode(QProcess.MergedChannels)
        p.setWorkingDirectory(str(Path(path).parent))
        p.readyReadStandardOutput.connect(lambda: self._append(bytes(p.readAllStandardOutput())))
        p.finished.connect(lambda code, _s: self._done(code))
        self.proc = p
        self.label.setText(f"Running: {args[0]}{' for ' + bird if bird else ''} ...")
        self.btn_kill.setEnabled(True)
        p.start(python_exe(), SAFE_PATH + ["-m", "chirpwatcher"] + full)

    def _append(self, data: bytes):
        text = data.decode("utf-8", errors="replace")
        keep = [ln for ln in text.splitlines(keepends=True)
                if not any(s in ln for s in ("I0000 ", "oneDNN", "rebuild TensorFlow", "absl::InitializeLog"))]
        self.out.moveCursor(QTextCursor.End)
        self.out.insertPlainText("".join(keep))
        self.out.ensureCursorVisible()

    def _done(self, code):
        self.out.appendPlainText(f"\n[finished with exit code {code}]")
        self.label.setText("")
        self.proc = None
        self.btn_kill.setEnabled(False)
        if getattr(self, "cmd", None) == "setup-gpu" and code == 0 and self.win.path and not self.win.dirty:
            self.win.load(self.win.path)  # the command saved resources.device: wsl
        self.win.refresh_slow()
        self.finished.emit(getattr(self, "cmd", ""), int(code))

    def kill(self):
        if self.proc and confirm(self, "Stop this command?",
                                 f"Stop '{getattr(self, 'cmd', 'the command')}' now? Work it has finished is kept; "
                                 "the file it is on is redone next time.", ok="Stop it"):
            self.proc.kill()


# ============================================================== log viewer ==
class LogView(QPlainTextEdit):
    def __init__(self):
        super().__init__()
        self.setReadOnly(True)
        self.setMaximumBlockCount(2000)
        self.setFont(QFont("Consolas", 9))
        self._file, self._pos = None, 0

    def tail(self, p: Path):
        if not p.exists():
            return
        try:
            size = p.stat().st_size
            if self._file != p or size < self._pos:
                self._file, self._pos = p, max(0, size - 64_000)
                self.clear()
            if size == self._pos:
                return
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                f.seek(self._pos)
                text = f.read()
                self._pos = f.tell()
        except OSError:
            return
        bar = self.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 4
        self.moveCursor(QTextCursor.End)
        self.insertPlainText(text)
        if at_end:
            bar.setValue(bar.maximum())


# ========================================================= station overview ==

_MODEL_TIP = ("The statistical way: how improbable today's song so far is for this time of day, against the "
              "bird's learned usual and its day-to-day spread (p-value; lower = more unusually little). "
              "Alerts > 'Little song is judged by' picks this or the percent of the usual.")


def _model_cell(s: dict, wrap: bool = False) -> str:
    from chirpwatcher.station_report import model_level
    j = s.get("model") or {}
    words = model_level(j)[1]
    if j.get("ready") and j.get("expected") is not None:
        words += ("\n" if wrap else " ") + f"(expected {j['expected'] / 60:.0f} min)"
    return words


def _model_color(s: dict) -> str:
    from chirpwatcher.station_report import model_level
    return model_level(s.get("model"))[0]


def _healthcheck_text(h: dict, running: bool) -> tuple[str, str | None]:
    """The watcher's healthchecks.io checks in words (one line each, named by their birds), and a
    colour (None = normal)."""
    if not running:
        return "watcher not running: no pings (the checks go down after their grace period)", MUTED_C
    if not h:
        return "-", None
    from chirpwatcher.alerts import check_label
    lines, bad = [], False
    for c in h.get("checks") or []:
        last = c.get("last") or "starting"
        when = c.get("last_post_at")
        txt = f"{check_label(c.get('birds') or [])}: {last}" + (
            f"; last post: {c.get('last_post')} at {str(when)[11:16]}" if when else "")
        if c.get("last_post_ok") is False:
            txt += f", NOT delivered ({c.get('last_detail')})"
        bad |= bool(c.get("critical") or c.get("last_post_ok") is False or last.startswith("withheld"))
        lines.append(txt)
    none = h.get("no_check") or {}
    if none:
        lines.append(f"no check: {check_label(sorted(none))} (alerts stay on this PC)")
    if not lines:
        return "-", None
    return "\n".join(lines), (BAD_C if bad else OK_C if h.get("checks") else MUTED_C)

class StationPage(QWidget):
    """Watcher details, one row per bird, the watcher log."""

    def __init__(self, win: "MainWindow"):
        super().__init__()
        self.win = win
        g = QGridLayout()
        self.info = {}
        names = [("activity", "Activity"), ("current", "Current file"), ("pending", "Backlog (all birds)"),
                 ("last_scan", "Last folder check"), ("totals", "Since start"),
                 ("model", "Model / device"), ("cpu", "Watcher CPU / memory"), ("disk", "Free disk")]
        for i, (k, label) in enumerate(names):
            lab = QLabel(label + ":")
            lab.setStyleSheet(f"color:{MUTED_C}")
            val = QLabel("-")
            val.setTextInteractionFlags(Qt.TextSelectableByMouse)
            g.addWidget(lab, i % 4, (i // 4) * 2)
            g.addWidget(val, i % 4, (i // 4) * 2 + 1)
            self.info[k] = val
        lab = QLabel("Healthchecks.io:")
        lab.setStyleSheet(f"color:{MUTED_C}")
        lab.setToolTip("The checks alerts go to, by their birds (Settings, Alerts: a URL per bird, or the "
                       "station's). Each is pinged 'all is well' while the watcher runs and nothing critical "
                       "stands for its birds; a critical alert of one of them takes it down.")
        val = QLabel("-")
        val.setTextInteractionFlags(Qt.TextSelectableByMouse)
        val.setWordWrap(True)
        g.addWidget(lab, 4, 0)
        g.addWidget(val, 4, 1, 1, 3)
        self.info["healthcheck"] = val
        g.setColumnStretch(1, 1)
        g.setColumnStretch(3, 1)
        wb = QGroupBox("Watcher (one process for all birds)")
        wb.setLayout(g)

        self.table = _table(["Bird", "Watcher", "Song today", "First song", "Last song", "Files today",
                             "Newest file", "Waiting", "Errors today", "Song, 7 days", "vs usual by now",
                             "vs model", "Alerts", "Folder"])
        self.table.cellDoubleClicked.connect(
            lambda r, _c: self.win.select_bird(self.table.item(r, 0).data(Qt.UserRole)))
        tb = QGroupBox("Birds  (double-click to open)")
        QVBoxLayout(tb).addWidget(self.table)

        rb = QHBoxLayout()
        for text, fn in (("Open station dashboard", lambda: open_path(self.win.station.index_path)),
                         ("Rewrite all reports", lambda: self.win.commands.run(["report"])),
                         ("Measure Perch speed", lambda: self.win.commands.run(["benchmark"])),
                         ("Open output folder", lambda: open_path(self.win.station.root_dir)),
                         ("Open watcher log", lambda: open_path(runtime.log_path(self.win.station.root_dir))),
                         ("Daily digest", lambda: self.win.commands.run(["digest"])),
                         ("Send test alert", lambda: self.win.commands.run(["alerts", "--test"]))):
            b = QPushButton(text)
            b.clicked.connect(fn)
            rb.addWidget(b)
        rb.addStretch()

        self.log = LogView()
        lb = QGroupBox("Watcher log")
        QVBoxLayout(lb).addWidget(self.log)
        lay = QVBoxLayout(self)
        lay.addWidget(wb)
        lay.addWidget(tb, 3)
        lay.addLayout(rb)
        lay.addWidget(lb, 2)
        self._proc_cache: dict = {}

    def refresh(self, st: dict, pid: int | None):
        running = pid is not None
        i = self.info
        i["activity"].setText(st.get("state", "-") if running else "not running")
        cur = st.get("current") or "-"
        if st.get("chunk_progress") and running:
            cur += f"   [{st['chunk_progress']} in this batch]"
        i["current"].setText(cur if running else "-")
        i["pending"].setText(str(st.get("pending", "-")) if running else "-")
        i["last_scan"].setText(_ago(st.get("last_scan")) if running else "-")
        t = st.get("totals") or {}
        if running and t.get("files"):
            rate = t["files"] / max(t.get("busy_seconds", 0), 1e-9)
            i["totals"].setText(f"{t['files']:,} files, {t.get('errors', 0)} errors, {rate:.1f} files/s while busy")
        else:
            i["totals"].setText("-")
        dev = (st.get("device") or "-").strip("/").split(":")[0]
        i["model"].setText(f"{st.get('model') or '-'} on {dev}" if running else "-")
        i["cpu"].setText(self._proc_usage(pid) if running else "-")
        i["disk"].setText(self._disk())
        txt, color = _healthcheck_text(st.get("healthcheck") or {}, running)
        i["healthcheck"].setText(txt)
        i["healthcheck"].setStyleSheet(f"color:{color}" if color else "")
        self.log.tail(runtime.log_path(self.win.station.root_dir))

    def _proc_usage(self, pid) -> str:
        try:
            import psutil
            p = self._proc_cache.get(pid) or psutil.Process(pid)
            self._proc_cache = {pid: p}
            return f"{p.cpu_percent(None):.0f}% of one core, {p.memory_info().rss / 1e9:.1f} GB"
        except Exception:
            return "-"

    def _disk(self) -> str:
        st = self.win.station
        parts, seen = [], set()
        paths = [("output", st.root_dir)] + [("data", Path(r)) for b in st.birds
                                             for r in st.config_for(b)["watch"]["roots"]]
        for label, p in paths:
            try:
                anchor = Path(p).resolve().anchor
                if anchor in seen:
                    continue
                seen.add(anchor)
                u = shutil.disk_usage(anchor)
                parts.append(f"{anchor} {_gb(u.free)} free of {_gb(u.total)} ({label})")
            except OSError:
                continue
        return ";  ".join(parts) or "-"

    def refresh_table(self, rows: list[dict]):
        self.table.setRowCount(0)
        for r in rows:
            s = r["summary"]
            vals = [r["name"], r["state"], f"{s['song_sec_today'] / 60:.1f} min",
                    (s["first_song"] or "-")[11:16] or "-", (s["last_song"] or "-")[11:16] or "-",
                    f"{s['files_today']:,}", r["health"][1].replace("newest file ", ""), f"{s['pending']:,}",
                    str(s["errors_today"]), _spark([v for _, v in s["days"]]),
                    s.get("usual_text", "-") + (f" ({s['usual'] / 60:.0f} min)" if s.get("usual") else ""),
                    _model_cell(s), "; ".join(r.get("alerts") or []), r["folder"]]
            k = self.table.rowCount()
            self.table.insertRow(k)
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if 2 <= c <= 8:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if c == 0:
                    it.setForeground(QColor(r["health"][0]))
                    it.setText("● " + v)
                    it.setData(Qt.UserRole, v)
                    it.setToolTip(r["health"][1])
                if c == 6:
                    it.setForeground(QColor(r["health"][0]))
                if c == 8 and s["errors_today"]:
                    it.setForeground(QColor(BAD_C))
                if c == 9:
                    it.setToolTip("Song minutes per day, oldest to newest: "
                                  + ", ".join(f"{d}: {v / 60:.1f}" for d, v in s["days"]))
                if c == 10:
                    it.setForeground(QColor(s.get("usual_color", MUTED_C)))
                    it.setToolTip("Song so far today against the median of the 7 days before at this time of day")
                if c == 11:
                    it.setForeground(QColor(_model_color(s)))
                    it.setToolTip(_MODEL_TIP)
                if c == 12 and v:
                    it.setForeground(QColor(BAD_C))
                    it.setText("⚠ " + v)
                self.table.setItem(k, c, it)


class ExportClipsDialog(QDialog):
    """Days, bouts per day, padding and folder for `chirpwatcher export-clips`."""

    def __init__(self, parent, cfg):
        super().__init__(parent)
        self.setWindowTitle("Export song clips")
        from PyQt5.QtWidgets import QDateEdit, QDoubleSpinBox, QFormLayout
        f = QFormLayout(self)
        today = QDate.currentDate()
        self.first, self.last = QDateEdit(today.addDays(-6)), QDateEdit(today)
        for d in (self.first, self.last):
            d.setCalendarPopup(True)
            d.setDisplayFormat("yyyy-MM-dd")
        self.all_days = QCheckBox("all days")
        self.all_days.toggled.connect(lambda on: (self.first.setEnabled(not on), self.last.setEnabled(not on)))
        self.per_day = QSpinBox()
        self.per_day.setRange(1, 10000)
        self.per_day.setValue(20)
        self.pad = QDoubleSpinBox()
        self.pad.setRange(0, 10)
        self.pad.setSingleStep(0.1)
        self.pad.setValue(0.5)
        self.min_dur = QDoubleSpinBox()
        self.min_dur.setRange(0, 60)
        self.min_dur.setSingleStep(0.5)
        self.out = make_field("dir", None)
        days = QHBoxLayout()
        days.addWidget(self.first)
        days.addWidget(QLabel("to"))
        days.addWidget(self.last)
        days.addWidget(self.all_days)
        f.addRow("Days", days)
        f.addRow("Bouts per day (spread over the day)", self.per_day)
        f.addRow("Keep before/after each bout (s)", self.pad)
        f.addRow("Only bouts at least (s)", self.min_dur)
        f.addRow("Folder (empty: <bird output>/song_clips/<now>)", self.out)
        f.addRow(_muted("Each clip is one song bout as a WAV file, named by day, days since day 0 and time; "
                        "clips.csv lists them with their scores and source files."))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Export")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def args(self) -> list[str]:
        a = ["export-clips", "--per-day", str(self.per_day.value()), "--pad", f"{self.pad.value():g}"]
        if not self.all_days.isChecked():
            a += ["--first", self.first.date().toString("yyyy-MM-dd"), "--last", self.last.date().toString("yyyy-MM-dd")]
        if self.min_dur.value() > 0:
            a += ["--min-duration", f"{self.min_dur.value():g}"]
        if self.out.get():
            a += ["--out", str(self.out.get())]
        return a


# ========================================================= station defaults ==
class DefaultsPage(QWidget):
    def __init__(self, win: "MainWindow"):
        super().__init__()
        self.win = win
        hide = {"watch.roots", "output_dir", "song.reference.by_source"}
        self.form = SettingsForm(lambda k: k not in hide, mark_station_only=True)
        self.form.changed.connect(win.changed)
        self.output_root = make_field("dir", None)
        self.output_root.changed.connect(win.changed)
        box = QGroupBox("Station")
        f = QFormLayout(box)
        f.addRow(QLabel("Output folder (one subfolder per bird) ⓘ"), self.output_root)
        self.output_root.setToolTip("Each bird's database, reports and logs go to <this folder>/<bird name>, "
                                    "unless the bird sets its own output folder. Relative = next to the station file.")
        self.form.extra.addWidget(box)
        gb = QGroupBox("GPU")
        gl = QHBoxLayout(gb)
        b = QPushButton("Set up GPU (WSL)...")
        b.setToolTip("Checks WSL and the NVIDIA GPU, installs TensorFlow for the GPU inside WSL if needed "
                     "(a few GB, several minutes, no admin rights), compares speed with the CPU and switches "
                     "Perch to the GPU. Output below.")
        b.clicked.connect(lambda: confirm(
            self, "Set up the GPU?",
            "Check WSL and the GPU, and if needed install TensorFlow for the GPU inside WSL (about 3 GB, "
            "several minutes). If the test passes, the station's Device setting becomes 'wsl'.",
            ok="Set up") and win.commands.run(["setup-gpu"]))
        gl.addWidget(b)
        gl.addWidget(_muted("Windows TensorFlow cannot use the GPU; with an NVIDIA GPU, Perch can run on it "
                            "through WSL2, usually 10-30x faster. One click: check, install, test, switch on."), 1)
        self.form.extra.addWidget(gb)
        self.form.extra.addWidget(_muted(
            "These settings apply to every bird that does not override them on its own Settings tab. "
            "Saved changes reach a running watcher at its next check; settings marked (all birds) "
            "need a watcher restart."))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.form)

    def load(self, st: Station):
        self.form.load(_merge(_merge(DEFAULTS, STATION_FILE_DEFAULTS), st.defaults))
        self.output_root.blockSignals(True)
        self.output_root.set(st.output_root)
        self.output_root.blockSignals(False)

    def commit(self, st: Station):
        base = _merge(DEFAULTS, STATION_FILE_DEFAULTS)
        st.defaults = _prune(_diff(self.form.collect(_merge(base, st.defaults)), base))
        st.output_root = self.output_root.get() or "chirpwatcher_output"


# ================================================================ filenames ==
class FilenamesTab(QWidget):
    def __init__(self, cfg_fn):
        super().__init__()
        self.cfg_fn = cfg_fn
        self.folder = make_field("dir", "archive")
        self.n = QSpinBox()
        self.n.setRange(10, 5000)
        self.n.setValue(200)
        btn = QPushButton("Check names")
        btn.clicked.connect(self.check)
        top = QHBoxLayout()
        for w in (QLabel("Folder:"), self.folder, QLabel("newest"), self.n, QLabel("files"), btn):
            top.addWidget(w, 1 if w is self.folder else 0)
        self.summary = _muted("Uses this bird's current (even unsaved) Filenames settings, so you can try a "
                              "regex here. Change them on the Settings tab.")
        self.table = _table(["File", "Recording time", "Bird / box", "Parsed as", "Duration (s)", "Rate / ch",
                             "Problem"])
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.summary)
        lay.addWidget(self.table)

    def reset(self):
        self.folder.set("")
        self.table.setRowCount(0)

    def showEvent(self, e):
        if not self.folder.get():
            roots = self.cfg_fn()["watch"]["roots"]
            if roots:
                self.folder.set(roots[0])
        super().showEvent(e)

    def check(self):
        from chirpwatcher import audio
        from chirpwatcher.filenames import FilenameParser
        cfg = self.cfg_fn()
        folder = self.folder.get()
        from chirpwatcher import archives
        if not folder or not (os.path.isdir(folder) or archives.is_archive(folder)):
            QMessageBox.warning(self, "Folder", "Choose an existing folder (or a .7z / .zip archive).")
            return
        try:
            parser = FilenameParser(cfg["filenames"], cfg["watch"]["roots"] or [folder])
        except Exception as e:
            QMessageBox.warning(self, "Filename settings", str(e))
            return
        exts = tuple(e.lower() for e in cfg["watch"]["extensions"])
        found = list(archives.walk(folder, exts, recursive=cfg["watch"]["recursive"]))
        found.sort(key=lambda f: f[2], reverse=True)
        files = [f[0] for f in found[: self.n.value()]]
        self.table.setRowCount(0)
        fmts, sources, times, problems = {}, set(), [], 0
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for p in files:
                prob, t, src, fmt, dur, rate = "", "-", "-", "-", "-", "-"
                try:
                    r = parser.parse(p)
                    if r is None:
                        prob, fmt = "unparseable name", "none"
                    else:
                        t, src, fmt = r.time.isoformat(sep=" ", timespec="milliseconds"), r.source, r.fmt
                        times.append(r.time)
                        sources.add(r.source)
                        if r.fmt == "mtime":
                            prob = "name not understood: using file time"
                except Exception as e:
                    prob = f"{type(e).__name__}: {e}"
                try:
                    info = audio.info(p)
                    dur, rate = f"{info['duration']:.1f}", f"{info['samplerate']} / {info['channels']}"
                    if info["expected_bytes"] and os.path.getsize(p) < info["expected_bytes"]:
                        prob = (prob + "; " if prob else "") + "truncated / still being written"
                except Exception as e:
                    prob = (prob + "; " if prob else "") + f"unreadable: {e}"
                fmts[fmt] = fmts.get(fmt, 0) + 1
                problems += bool(prob)
                row = self.table.rowCount()
                self.table.insertRow(row)
                for c, v in enumerate([os.path.relpath(p, folder), t, str(src), fmt, dur, rate, prob]):
                    it = QTableWidgetItem(v)
                    if prob:
                        it.setForeground(QColor(BAD_C if c == 6 else WARN_C))
                    self.table.setItem(row, c, it)
        finally:
            QApplication.restoreOverrideCursor()
        span = f"{min(times):%Y-%m-%d %H:%M} to {max(times):%Y-%m-%d %H:%M}" if times else "-"
        self.summary.setText(
            f"{len(files)} newest files: parsed as {', '.join(f'{k} {v}' for k, v in fmts.items()) or '-'}; "
            f"bird/box ids: {', '.join(sorted(map(str, sources))) or '-'}; times {span}; "
            f"<b style='color:{BAD_C if problems else OK_C}'>{problems} with problems</b>")


# ===================================================================== bird ==
class BirdPage(QWidget):
    """Everything about one bird. One instance, re-loaded for the selected bird."""

    def __init__(self, win: "MainWindow"):
        super().__init__()
        self.win = win
        self.name: str | None = None
        self._loading = False

        self.header = QLabel()
        self.header.setFont(QFont("", 12, QFont.Bold))
        self.subheader = _muted("")
        self.tabs = QTabWidget()
        self.tabs.addTab(self._overview_tab(), "Overview")
        self.tabs.addTab(self._settings_tab(), "Settings")
        self.names = FilenamesTab(lambda: self.win.bird_cfg(self.name))
        self.tabs.addTab(self.names, "Filenames")
        self.tabs.addTab(self._reference_tab(), "Song reference")
        self.tabs.addTab(self._tools_tab(), "Tools")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.header)
        lay.addWidget(self.subheader)
        lay.addWidget(self.tabs)

    # ---------------------------------------------------------------- tabs --
    def _overview_tab(self) -> QWidget:
        w = QWidget()
        grid = QGridLayout()
        self.cards = {}
        for i, (k, label) in enumerate([("song", "Song today"), ("usual", "vs usual by now"), ("model", "vs model"),
                                        ("first", "First song"), ("last", "Last song"),
                                        ("files", "Files today"), ("newest", "Newest file"),
                                        ("pending", "Waiting"), ("errors", "Errors today"),
                                        ("state", "Watcher")]):
            box = QFrame()
            box.setFrameShape(QFrame.StyledPanel)
            v = QVBoxLayout(box)
            val = QLabel("-")
            val.setFont(QFont("", 14, QFont.Bold))
            v.addWidget(val)
            v.addWidget(_muted(label))
            grid.addWidget(box, i // 5, i % 5)
            self.cards[k] = val
        self.days = _table(["Day", "Files", "Song (min)", "First song", "Last song", "Errors"])
        self.err_lbl = QLabel()
        self.err_lbl.setStyleSheet(f"color:{BAD_C}; font-weight:bold")
        self.err_lbl.setWordWrap(True)
        self.err_lbl.hide()
        rb = QHBoxLayout()
        for text, fn in (("Open today's report", self.open_today),
                         ("Open overview report", lambda: open_path(self.cfg().output_dir / "reports" / "index.html")),
                         ("Open sound map", lambda: open_path(self.cfg().output_dir / "reports" / "index.html", "map")),
                         ("Open output folder", lambda: open_path(self.cfg().output_dir)),
                         ("Open recordings folder", lambda: open_path(Path(self.cfg()["watch"]["roots"][0])))):
            b = QPushButton(text)
            b.clicked.connect(fn)
            rb.addWidget(b)
        rb.addStretch()
        lay = QVBoxLayout(w)
        lay.addWidget(self.err_lbl)
        lay.addLayout(grid)
        lay.addLayout(rb)
        lay.addWidget(QLabel("Last 7 days"))
        lay.addWidget(self.days, 1)
        return w

    def _settings_tab(self) -> QWidget:
        w = QWidget()
        box = QGroupBox("Bird")
        f = QFormLayout(box)
        self.f_roots = make_field("dirlist", None)
        self.f_species = make_field("editchoice", list(SPECIES))
        self.f_enabled = make_field("bool", None)
        self.f_output = make_field("dir", None)
        self.f_ref_date = make_field("optdate", "set")
        self.f_day_label = make_field("str", None)
        self.f_ref_date.setToolTip("Day 0 for 'days since' in the reports: the hatch date, or the first day in the "
                                   "sound box. Not set: taken from Chirp's day folders (dph46, day_3, ...), "
                                   "if the recordings are in such folders.")
        self.f_day_label.w.setPlaceholderText("auto: from the folder names (dph, day), else 'day'")
        self.f_species.setToolTip("A species name from the list, or Perch class name(s), comma-separated "
                                  "(e.g. Serinus canaria). Used for the 'bird sound' score.")
        self.f_output.setToolTip("Leave empty for <station output folder>/<bird name>.")
        f.addRow("Recordings folder(s)", self.f_roots)
        f.addRow("Species ⓘ", self.f_species)
        f.addRow("Watch this bird", self.f_enabled)
        f.addRow("Output folder ⓘ", self.f_output)
        f.addRow("Reference date (day 0) ⓘ", self.f_ref_date)
        f.addRow("Day label", self.f_day_label)
        for fld in (self.f_roots, self.f_species, self.f_enabled, self.f_output, self.f_ref_date, self.f_day_label):
            fld.changed.connect(self._changed)
        keep = lambda k: not any(k == s or k.startswith(s + ".") for s in  # noqa: E731
                                 STATION_ONLY + BIRD_FIELDS + ["song.reference.by_source"])
        self.form = SettingsForm(keep, override=True)
        self.form.changed.connect(self._changed)
        self.form.extra.addWidget(box)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.form)
        return w

    def _reference_tab(self) -> QWidget:
        w = QWidget()
        intro = _muted(
            "Song is found by comparing each 5 s window with song examples: this bird's own (best), else "
            "the species library shared by all birds of its species, else Perch's species score (which also "
            "fires on calls). No songs of this bird yet? 1) Make starter clips from its recordings, "
            "2) choose the song clips among them (or pick song from the sound map), save them as its "
            "reference, 3) re-score.")
        self.ref_state = QLabel()
        self.ref_state.setWordWrap(True)
        self.ref_state.setStyleSheet("font-weight:bold")
        rb = QGroupBox("This bird's reference and threshold")
        f = QFormLayout(rb)
        self.f_ref = make_field("dirlist", None)
        self.f_thr = make_field("optfloat", (0.0, 1.0, 0.01, 0.5))
        self.f_ref.changed.connect(self._changed)
        self.f_thr.changed.connect(self._changed)
        f.addRow("Reference song folder(s)", self.f_ref)
        f.addRow("Song threshold", self.f_thr)
        r = QHBoxLayout()
        b = QPushButton("Choose clips…")
        b.setToolTip("Clips with spectrograms and tick boxes, and the sound map: pick this bird's song, save it "
                     "as its reference or add it to the species library.")
        b.clicked.connect(lambda: self.choose_clips())
        r.addWidget(b)
        for text, fn, tip in (
                ("Re-score from stored embeddings", self.rescore,
                 "After changing the reference: fast, no Perch run. Saves first."),
                ("Re-flag at this threshold", self.rethreshold,
                 "Uses stored scores (fast). Saves the threshold first.")):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            r.addWidget(b)
        r.addStretch()
        f.addRow(r)

        spb = QGroupBox("Species library (song examples shared by all birds of the species)")
        sl = QHBoxLayout(spb)
        self.species_lbl = QLabel()
        self.species_lbl.setWordWrap(True)
        sl.addWidget(self.species_lbl, 1)
        for text, fn in (("Open folder", lambda: self._species_folder() and open_path(self._species_folder())),
                         ("Review…", lambda: self._species_folder() and self.choose_clips(self._species_folder()))):
            b = QPushButton(text)
            b.clicked.connect(fn)
            sl.addWidget(b)

        sb = QGroupBox("Starter clips (for a bird whose songs you do not have yet)")
        g = QGridLayout(sb)
        self.n_clips = QSpinBox()
        self.n_clips.setRange(5, 500)
        self.n_clips.setValue(40)
        self.like = QLineEdit()
        self.like.setPlaceholderText("optional: a song example file or folder to seed from "
                                     "(default: the species library, when it has songs)")
        bl = QPushButton("Browse...")
        bl.clicked.connect(self._browse_like)
        self.replace = QCheckBox("replace existing clips")
        g.addWidget(QLabel("Clips:"), 0, 0)
        g.addWidget(self.n_clips, 0, 1)
        g.addWidget(self.like, 0, 2)
        g.addWidget(bl, 0, 3)
        g.addWidget(self.replace, 0, 4)
        g.setColumnStretch(2, 1)
        r2 = QHBoxLayout()
        for text, fn in (("1. Make starter clips", self.make_starter),
                         ("2. Choose the song clips…", self.choose_starter),
                         ("Open clips folder", lambda: open_path(self.cfg().output_dir / "starter_reference"))):
            b = QPushButton(text)
            b.clicked.connect(fn)
            r2.addWidget(b)
        r2.addStretch()
        g.addLayout(r2, 1, 0, 1, 5)
        lay = QVBoxLayout(w)
        lay.addWidget(intro)
        lay.addWidget(self.ref_state)
        lay.addWidget(rb)
        lay.addWidget(spb)
        lay.addWidget(sb)
        lay.addStretch()
        return w

    def _tools_tab(self) -> QWidget:
        w = QWidget()
        a = QGroupBox("Analysis (this bird)")
        al = QGridLayout(a)
        for i, (text, fn, tip) in enumerate((
                ("Analyse everything now", lambda: self.run(["scan"]),
                 "Process all new files of this bird once, then write its reports."),
                ("Rewrite reports", lambda: self.run(["report"]), ""),
                ("Re-run Perch on all files...", self.redo,
                 "Needed after changing Perch settings (window, model). Slow."),
                ("Rebuild sound map", lambda: self.run(["map"]),
                 "Map of this bird's sounds (similar windows close together), then the reports. "
                 "It is also rebuilt by itself as the data grows."))):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            al.addWidget(b, 0, i)
        ex = QGroupBox("Export (this bird)")
        el = QGridLayout(ex)
        for i, (text, fn, tip) in enumerate((
                ("Export tables (CSV)", lambda: self.run(["export-tables"]),
                 "days.csv (one row per day: song time, bouts, bout length, first/last song...) and bouts.csv "
                 "(one row per song bout). Also written with every overview report."),
                ("Open tables folder", lambda: open_path(self.cfg().output_dir / "reports" / "data"), ""),
                ("Export song clips...", self.export_clips,
                 "Cut song bouts of chosen days to WAV files (for SAP, Praat, Avisoft...)."),
                ("Open clips folder", lambda: open_path(self.cfg().output_dir / "song_clips"), ""))):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            el.addWidget(b, 0, i)
        dv = QGroupBox("Song development (optional; switch on in Settings > Song development)")
        dl = QGridLayout(dv)
        for i, (text, fn, tip) in enumerate((
                ("Update development plots", lambda: self.run(["development"]),
                 "Similarity to the final / tutor song, variability and day-to-day change, then the reports."),
                ("Compute tutor similarity", lambda: self.run(["development", "--tutor"]),
                 "Embed the tutor / adult song folders (Settings > Song development) with Perch once."),
                ("Redo syllables now", lambda: self.run(["development", "--syllables"]),
                 "Syllable types and syntax are redone with the report when a new day of song comes in; this "
                 "redoes them now (e.g. after changing the syllable settings). Bouts cut before are reused."))):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            dl.addWidget(b, 0, i)
        lab = QGroupBox("Train a song detector from labelled examples (optional)")
        ll = QGridLayout(lab)
        self.n_label = QSpinBox()
        self.n_label.setRange(10, 5000)
        self.n_label.setValue(150)
        self.label_dir = make_field("dir", None)
        ll.addWidget(QLabel("1. Copy"), 0, 0)
        ll.addWidget(self.n_label, 0, 1)
        ll.addWidget(QLabel("files to label into"), 0, 2)
        ll.addWidget(self.label_dir, 0, 3)
        b = QPushButton("Copy")
        b.clicked.connect(self.sample)
        ll.addWidget(b, 0, 4)
        ll.addWidget(QLabel("2. Move each file from to_label into song or not_song (delete unclear ones)."),
                     1, 0, 1, 5)
        ll.addWidget(QLabel("3."), 2, 0)
        b = QPushButton("Train from song / not_song")
        b.clicked.connect(self.train)
        ll.addWidget(b, 2, 1, 1, 2)
        b = QPushButton("Train from the reference (no labelling)")
        b.setToolTip("Learn song vs. calls/noise from this bird's own analysed windows: those its song "
                     "reference is sure about (score >= 0.7 song, < 0.3 not song). Helps when short song "
                     "phrases score too low or calls too high. Then re-score.")
        b.clicked.connect(self.train_from_scores)
        ll.addWidget(b, 3, 1, 1, 2)
        ll.setColumnStretch(3, 1)
        note = _muted("Commands run in the background. If the watcher is running it pauses this bird while "
                      "the command works (other birds continue), and picks up the result afterwards.")
        lay = QVBoxLayout(w)
        lay.addWidget(a)
        lay.addWidget(ex)
        lay.addWidget(dv)
        lay.addWidget(lab)
        lay.addWidget(note)
        lay.addStretch()
        return w

    # ------------------------------------------------------------- loading --
    def bird(self) -> dict:
        return self.win.station.get(self.name)

    def cfg(self):
        return self.win.bird_cfg(self.name)

    def load(self, name: str):
        self.name = name
        b = self.bird()
        st = self.win.station
        self._loading = True
        try:
            self.f_roots.set([str(r) for r in ([b["roots"]] if isinstance(b.get("roots"), str)
                                               else b.get("roots") or [b.get("root")])])
            sp = b.get("species") or ""
            self.f_species.set(", ".join(sp) if isinstance(sp, list) else sp)
            self.f_enabled.set(b.get("enabled", True))
            self.f_output.set(b.get("output") or "")
            self.f_ref_date.set(b.get("ref_date"))
            self.f_day_label.set(b.get("day_label"))
            self.f_output.w.setPlaceholderText(str(st.root_dir / name))
            self.f_ref.set(b.get("reference") or [])
            self.f_thr.set(b.get("threshold"))
            self.form.load(st.inherited(b), b.get("overrides") or {})
        finally:
            self._loading = False
        self.names.reset()
        self._header()
        self._ref_state()
        self.refresh()

    def _header(self):
        b = self.bird()
        sp = b.get("species") or "species: station default"
        self.header.setText(f"{b['name']}{'' if b.get('enabled', True) else '  (not watched)'}")
        roots = self.f_roots.get()
        self.subheader.setText(f"{', '.join(sp) if isinstance(sp, list) else sp}  ·  "
                               f"{'; '.join(roots) or 'no folder'}  ·  output {self.cfg().output_dir}")

    def _changed(self):
        if self._loading:
            return
        self.commit()
        self.win.changed()
        self._header()
        self._ref_state()

    def _species_folder(self) -> Path | None:
        from chirpwatcher.song import ensure_species_folder
        f = ensure_species_folder(self.cfg())
        if f is None:
            QMessageBox.information(self, "No species", "Set this bird's species first (Settings tab).")
        return f

    def _ref_state(self):
        """Which song examples this bird is scored against."""
        from chirpwatcher.song import _audio_files, ensure_species_folder, species_files
        try:
            cfg = self.cfg()
            sp = ensure_species_folder(cfg)
            n_sp = len(species_files(cfg))
            own = [r for r in self.f_ref.get() if r]
            n_own = len(_audio_files(own)) if own else 0
        except Exception as err:  # noqa: BLE001
            self.ref_state.setText(f"Reference: {err}")
            return
        self.species_lbl.setText(f"<b>{sp.name}</b>: {n_sp} song files" if sp else "No species set (Settings tab).")
        self.species_lbl.setToolTip(str(sp or ""))
        if cfg["song"]["method"] not in ("auto", "reference"):
            txt, c = f"Scoring method: {cfg['song']['method']} (set in Settings)", MUTED_C
        elif cfg.head_path.exists() and cfg["song"]["method"] == "auto":
            txt, c = "Scored by the trained detector (Tools tab).", OK_C
        elif n_own:
            txt, c = f"Scored against this bird's own song: {n_own} files.", OK_C
        elif own:
            txt, c = "The reference folder(s) below have no audio files.", BAD_C
        elif n_sp:
            txt, c = (f"No own reference: scored against the species library ({n_sp} files), with the lower "
                      "species threshold (0.4) unless you set one.", WARN_C)
        else:
            txt, c = ("No song examples: 'song' is Perch's species score, which also counts calls. Make starter "
                      "clips, or add songs to the species library.", BAD_C)
        self.ref_state.setText(txt)
        self.ref_state.setStyleSheet(f"font-weight:bold; color:{c}")

    def commit(self):
        if self.name is None or self.name not in self.win.station.names():
            return
        b = self.bird()
        roots = self.f_roots.get()
        b.pop("root", None)
        b.pop("roots", None)
        if len(roots) == 1:
            b["root"] = roots[0]
        elif roots:
            b["roots"] = roots
        sp = (self.f_species.get() or "")
        sp = str(sp).strip()
        parts = [s.strip() for s in sp.split(",") if s.strip()]
        b["species"] = parts[0] if len(parts) == 1 else (parts or None)
        b["enabled"] = bool(self.f_enabled.get())
        b["output"] = self.f_output.get() or None
        b["ref_date"] = self.f_ref_date.get()
        b["day_label"] = self.f_day_label.get()
        b["reference"] = self.f_ref.get() or None
        b["threshold"] = self.f_thr.get()
        b["overrides"] = self.form.collect_overrides(b.get("overrides"))
        for k in [k for k, v in b.items() if v is None or v == {}]:
            del b[k]
        self.win.sync_bird_item(self.name)

    # ------------------------------------------------------------- refresh --
    def refresh(self):
        if self.name is None or self.name not in self.win.station.names():
            return
        from chirpwatcher.station_report import bird_summary
        cfg = self.cfg()
        s = bird_summary(cfg)
        live = self.win.live_bird(self.name)
        err = live.get("error")
        color, htxt = _health(cfg, s, self.bird().get("enabled", True), err)
        c = self.cards
        c["song"].setText(f"{s['song_sec_today'] / 60:.1f} min")
        c["usual"].setText(s.get("usual_text", "-") + (f"\n(usual {s['usual'] / 60:.0f} min)" if s.get("usual") else ""))
        c["usual"].setStyleSheet(f"color:{s.get('usual_color', MUTED_C)}")
        c["model"].setText(_model_cell(s, wrap=True))
        c["model"].setStyleSheet(f"color:{_model_color(s)}")
        c["model"].setToolTip(_MODEL_TIP)
        c["first"].setText((s["first_song"] or "-")[11:16] or "-")
        c["last"].setText((s["last_song"] or "-")[11:16] or "-")
        c["files"].setText(f"{s['files_today']:,}")
        c["newest"].setText(htxt.replace("newest file ", ""))
        c["newest"].setStyleSheet(f"color:{color}")
        c["pending"].setText(f"{s['pending']:,}")
        c["errors"].setText(str(s["errors_today"]))
        c["errors"].setStyleSheet(f"color:{BAD_C}" if s["errors_today"] else "")
        c["state"].setText(live.get("state", "not running") if self.win.watcher_pid else "not running")
        from chirpwatcher.alerts import active as active_alerts
        al = active_alerts(self.win.station.root_dir).get(self.name, [])
        msg = ([f"Watcher error for this bird: {err}"] if err else []) + [f"⚠ {a}" for a in al if "processing stopped" not in a]
        self.err_lbl.setText("\n".join(msg))
        self.err_lbl.setVisible(bool(msg))
        self.days.setRowCount(0)
        for d, n, sec, fs, ls, e in s.get("day_rows", []):
            k = self.days.rowCount()
            self.days.insertRow(k)
            for col, v in enumerate([str(d), f"{n:,}", f"{(sec or 0) / 60:.1f}", (fs or "-")[11:16] or "-",
                                     (ls or "-")[11:16] or "-", str(e or 0)]):
                it = QTableWidgetItem(v)
                if col:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.days.setItem(k, col, it)

    # ------------------------------------------------------------- actions --
    def run(self, args):
        self.win.commands.run(args, bird=self.name)

    def export_clips(self):
        d = ExportClipsDialog(self, self.cfg())
        if d.exec_():
            self.run(d.args())

    def open_today(self):
        cfg = self.cfg()
        day = (dt.datetime.now() - dt.timedelta(hours=int(cfg["report"]["day_start_hour"]))).date()
        p = cfg.output_dir / "reports" / f"{day}.html"
        open_path(p if p.exists() else cfg.output_dir / "reports" / "index.html")

    def rescore(self):
        if confirm(self, "Re-score?", f"Re-score every file of {self.name} with the current reference? "
                   "Song scores, song flags and bouts are replaced (no Perch run; a few seconds to minutes). "
                   "Reports change accordingly.", ok="Re-score"):
            self.run(["rescore"])

    def rethreshold(self):
        thr = self.f_thr.get()
        if not confirm(self, "Re-flag files?",
                       f"Re-flag every file of {self.name} as song / not song at threshold "
                       f"{'the method default' if thr is None else f'{thr:.3f}'}? Song files, bouts and song "
                       "time change; the threshold is saved.", ok="Re-flag"):
            return
        self.run(["rethreshold"] + ([] if thr is None else ["--threshold", f"{thr:.3f}"]))

    def _browse_like(self):
        p, _ = QFileDialog.getOpenFileName(self, "Song example (WAV)", "", "Audio (*.wav *.flac)")
        if p:
            self.like.setText(p)

    def make_starter(self):
        args = ["starter-reference", "--clips", str(self.n_clips.value())]
        if self.like.text().strip():
            args += ["--like", self.like.text().strip()]
        if self.replace.isChecked():
            base = self.cfg().output_dir / "starter_reference"
            n = len(list(base.rglob("*.wav"))) if base.exists() else 0
            if n and not confirm(self, "Replace starter clips?",
                                 f"Delete the {n} existing clips in\n{base}\nand make new ones? Clips you "
                                 "reviewed (or kept) there are lost.", ok="Delete and replace"):
                return
            args.append("--replace")
        self.run(args)

    def choose_clips(self, folder: Path | None = None):
        from chirpwatcher.gui.clips import ClipChooser
        if self.name is None:
            return
        dlg = ClipChooser(self, self.cfg(), self.name, folder)
        dlg.finished.connect(lambda _r: self._ref_state())
        dlg.show()

    def choose_starter(self):
        base = self.cfg().output_dir / "starter_reference"
        dirs = [p for p in sorted(base.glob("*")) if p.is_dir() and p.name != "_removed_clips"] \
            if base.exists() else []
        if not dirs:
            QMessageBox.information(self, "No clips", f"No starter clips in {base} yet. Make them first.")
            return
        self.choose_clips(dirs[0] if len(dirs) == 1 else base)

    def use_reference_folder(self, folder: Path, saved: str):
        """After the clip chooser saved clips to `folder`: make it (part of) the reference, save, re-score."""
        refs = [r for r in self.f_ref.get() if r]
        same = [r for r in refs if Path(r).resolve() == Path(folder).resolve()]
        if not same:
            if refs:
                box = QMessageBox(self)
                box.setWindowTitle("Song reference")
                box.setText(saved + "\n\nThis bird's reference is now:\n" + "\n".join(refs))
                add = box.addButton("Use both", QMessageBox.AcceptRole)
                rep = box.addButton("Use only the new clips", QMessageBox.AcceptRole)
                box.addButton("Keep the reference as it is", QMessageBox.RejectRole)
                box.exec_()
                if box.clickedButton() not in (add, rep):
                    return
                refs = refs + [str(folder)] if box.clickedButton() is add else [str(folder)]
            else:
                refs = [str(folder)]
            self.f_ref.set(refs)
            self._changed()
            saved += "\n\nThe bird's reference is set to use them."
        if self.win.save() and QMessageBox.question(
                self, "Re-score?", saved + "\n\nRe-score this bird's files with the reference now?") \
                == QMessageBox.Yes:
            self.run(["rescore"])
        self._ref_state()

    def redo(self):
        if QMessageBox.question(self, "Re-run Perch?",
                                "Re-run Perch on every file of this bird. This takes about as long as the "
                                "original analysis (roughly 10-25 min per day of recordings). Continue?") \
                == QMessageBox.Yes:
            self.run(["scan", "--redo-perch"])

    def sample(self):
        d = self.label_dir.get()
        if not d:
            QMessageBox.warning(self, "Folder", "Choose a folder for the labelling files.")
            return
        self.run(["sample", "--n", str(self.n_label.value()), "--out", d])

    def train(self):
        d = Path(self.label_dir.get() or ".")
        if not (d / "song").is_dir() or not (d / "not_song").is_dir():
            QMessageBox.warning(self, "Labels", f"Expected folders {d / 'song'} and {d / 'not_song'}.")
            return
        head = self.cfg().head_path
        if head.exists() and not confirm(self, "Replace the trained detector?",
                                         f"{head} exists. Train a new one from {d} and replace it?",
                                         ok="Replace"):
            return
        self.run(["train", "--song", str(d / "song"), "--not-song", str(d / "not_song")])

    def train_from_scores(self):
        head = self.cfg().head_path
        if head.exists() and not confirm(self, "Replace the trained detector?",
                                         f"{head} exists. Train a new one from the reference scores "
                                         "and replace it?", ok="Replace"):
            return
        self.run(["train", "--from-scores"])


# ============================================================ add a bird ====
class AddBirdDialog(QDialog):
    def __init__(self, win: "MainWindow", template: dict | None = None):
        super().__init__(win)
        self.win = win
        self.template = template
        self.setWindowTitle("Duplicate bird" if template else "Add a bird")
        self.name = QLineEdit()
        self.root = make_field("dir", "archive")
        self.species = make_field("editchoice", list(SPECIES))
        self.ref = make_field("dir", None)
        self.preview = _muted("Choose the folder its recorder writes to; the newest file names are checked here.")
        self.root.changed.connect(self._preview)
        if template:
            sp = template.get("species") or "zebra finch"
            self.species.set(", ".join(sp) if isinstance(sp, list) else sp)
            self.name.setText(template["name"] + "_2")
        f = QFormLayout()
        f.addRow("Name (becomes a folder name)", self.name)
        f.addRow("Recordings folder", self.root)
        f.addRow("Species", self.species)
        f.addRow("Reference song folder (optional)", self.ref)
        self.ref.setToolTip("Folder with this bird's song (WAV). Leave empty if you have none yet: make "
                            "starter clips later on the Song reference tab.")
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(f)
        lay.addWidget(self.preview)
        lay.addWidget(bb)
        self.resize(720, 260)

    def _preview(self):
        from chirpwatcher.filenames import FilenameParser
        from itertools import islice

        from chirpwatcher import archives
        folder = self.root.get()
        if not (os.path.isdir(folder) or archives.is_archive(folder)):
            self.preview.setText("Folder not found.")
            return
        cfg = self.win.station.base_config()
        exts = tuple(e.lower() for e in cfg["watch"]["extensions"])
        found = list(islice(archives.walk(folder, exts), 20000))
        if not self.name.text().strip():
            self.name.setText(Path(folder).stem if archives.is_archive(folder) else Path(folder).name)
        if not found:
            self.preview.setText("No recordings in this folder yet (fine for a new bird).")
            return
        found.sort(key=lambda f: f[2], reverse=True)
        files = [f[0] for f in found]
        parser = FilenameParser(cfg["filenames"], [folder])
        fmts, times = {}, []
        for p in files[:50]:
            r = parser.parse(p)
            fmt = r.fmt if r else "unparseable"
            fmts[fmt] = fmts.get(fmt, 0) + 1
            if r:
                times.append(r.time)
        span = f"{min(times):%Y-%m-%d %H:%M} to {max(times):%Y-%m-%d %H:%M}" if times else "-"
        bad = fmts.get("unparseable", 0) + fmts.get("mtime", 0)
        self.preview.setText(
            f"{len(files):,} recordings. Newest {min(50, len(files))} names: "
            f"{', '.join(f'{k} {v}' for k, v in fmts.items())}; times {span}."
            + (f" <b style='color:{WARN_C}'>{bad} not understood: check the Filenames tab after adding.</b>"
               if bad else ""))

    def accept(self):
        name = self.name.text().strip()
        if not NAME_RE.fullmatch(name):
            QMessageBox.warning(self, "Name", "Use letters, digits, '.', '_' or '-' (no spaces).")
            return
        if name in self.win.station.names():
            QMessageBox.warning(self, "Name", f"There is already a bird called {name}.")
            return
        if not self.root.get():
            QMessageBox.warning(self, "Folder", "Choose the bird's recordings folder.")
            return
        b = copy.deepcopy(self.template) if self.template else {}
        for k in ("root", "roots", "output", "reference"):
            b.pop(k, None)
        b.update(name=name, root=self.root.get())
        sp = str(self.species.get() or "").strip()
        if sp:
            b["species"] = sp
        if self.ref.get():
            b["reference"] = [self.ref.get()]
        self.bird = b
        super().accept()


# ============================================================== main window ==
class MainWindow(QMainWindow):
    def __init__(self, path: str | None):
        super().__init__()
        self.prefs = QSettings("ChirpWatcher", "gui")
        # recordings for the report pages (spectrograms with nothing to allow), also for pages opened by hand
        import threading
        from chirpwatcher import recserve
        threading.Thread(target=recserve.ensure_running, args=(python_exe(),), daemon=True).start()
        self.path: str | None = None
        self.station = Station()
        self.dirty = False
        self.watcher_pid: int | None = None
        self.status: dict = {}
        self.stop_sent_at: dt.datetime | None = None
        self._summaries: dict = {}

        # --- top bar: the watcher
        self.state = QLabel("-")
        self.state.setFont(QFont("", 11, QFont.Bold))
        self.btn_start, self.btn_stop = QPushButton("Start watching"), QPushButton("Stop")
        self.btn_start.clicked.connect(self.start)
        self.btn_stop.clicked.connect(self.stop)
        b_dash = QPushButton("Open station dashboard")
        b_dash.clicked.connect(lambda: open_path(self.station.index_path))
        self.banner = QLabel()
        self.banner.setWordWrap(True)
        self.banner.setStyleSheet(f"color:{WARN_C}; font-weight:bold")
        self.banner.hide()
        top = QHBoxLayout()
        top.addWidget(self.state)
        top.addStretch()
        top.addWidget(b_dash)
        top.addWidget(self.btn_start)
        top.addWidget(self.btn_stop)

        # --- left: station entries + birds
        self.list = QListWidget()
        self.list.setMinimumWidth(190)
        self.list.currentRowChanged.connect(self._select)
        self.list.itemChanged.connect(self._item_changed)
        b_add, b_dup, b_rem = QPushButton("Add..."), QPushButton("Duplicate..."), QPushButton("Remove")
        b_add.clicked.connect(self.add_bird)
        b_dup.clicked.connect(self.duplicate_bird)
        b_rem.clicked.connect(self.remove_bird)
        lb = QHBoxLayout()
        for b in (b_add, b_dup, b_rem):
            lb.addWidget(b)
        b_exp, b_imp = QPushButton("Export settings..."), QPushButton("Import bird...")
        b_exp.setToolTip("Write the selected bird's settings to a file (by default into its output folder), "
                         "to take the bird to another PC with its output folder.")
        b_imp.setToolTip("Add a bird from its settings file (Export settings on the other PC). Copy its output "
                         "folder into this station's output folder first to keep its analysis.")
        b_exp.clicked.connect(self.export_bird)
        b_imp.clicked.connect(self.import_bird)
        lb2 = QHBoxLayout()
        lb2.addWidget(b_exp)
        lb2.addWidget(b_imp)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(self.list)
        ll.addLayout(lb)
        ll.addLayout(lb2)
        ll.addWidget(_muted("Tick = watched. Dot: green new files arriving, amber/red none for a while "
                            "(watch.stale_minutes), grey off or no files."))

        # --- right: pages
        self.station_page = StationPage(self)
        self.defaults_page = DefaultsPage(self)
        self.bird_page = BirdPage(self)
        self.stack = QStackedWidget()
        for w in (self.station_page, self.defaults_page, self.bird_page):
            self.stack.addWidget(w)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(self.stack)
        split.setStretchFactor(1, 1)
        split.setSizes([220, 1000])

        self.commands = CommandPanel(self)
        vsplit = QSplitter(Qt.Vertical)
        vsplit.addWidget(split)
        vsplit.addWidget(self.commands)
        vsplit.setStretchFactor(0, 1)
        vsplit.setSizes([700, 160])

        central = QWidget()
        cl = QVBoxLayout(central)
        cl.addLayout(top)
        cl.addWidget(self.banner)
        cl.addWidget(vsplit, 1)
        self.setCentralWidget(central)

        tb = self.addToolBar("File")
        tb.setMovable(False)
        for text, fn, key in (("New station", self.new, "Ctrl+N"), ("Open...", self.open, "Ctrl+O"),
                              ("Save", self.save, "Ctrl+S"), ("Save as...", self.save_as, "Ctrl+Shift+S"),
                              ("Import old config as bird...", self.import_config, None)):
            a = QAction(text, self)
            if key:
                a.setShortcut(key)
            a.triggered.connect(fn)
            if fn == self.open:  # Open...: click for a file dialog, the arrow for the recent stations
                self.open_btn = QToolButton()
                self.open_btn.setDefaultAction(a)
                self.open_btn.setPopupMode(QToolButton.MenuButtonPopup)
                self.recent_menu = QMenu(self)
                self.recent_menu.aboutToShow.connect(self._recent_menu_update)
                self.open_btn.setMenu(self.recent_menu)
                a.setToolTip("Open a station file (Ctrl+O); the arrow: the recent ones")
                tb.addWidget(self.open_btn)
            else:
                tb.addAction(a)
        self.start_btn = QToolButton()
        self.start_btn.setText("On start")
        self.start_btn.setPopupMode(QToolButton.InstantPopup)
        self.start_menu = QMenu(self)
        self.start_group = QActionGroup(self)
        self.start_actions = {}
        for mode in START_MODES:
            a = self.start_menu.addAction(mode)
            a.setCheckable(True)
            a.setData(mode)
            self.start_group.addAction(a)
            self.start_actions[mode] = a
        self.start_menu.aboutToShow.connect(self._start_menu_update)
        self.start_group.triggered.connect(self._set_start_mode)
        self.start_btn.setMenu(self.start_menu)
        tb.addWidget(self.start_btn)
        self.path_lbl = QLabel()
        self.path_lbl.setStyleSheet(f"color:{MUTED_C}; margin-left:12px")
        tb.addWidget(self.path_lbl)
        ver = QLabel(f"ChirpWatcher {__version__}")
        ver.setToolTip(f"ChirpWatcher version {__version__}, from {Path(__file__).resolve().parent.parent}")
        ver.setTextInteractionFlags(Qt.TextSelectableByMouse)
        ver.setStyleSheet(f"color:{MUTED_C}; padding: 0 6px")
        self.statusBar().addPermanentWidget(ver)

        # Light or dark (theme.py): auto follows Windows, checked every 20 s
        from chirpwatcher.gui import theme
        self.theme_btn = QToolButton()
        self.theme_btn.setPopupMode(QToolButton.InstantPopup)
        self.theme_btn.setToolTip("Light or dark windows (auto: as Windows' app mode). The report pages have "
                                  "their own switch, in their top right corner.")
        menu, self.theme_group = QMenu(self), QActionGroup(self)
        for mode in theme.MODES:
            a = menu.addAction(mode)
            a.setCheckable(True)
            a.setData(mode)
            self.theme_group.addAction(a)
        self.theme_group.triggered.connect(lambda a: self._set_theme(a.data()))
        self.theme_btn.setMenu(menu)
        tb.addWidget(self.theme_btn)
        self._theme_label()
        self.theme_timer = QTimer(self)
        self.theme_timer.timeout.connect(self._theme_follow)
        self.theme_timer.start(20000)

        self.resize(1250, 900)
        if path and Path(path).exists():
            self.load(path)
        else:
            p, note = startup_choice(self.prefs.value("start_mode"), self.prefs.value("start_file"),
                                     self.prefs.value("last_config"), os.getcwd())
            if p:
                self.load(p)
            else:
                self.new(ask=False)
            if note:
                self.statusBar().showMessage(note, 15000)
        self._start_menu_update()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(2000)
        self.slow = QTimer(self)
        self.slow.timeout.connect(self.refresh_slow)
        self.slow.start(15000)
        self.refresh()
        self.refresh_slow()

    # ------------------------------------------------------------- station --
    def bird_cfg(self, name: str):
        return self.station.config_for(self.station.get(name))

    def live_bird(self, name: str) -> dict:
        return (self.status.get("birds") or {}).get(name, {}) if self.watcher_pid else {}

    def _rebuild_list(self, select: str | None = None):
        self.list.blockSignals(True)
        self.list.clear()
        for text in ("Station overview", "Station defaults"):
            it = QListWidgetItem(text)
            f = it.font()
            f.setBold(True)
            it.setFont(f)
            self.list.addItem(it)
        for b in self.station.birds:
            it = QListWidgetItem("● " + b["name"])
            it.setData(Qt.UserRole, b["name"])
            if self.station.legacy is None:
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked if b.get("enabled", True) else Qt.Unchecked)
            it.setForeground(QColor(MUTED_C))
            self.list.addItem(it)
        self.list.blockSignals(False)
        row = 0
        if select is not None:
            row = 2 + self.station.names().index(select) if select in self.station.names() else 0
        self.list.setCurrentRow(row)
        self._select(row)
        self._color_list()

    def sync_bird_item(self, name: str):
        for i in range(2, self.list.count()):
            it = self.list.item(i)
            if it.data(Qt.UserRole) == name:
                self.list.blockSignals(True)
                it.setCheckState(Qt.Checked if self.station.get(name).get("enabled", True) else Qt.Unchecked)
                self.list.blockSignals(False)

    def _item_changed(self, it: QListWidgetItem):
        name = it.data(Qt.UserRole)
        if not name:
            return
        self.station.get(name)["enabled"] = it.checkState() == Qt.Checked
        if self.bird_page.name == name:
            self.bird_page.load(name)
        self.changed()

    def _select(self, row: int):
        self.commit_page()
        if row == 0:
            self.stack.setCurrentWidget(self.station_page)
        elif row == 1:
            if self.station.legacy is not None:
                QMessageBox.information(self, "Single-bird config",
                                        "This is a single-bird config. Save it as a station to edit defaults.")
            self.defaults_page.load(self.station)
            self.stack.setCurrentWidget(self.defaults_page)
        elif row >= 2:
            name = self.list.item(row).data(Qt.UserRole)
            self.bird_page.load(name)
            self.stack.setCurrentWidget(self.bird_page)

    def select_bird(self, name: str):
        if name in self.station.names():
            self.list.setCurrentRow(2 + self.station.names().index(name))

    def commit_page(self):
        """Write the visible page's fields into the station object."""
        w = self.stack.currentWidget() if hasattr(self, "stack") else None
        if w is self.defaults_page and self.dirty:
            self.defaults_page.commit(self.station)
        elif w is self.bird_page:
            self.bird_page.commit()

    def changed(self):
        if self.stack.currentWidget() is self.defaults_page:
            self.defaults_page.commit(self.station)
        if not self.dirty:
            self.dirty = True
        self._title()

    def _title(self):
        name = self.path or "unsaved station"
        self.setWindowTitle(f"ChirpWatcher {__version__} - {Path(name).name}{' *' if self.dirty else ''}")
        self.path_lbl.setText(str(name))

    # ------------------------------------------------- what opens on start --
    def _start_mode(self) -> str:
        m = self.prefs.value("start_mode")
        return m if m in START_MODES else START_DEFAULT

    # ---- light or dark ------------------------------------------------------------------------
    def _theme_mode(self) -> str:
        from chirpwatcher.gui import theme
        m = self.prefs.value("theme", "auto")
        return m if m in theme.MODES else "auto"

    def _theme_label(self):
        from chirpwatcher.gui import theme
        m = self._theme_mode()
        self.theme_btn.setText({"auto": "◐ Theme: auto", "light": "☀ Theme: light",
                                "dark": "☾ Theme: dark"}[m])
        for a in self.theme_group.actions():
            a.setChecked(a.data() == m)
        self._theme_dark = theme.is_dark()

    def _set_theme(self, mode: str):
        from chirpwatcher.gui import theme
        self.prefs.setValue("theme", mode)
        theme.apply(mode)
        self._theme_label()

    def _theme_follow(self):
        """auto: Windows' app mode changed."""
        from chirpwatcher.gui import theme
        if self._theme_mode() == "auto" and theme.system_dark() != theme.is_dark():
            theme.apply("auto")
            self._theme_label()

    def _start_menu_update(self):
        last, f, cwd = self.prefs.value("last_config"), self.prefs.value("start_file"), os.getcwd()
        labels = {"empty": "An empty station",
                  "station": f"station.yaml where it is started (now {cwd}), else the last used",
                  "last": f"The last station used ({last or 'none yet'})",
                  "file": f"This file: {f} (choose another...)" if f else "A specific file..."}
        mode = self._start_mode()
        for m, a in self.start_actions.items():
            a.setText(labels[m])
            a.setChecked(m == mode)
        self.start_btn.setToolTip("What ChirpWatcher opens when started without a file:\n" + labels[mode]
                                  + "\n(a file given on the command line, chirpwatcher gui -c FILE, always wins)")

    def _set_start_mode(self, a):
        mode = a.data()
        if mode == "file":
            cur = self.prefs.value("start_file") or self.path or ""
            p, _ = QFileDialog.getOpenFileName(self, "Station to open on start", cur, "YAML (*.yaml *.yml)")
            if not p:
                self._start_menu_update()  # keep the previous choice
                return
            self.prefs.setValue("start_file", str(Path(p).resolve()))
        self.prefs.setValue("start_mode", mode)
        self._start_menu_update()
        self.statusBar().showMessage("On start: " + self.start_actions[mode].text(), 8000)

    # ------------------------------------------------------ recent stations --
    def recent(self) -> list[str]:
        return recent_read(self.prefs.value("recent"))

    def _remember(self, path: str):
        """The station just opened or saved: the last used, and first of the recent ones."""
        self.prefs.setValue("last_config", path)
        self.prefs.setValue("recent", json.dumps(recent_add(self.recent(), path)))

    def _recent_menu_update(self):
        m = self.recent_menu
        m.clear()
        there = [f for f in self.recent() if Path(f).is_file()]  # moved or deleted ones drop out
        self.prefs.setValue("recent", json.dumps(there))
        if not there:
            m.addAction("No recent stations").setEnabled(False)
        cur = os.path.normcase(self.path) if self.path else None
        for i, f in enumerate(there):
            a = m.addAction(f"{'&' + str(i + 1) if i < 9 else ' '}  {Path(f).name}  —  {Path(f).parent}")
            a.setToolTip(f)
            a.setCheckable(True)
            a.setChecked(os.path.normcase(f) == cur)
            a.triggered.connect(lambda _=False, f=f: self.open_recent(f))
        m.addSeparator()
        m.addAction("Open other...", self.open)
        c = m.addAction("Clear the list", lambda: self.prefs.setValue("recent", "[]"))
        c.setEnabled(bool(there))

    def open_recent(self, path: str):
        if self.path and os.path.normcase(path) == os.path.normcase(self.path):
            return
        if not Path(path).is_file():
            QMessageBox.warning(self, "Not there", f"{path}\n\nis not there any more; it is taken off the list.")
            self.prefs.setValue("recent", json.dumps([f for f in self.recent() if f != path]))
            return
        if not self._maybe_discard():
            return
        self.load(path)
        self.refresh()
        self.refresh_slow()

    # ---------------------------------------------------------- birds ops --
    def add_bird(self, template: dict | None = None):
        if self.station.legacy is not None:
            QMessageBox.information(self, "Single-bird config", "Convert this config to a station first "
                                    "(New station, then Import old config as bird).")
            return
        self.commit_page()
        d = AddBirdDialog(self, template if isinstance(template, dict) else None)
        if d.exec_() != QDialog.Accepted:
            return
        self.station.add(d.bird)
        self.changed()
        self._rebuild_list(select=d.bird["name"])

    def duplicate_bird(self):
        name = self.bird_page.name if self.stack.currentWidget() is self.bird_page else None
        if not name:
            QMessageBox.information(self, "Duplicate", "Select a bird to duplicate first.")
            return
        self.commit_page()
        self.add_bird(self.station.get(name))

    def remove_bird(self):
        name = self.bird_page.name if self.stack.currentWidget() is self.bird_page else None
        if not name:
            QMessageBox.information(self, "Remove", "Select a bird first.")
            return
        d = self.station.bird_dir(self.station.get(name))
        if QMessageBox.question(self, "Remove bird?", f"Remove {name} from the station?\n\nIts recordings and "
                                f"results are kept (in {d}); adding it again with the same name reuses them.") \
                != QMessageBox.Yes:
            return
        self.station.remove(name)
        self.bird_page.name = None
        self.changed()
        self._rebuild_list()

    def export_bird(self):
        name = self.bird_page.name if self.stack.currentWidget() is self.bird_page else None
        if not name:
            QMessageBox.information(self, "Export settings", "Select a bird first.")
            return
        self.commit_page()
        from chirpwatcher.birdfile import FILE, export_bird
        out_dir = self.station.bird_dir(self.station.get(name))
        f, _ = QFileDialog.getSaveFileName(self, f"Export {name}'s settings", str(out_dir / FILE),
                                           "Bird settings (*.yaml)")
        if not f:
            return
        try:
            path = export_bird(self.station, name, f)
        except Exception as e:
            QMessageBox.warning(self, "Cannot export", str(e))
            return
        inside = Path(path).parent.resolve() == out_dir.resolve()
        QMessageBox.information(self, "Exported", f"{name}'s settings: {path}\n\nOn the other PC: copy {out_dir} into "
                                "its station's output folder" + ("" if inside else " and take this file along")
                                + ", then Import bird... there and choose where its recordings are "
                                "(folder or .7z/.zip archive). Recordings analysed here are found again there by "
                                "their path inside it.")

    def import_bird(self):
        if self.station.legacy is not None:
            QMessageBox.information(self, "Import", "Start a New station first, then import birds into it.")
            return
        self.commit_page()
        from chirpwatcher.birdfile import FILE, import_bird, read_bird_file
        f, _ = QFileDialog.getOpenFileName(self, "Bird settings file (in the bird's copied output folder)",
                                           str(self.station.root_dir), f"Bird settings ({FILE} *.yaml)")
        if not f:
            return
        try:
            data = read_bird_file(f)
        except ValueError as e:
            QMessageBox.warning(self, "Cannot import", str(e))
            return
        b = data["bird"]
        name = b.get("name")
        while name in self.station.names():
            from PyQt5.QtWidgets import QInputDialog
            name, ok = QInputDialog.getText(self, "Name taken", f"This station already has {name}. Import it as:",
                                            text=f"{name}_2")
            if not ok or not name:
                return
        was = data.get("analysed_root")
        box = QMessageBox(self)
        box.setWindowTitle(f"Import {name}: its recordings")
        box.setText(f"Where are {name}'s recordings on this PC?\n\nAnalysed in: {was}\n\nChoose the folder or the "
                    ".7z/.zip archive that holds them (same folders inside, e.g. day_3/...).")
        b_arc = box.addButton("Archive...", QMessageBox.AcceptRole)
        b_dir = box.addButton("Folder...", QMessageBox.AcceptRole)
        b_keep = box.addButton("Same place", QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Cancel)
        box.exec_()
        start = str(Path(f).parent.parent.parent)
        if box.clickedButton() is b_arc:
            root, _ = QFileDialog.getOpenFileName(self, f"{name}'s recordings: archive", start, "Archives (*.7z *.zip)")
        elif box.clickedButton() is b_dir:
            root = QFileDialog.getExistingDirectory(self, f"{name}'s recordings: folder", start)
        elif box.clickedButton() is b_keep:
            root = None
        else:
            return
        if root == "":
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            bird, notes = import_bird(self.station, data, root=root, name=name)
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Cannot import", str(e))
            return
        QApplication.restoreOverrideCursor()
        self.changed()
        self._rebuild_list(select=bird["name"])
        QMessageBox.information(self, "Imported", f"{bird['name']} added (save the station to keep it).\n\n"
                                + "\n".join("• " + n for n in notes))

    def import_config(self):
        if self.station.legacy is not None:
            QMessageBox.information(self, "Import", "Start a New station first, then import configs into it.")
            return
        files, _ = QFileDialog.getOpenFileNames(self, "Old single-bird config(s)", self.path or "",
                                                "YAML (*.yaml *.yml)")
        added = None
        for f in files:
            try:
                if is_station_file(f):
                    raise ValueError("this is a station file, not a single-bird config")
                b = bird_from_config(f, self.station)
                self.station.add(b)
                added = b["name"]
            except Exception as e:
                QMessageBox.warning(self, "Cannot import", f"{f}\n\n{e}")
        if added:
            self.changed()
            self._rebuild_list(select=added)

    # ----------------------------------------------------------- file ops --
    def new(self, ask: bool = True):
        if ask:
            if not self._maybe_discard():
                return
            if (self.path or self.station.birds) and not confirm(
                    self, "New station?",
                    "Start a new, empty station? This only clears the window: "
                    + (f"{self.path} stays on disk and can be opened again with Open."
                       if self.path else "the birds you added are not saved anywhere."),
                    ok="New station"):
                return
        self.path, self.station, self.dirty = None, Station(), False
        self._title()
        self._rebuild_list()
        self.defaults_page.load(self.station)

    def load(self, path):
        try:
            st = load_station(path)
        except Exception as e:
            QMessageBox.critical(self, "Cannot read", f"{path}\n\n{e}")
            return
        if st.legacy is not None:
            r = QMessageBox.question(
                self, "Single-bird config",
                f"{Path(path).name} is a single-bird config. Convert it into a station (recommended)?\n\n"
                "It becomes the first bird of a new station file; its results stay where they are.\n"
                "No: open it as it is (one bird, no station features).",
                QMessageBox.Yes | QMessageBox.No)
            if r == QMessageBox.Yes:
                new = Station({"output_root": str(Path(path).resolve().parent / "chirpwatcher_output")})
                new.add(bird_from_config(path, new))
                self.path, self.station, self.dirty = None, new, True
                self._title()
                self._rebuild_list(select=new.birds[0]["name"])
                QMessageBox.information(self, "Save the station",
                                        "Now save the station file (e.g. station.yaml next to the config).")
                self.save_as()
                return
        self.path, self.station, self.dirty = str(Path(path).resolve()), st, False
        self._remember(self.path)
        self._title()
        self._rebuild_list()
        self.defaults_page.load(self.station)
        self.station_page.log._file = None

    def open(self):
        if not self._maybe_discard():
            return
        p, _ = QFileDialog.getOpenFileName(self, "Open station or config", self.path or "", "YAML (*.yaml *.yml)")
        if p:
            self.load(p)
            self.refresh()
            self.refresh_slow()

    def save(self) -> bool:
        if self.station.legacy is not None:
            QMessageBox.information(self, "Single-bird config",
                                    "Edit single-bird configs in a text editor, or convert to a station "
                                    "(open it again and choose Yes).")
            return False
        if not self.path:
            return self.save_as()
        self.commit_page()
        try:
            self.station.save(self.path)
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, "Cannot save", str(e))
            return False
        self.dirty = False
        self._remember(self.path)
        self._title()
        self.refresh()
        return True

    def save_as(self) -> bool:
        p, _ = QFileDialog.getSaveFileName(self, "Save station", self.path or "station.yaml", "YAML (*.yaml)")
        if not p:
            return False
        self.path = str(Path(p).resolve())
        self.station.path = Path(self.path)
        return self.save()

    def ensure_saved(self, purpose: str) -> str | None:
        if self.station.legacy is not None:
            return self.path
        if self.dirty or not self.path:
            r = QMessageBox.question(self, "Save settings?", f"Save the station file to {purpose}?",
                                     QMessageBox.Save | QMessageBox.Cancel)
            if r != QMessageBox.Save or not self.save():
                return None
        return self.path

    def _maybe_discard(self) -> bool:
        if not self.dirty:
            return True
        r = QMessageBox.question(self, "Unsaved changes", "Save changes to the station first?",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if r == QMessageBox.Save:
            return self.save()
        return r == QMessageBox.Discard

    # -------------------------------------------------------------- watcher --
    def start(self):
        path = self.ensure_saved("start the watcher")
        if not path:
            return
        if not any(b.get("enabled", True) for b in self.station.birds):
            QMessageBox.warning(self, "No birds", "Add a bird (and tick it) first.")
            return
        out = self.station.root_dir
        out.mkdir(parents=True, exist_ok=True)
        runtime.clear_stop(out)
        subprocess.Popen([python_exe(), *SAFE_PATH, "-m", "chirpwatcher", "watch", "-c", str(path)],
                         cwd=str(Path(path).parent), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=DETACHED | NO_WINDOW, close_fds=True)
        self.stop_sent_at = None
        self.state.setText("Starting...")
        QTimer.singleShot(1500, self.refresh)

    def stop(self):
        out = self.station.root_dir
        pid = runtime.running_watcher(out)
        if not pid:
            return
        if self.stop_sent_at and (dt.datetime.now() - self.stop_sent_at).total_seconds() > 60:
            if QMessageBox.question(self, "Force stop?",
                                    "The watcher has not stopped after a minute (it finishes the current "
                                    "file first, and updates reports if you asked). Kill it now?") == QMessageBox.Yes:
                import psutil
                psutil.Process(pid).kill()
                runtime.release_lock(out)
            return
        if self.stop_sent_at:  # asked already: stop now, skipping any reports still to write
            runtime.request_stop(out, reports=False)
            return
        behind = runtime.reports_behind(runtime.read_status(out))
        reports = False
        if behind:
            names = ", ".join(sorted(behind)[:6]) + (f" and {len(behind) - 6} more" if len(behind) > 6 else "")
            box = QMessageBox(self)
            box.setWindowTitle("Stop the watcher")
            box.setText(f"Files were analysed since the reports were last updated ({names}).")
            box.setInformativeText("Update those reports before stopping? Only the days with new results are "
                                   "rewritten, but it can take a while. If you stop now, the next start (or "
                                   "Rewrite all reports on the station page) updates them.")
            b_now = box.addButton("Stop now", QMessageBox.AcceptRole)
            b_rep = box.addButton("Update reports, then stop", QMessageBox.AcceptRole)
            box.addButton(QMessageBox.Cancel)
            box.setDefaultButton(b_now)
            box.exec_()
            if box.clickedButton() not in (b_now, b_rep):
                return
            reports = box.clickedButton() is b_rep
        runtime.request_stop(out, reports=reports)
        self.stop_sent_at = dt.datetime.now()
        self.refresh()

    def refresh(self):
        out = self.station.root_dir
        pid = runtime.running_watcher(out) if out.exists() else None
        self.watcher_pid = pid
        self.status = runtime.read_status(out) if pid else {}
        st = self.status
        running = pid is not None
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        if running:
            stopping = self.stop_sent_at is not None
            n = sum(1 for b in self.station.birds if b.get("enabled", True))
            self.state.setText(f"● Watcher {'stopping' if stopping else 'running'}: {st.get('state', '-')}"
                               f"  ({n} birds, PID {pid})")
            self.state.setStyleSheet(f"color:{WARN_C if stopping else OK_C}")
            late = stopping and (dt.datetime.now() - self.stop_sent_at).total_seconds() > 60
            writing = stopping and str(st.get("state", "")).startswith("stopping: updating")
            self.btn_stop.setText("Force stop..." if late else "Skip reports" if writing else "Stop")
            self.btn_stop.setToolTip("Stop now, without waiting for the reports (the next start updates them)"
                                     if writing and not late else "")
        else:
            self.stop_sent_at = None
            self.btn_stop.setText("Stop")
            self.state.setText("○ Watcher not running")
            self.state.setStyleSheet(f"color:{MUTED_C}")
        self.banner.setText(self._banner(st, running))
        self.banner.setVisible(bool(self.banner.text()))
        self.station_page.refresh(st, pid)

    def _banner(self, st: dict, running: bool) -> str:
        if not running:
            return ""
        if st.get("config") and self.path and Path(st["config"]) != Path(self.path):
            return f"The running watcher uses a different station file: {st['config']}"
        if self.dirty:
            return "Unsaved changes: Save to apply them (the watcher picks up bird changes at its next check)."
        base = self.station.base_config()
        if (st.get("threads") is not None and st.get("threads") != base["resources"]["max_threads"]) or \
                (st.get("poll_seconds") is not None and
                 float(st["poll_seconds"]) != float(base["watch"]["poll_seconds"])):
            return "CPU / poll settings changed since the watcher started: Stop and Start to apply them."
        return ""

    def refresh_slow(self):
        """DB summaries (every 15 s): list dots, station table, bird overview."""
        from chirpwatcher.alerts import active as active_alerts
        from chirpwatcher.station_report import bird_summary
        rows = []
        self._summaries = {}
        active = active_alerts(self.station.root_dir)
        for b in self.station.birds:
            try:
                cfg = self.station.config_for(b)
                s = bird_summary(cfg)
            except Exception:
                continue
            live = self.live_bird(b["name"])
            h = _health(cfg, s, b.get("enabled", True), live.get("error"))
            self._summaries[b["name"]] = h
            state = live.get("state", "-") if self.watcher_pid else "-"
            if not b.get("enabled", True):
                state = "disabled"
            rows.append({"name": b["name"], "summary": s, "health": h, "state": state,
                         "folder": "; ".join(cfg["watch"]["roots"]), "alerts": active.get(b["name"], [])})
        self.station_page.refresh_table(rows)
        self._color_list()
        if self.stack.currentWidget() is self.bird_page:
            self.bird_page.refresh()

    def _color_list(self):
        self.list.blockSignals(True)
        for i in range(2, self.list.count()):
            it = self.list.item(i)
            h = self._summaries.get(it.data(Qt.UserRole))
            if h:
                it.setForeground(QColor(h[0]))
                it.setToolTip(h[1])
        self.list.blockSignals(False)

    def closeEvent(self, e):
        self.commit_page()
        if not self._maybe_discard():
            e.ignore()
            return
        if self.commands.proc is not None:
            if QMessageBox.question(self, "Command running", "A command is still running. Stop it and quit?") \
                    != QMessageBox.Yes:
                e.ignore()
                return
            self.commands.proc.kill()
        if runtime.running_watcher(self.station.root_dir):
            QMessageBox.information(self, "Watcher keeps running",
                                    "The watcher keeps analysing in the background.\n"
                                    "Open the GUI again to see its status or stop it.")
        e.accept()


def main(config_path: str | None = None):
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("ChirpWatcher")
    from chirpwatcher.gui import theme
    theme.apply(QSettings("ChirpWatcher", "gui").value("theme", "auto"), app)
    if config_path is None and len(sys.argv) > 1 and sys.argv[-1].endswith((".yaml", ".yml")):
        config_path = sys.argv[-1]
    w = MainWindow(config_path)
    w.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
