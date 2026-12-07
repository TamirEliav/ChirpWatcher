"""ChirpWatcher control panel.

The GUI never analyses audio itself. It edits the config, starts/stops the
watcher as a separate background process (which keeps running if the GUI is
closed), runs one-off commands, and shows whether everything is healthy.
Analysis results live in the HTML reports, opened in the browser.
"""
from __future__ import annotations

import copy
import datetime as dt
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

from PyQt5.QtCore import QProcess, QProcessEnvironment, QSettings, Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QTextCursor
from PyQt5.QtWidgets import (QAction, QApplication, QCheckBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                             QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMainWindow,
                             QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QTableWidget,
                             QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from chirpwatcher import runtime
from chirpwatcher.config import DEFAULTS, Config, load_config, save_config
from chirpwatcher.gui.fields import SECTIONS, get_key, make_field, set_key

NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
DETACHED = (0x00000008 | 0x00000200) if sys.platform == "win32" else 0  # DETACHED_PROCESS | NEW_PROCESS_GROUP

OK_C, WARN_C, BAD_C, MUTED_C = "#2e8b57", "#d08a00", "#c0392b", "#777777"


def python_exe() -> str:
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        exe = exe.with_name("python.exe")
    return str(exe)


def open_path(p: Path):
    if not p.exists():
        QMessageBox.information(None, "Not there yet", f"{p}\ndoes not exist yet.")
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


def _gb(n) -> str:
    return f"{n / 1e9:.0f} GB"


# =============================================================== settings ==
class SettingsTab(QWidget):
    def __init__(self, on_change):
        super().__init__()
        self.fields: dict[str, object] = {}
        self.advanced_boxes: list[QGroupBox] = []
        inner = QWidget()
        col = QVBoxLayout(inner)
        for title, advanced, items in SECTIONS:
            box = QGroupBox(title)
            form = QFormLayout(box)
            form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
            for key, label, kind, opts, help_ in items:
                w = make_field(kind, opts)
                w.changed.connect(on_change)
                lab = QLabel(label)
                if help_:
                    w.setToolTip(help_)
                    lab.setToolTip(help_)
                    lab.setText(label + " ⓘ")
                form.addRow(lab, w)
                self.fields[key] = w
            col.addWidget(box)
            if advanced:
                self.advanced_boxes.append(box)
        col.addStretch()
        scroll = QScrollArea(); scroll.setWidget(inner); scroll.setWidgetResizable(True)

        self.show_adv = QCheckBox("Show advanced settings")
        self.show_adv.stateChanged.connect(self._toggle_adv)
        note = QLabel("Hover a label marked ⓘ for help. A running watcher picks up changes after a restart.")
        note.setStyleSheet(f"color:{MUTED_C}")
        top = QHBoxLayout(); top.addWidget(self.show_adv); top.addStretch(); top.addWidget(note)
        lay = QVBoxLayout(self); lay.addLayout(top); lay.addWidget(scroll)
        self._toggle_adv()

    def _toggle_adv(self):
        for b in self.advanced_boxes:
            b.setVisible(self.show_adv.isChecked())

    def load(self, data: dict):
        for key, w in self.fields.items():
            w.blockSignals(True)
            try:
                w.set(get_key(data, key))
            finally:
                w.blockSignals(False)

    def collect(self, base: dict) -> dict:
        data = copy.deepcopy(base)
        for key, w in self.fields.items():
            set_key(data, key, w.get())
        return data


# ================================================================= run ====
class RunTab(QWidget):
    def __init__(self, win: "MainWindow"):
        super().__init__()
        self.win = win
        self.stop_sent_at: dt.datetime | None = None
        self.prefs = QSettings("ChirpWatcher", "gui")

        # --- watcher control
        self.state = QLabel("-"); self.state.setFont(QFont("", 12, QFont.Bold))
        self.btn_start, self.btn_stop = QPushButton("Start watching"), QPushButton("Stop")
        self.btn_start.clicked.connect(self.start); self.btn_stop.clicked.connect(self.stop)
        self.banner = QLabel(); self.banner.setWordWrap(True)
        self.banner.setStyleSheet(f"color:{WARN_C}; font-weight:bold"); self.banner.hide()

        g = QGridLayout()
        self.info = {}
        names = [("activity", "Activity"), ("current", "Current file"), ("pending", "Backlog (files waiting)"),
                 ("last_scan", "Last folder check"), ("last_processed", "Last file analysed"),
                 ("last_report", "Reports last updated"), ("totals", "Since start"),
                 ("model", "Model / device"), ("cpu", "Watcher CPU / memory"), ("disk", "Free disk")]
        for i, (k, label) in enumerate(names):
            lab = QLabel(label + ":"); lab.setStyleSheet(f"color:{MUTED_C}")
            val = QLabel("-"); val.setTextInteractionFlags(Qt.TextSelectableByMouse)
            g.addWidget(lab, i % 5, (i // 5) * 2); g.addWidget(val, i % 5, (i // 5) * 2 + 1)
            self.info[k] = val
        g.setColumnStretch(1, 1); g.setColumnStretch(3, 1)

        ctl = QGroupBox("Watcher")
        cl = QVBoxLayout(ctl)
        row = QHBoxLayout(); row.addWidget(self.state); row.addStretch()
        row.addWidget(self.btn_start); row.addWidget(self.btn_stop)
        cl.addLayout(row); cl.addWidget(self.banner); cl.addLayout(g)

        # --- per-bird health
        self.stale_min = QSpinBox(); self.stale_min.setRange(1, 10000); self.stale_min.setSuffix(" min")
        self.stale_min.setValue(int(self.prefs.value("stale_minutes", 60)))
        self.stale_min.valueChanged.connect(lambda v: self.prefs.setValue("stale_minutes", v))
        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(["Bird / box", "Newest file arrived", "Files today", "Recorded today",
                                              "Waiting", "Errors today", "Song files today", "Last song",
                                              "Newest recording"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        hb = QGroupBox("Recording health per bird")
        hl = QVBoxLayout(hb)
        r2 = QHBoxLayout(); r2.addWidget(QLabel("Warn when no new file for")); r2.addWidget(self.stale_min)
        r2.addStretch(); hl.addLayout(r2); hl.addWidget(self.table)

        # --- reports
        rb = QGroupBox("Results")
        rl = QHBoxLayout(rb)
        for text, fn in (("Open today's report", self.open_today), ("Open overview", self.open_overview),
                         ("Open output folder", lambda: open_path(self.win.cfg().output_dir)),
                         ("Open log file", lambda: open_path(runtime.log_path(self.win.cfg().output_dir)))):
            b = QPushButton(text); b.clicked.connect(fn); rl.addWidget(b)
        rl.addStretch()

        # --- log
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(2000)
        self.log.setFont(QFont("Consolas", 9))
        lb = QGroupBox("Log (output/chirpwatcher.log)")
        QVBoxLayout(lb).addWidget(self.log)

        lay = QVBoxLayout(self)
        lay.addWidget(ctl); lay.addWidget(hb, 2); lay.addWidget(rb); lay.addWidget(lb, 3)

        self._log_pos = 0
        self._log_file = None
        self.timer = QTimer(self); self.timer.timeout.connect(self.refresh); self.timer.start(2000)
        self.slow = QTimer(self); self.slow.timeout.connect(self.refresh_table); self.slow.start(15000)

    # ---------------------------------------------------------------- actions
    def start(self):
        path = self.win.ensure_saved("start the watcher")
        if not path:
            return
        cfg = self.win.cfg()
        if not cfg["watch"]["roots"]:
            QMessageBox.warning(self, "No folders", "Add at least one folder to watch on the Settings tab.")
            return
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        runtime.clear_stop(cfg.output_dir)
        subprocess.Popen([python_exe(), "-m", "chirpwatcher", "watch", "-c", str(path)],
                         cwd=str(Path(path).parent), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=DETACHED | NO_WINDOW, close_fds=True)
        self.stop_sent_at = None
        self.state.setText("Starting...")
        QTimer.singleShot(1500, self.refresh)

    def stop(self):
        out = self.win.cfg().output_dir
        pid = runtime.running_watcher(out)
        if not pid:
            return
        if self.stop_sent_at and (dt.datetime.now() - self.stop_sent_at).total_seconds() > 60:
            if QMessageBox.question(self, "Force stop?",
                                    "The watcher has not stopped after a minute (it finishes the current "
                                    "file and writes reports first). Kill it now?") == QMessageBox.Yes:
                import psutil
                psutil.Process(pid).kill()
                runtime.release_lock(out)
            return
        runtime.request_stop(out)
        self.stop_sent_at = dt.datetime.now()
        self.refresh()

    def open_today(self):
        cfg = self.win.cfg()
        day = (dt.datetime.now() - dt.timedelta(hours=int(cfg["report"]["day_start_hour"]))).date()
        p = cfg.output_dir / "reports" / f"{day}.html"
        open_path(p if p.exists() else cfg.output_dir / "reports" / "index.html")

    def open_overview(self):
        open_path(self.win.cfg().output_dir / "reports" / "index.html")

    # ---------------------------------------------------------------- refresh
    def refresh(self):
        cfg = self.win.cfg()
        out = cfg.output_dir
        pid = runtime.running_watcher(out)
        st = runtime.read_status(out) if out.exists() else {}
        running = pid is not None
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        self.win.tools.set_watcher_running(running)

        if running:
            stopping = self.stop_sent_at is not None
            self.state.setText(f"● {'Stopping' if stopping else 'Running'}  (PID {pid})")
            self.state.setStyleSheet(f"color:{WARN_C if stopping else OK_C}")
            self.btn_stop.setText("Force stop..." if stopping and
                                  (dt.datetime.now() - self.stop_sent_at).total_seconds() > 60 else "Stop")
        else:
            self.stop_sent_at = None
            self.btn_stop.setText("Stop")
            self.state.setText("○ Not running")
            self.state.setStyleSheet(f"color:{MUTED_C}")

        # Config edited after the watcher started?
        warn = ""
        if running and st.get("config"):
            same = self.win.cfg_path and Path(st["config"]) == Path(self.win.cfg_path)
            try:
                newer = Path(st["config"]).stat().st_mtime > dt.datetime.fromisoformat(st["started"]).timestamp()
            except (OSError, ValueError, KeyError):
                newer = False
            if not same:
                warn = f"The running watcher uses a different config: {st['config']}"
            elif newer or self.win.dirty:
                warn = "Settings changed since the watcher started. Save, then Stop and Start to apply them."
        self.banner.setText(warn); self.banner.setVisible(bool(warn))

        i = self.info
        i["activity"].setText(st.get("state", "-") if running else (st.get("state", "-") + " (not running)"))
        cur = st.get("current") or "-"
        if st.get("chunk_progress") and running:
            cur += f"   [{st['chunk_progress']} in this batch]"
        i["current"].setText(cur if running else "-")
        i["pending"].setText(str(st.get("pending", "-")))
        for k in ("last_scan", "last_processed", "last_report"):
            i[k].setText(self._ago(st.get(k)))
        t = st.get("totals") or {}
        if t.get("files"):
            rate = t["files"] / max(t.get("busy_seconds", 0), 1e-9)
            i["totals"].setText(f"{t['files']:,} files, {t.get('errors', 0)} errors, {rate:.1f} files/s while busy")
        else:
            i["totals"].setText("-")
        dev = (st.get("device") or "-").strip("/").split(":")[0]
        i["model"].setText(f"{st.get('model') or '-'} on {dev}")
        i["cpu"].setText(self._proc_usage(pid) if running else "-")
        i["disk"].setText(self._disk(cfg))
        self._tail_log(out)

    def _ago(self, ts):
        if not ts:
            return "-"
        try:
            age = (dt.datetime.now() - dt.datetime.fromisoformat(ts)).total_seconds()
        except ValueError:
            return ts
        return f"{ts[11:19]}  ({_fmt_age(age)} ago)"

    _proc_cache: dict = {}

    def _proc_usage(self, pid) -> str:
        try:
            import psutil
            p = self._proc_cache.get(pid) or psutil.Process(pid)
            self._proc_cache = {pid: p}
            return f"{p.cpu_percent(None):.0f}% of one core, {p.memory_info().rss / 1e9:.1f} GB"
        except Exception:
            return "-"

    def _disk(self, cfg) -> str:
        parts, seen = [], set()
        for label, p in [("output", cfg.output_dir)] + [("data", Path(r)) for r in cfg["watch"]["roots"]]:
            try:
                anchor = Path(p).resolve().anchor
                if anchor in seen:
                    continue
                seen.add(anchor)
                u = shutil.disk_usage(anchor)
                parts.append(f"{anchor} {_gb(u.free)} of {_gb(u.total)} ({label})")
            except OSError:
                continue
        return ";  ".join(parts) or "-"

    def _tail_log(self, out: Path):
        p = runtime.log_path(out)
        if not p.exists():
            return
        try:
            size = p.stat().st_size
            if self._log_file != p or size < self._log_pos:
                self._log_file, self._log_pos = p, max(0, size - 64_000)
                self.log.clear()
            if size == self._log_pos:
                return
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                f.seek(self._log_pos)
                text = f.read()
                self._log_pos = f.tell()
        except OSError:
            return
        at_end = self.log.verticalScrollBar().value() >= self.log.verticalScrollBar().maximum() - 4
        self.log.moveCursor(QTextCursor.End)
        self.log.insertPlainText(text)
        if at_end:
            self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def refresh_table(self):
        cfg = self.win.cfg()
        db = cfg.db_path
        if not db.exists():
            self.table.setRowCount(0)
            return
        shift = int(cfg["report"]["day_start_hour"])
        start = (dt.datetime.now() - dt.timedelta(hours=shift)).replace(hour=0, minute=0, second=0, microsecond=0)
        start += dt.timedelta(hours=shift)
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
            latest = {r[0]: r[1:] for r in con.execute(
                "SELECT source, MAX(mtime), MAX(rec_time) FROM files GROUP BY source")}
            today = {r[0]: r[1:] for r in con.execute(
                """SELECT source, COUNT(*), SUM(duration),
                          SUM(CASE WHEN error IS NULL AND (t1_done=0 OR t2_done=0) THEN 1 ELSE 0 END),
                          SUM(error IS NOT NULL), SUM(is_song=1),
                          MAX(CASE WHEN is_song=1 THEN rec_time END)
                   FROM files WHERE rec_time >= ? GROUP BY source""", (start.isoformat(sep=" "),))}
            con.close()
        except sqlite3.Error:
            return
        now = dt.datetime.now().timestamp()
        stale = self.stale_min.value() * 60
        self.table.setRowCount(0)
        for src in sorted(latest, key=str):
            mtime, newest_rec = latest[src]
            n, dur, waiting, errs, song, last_song = today.get(src, (0, 0, 0, 0, 0, None))
            age = now - (mtime or 0)
            vals = [str(src), f"{_fmt_age(age)} ago", f"{n:,}", f"{(dur or 0) / 3600:.1f} h", str(waiting or 0),
                    str(errs or 0), f"{song or 0:,}", (last_song or "-")[11:16] or "-",
                    (newest_rec or "-")[:16]]
            r = self.table.rowCount(); self.table.insertRow(r)
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if c > 0:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if c == 1:
                    it.setForeground(QColor(BAD_C if age > 3 * stale else WARN_C if age > stale else OK_C))
                    it.setToolTip("Time since the newest file of this bird appeared on disk. "
                                  "A long gap during the day usually means the recorder stopped.")
                if c == 5 and errs:
                    it.setForeground(QColor(BAD_C))
                self.table.setItem(r, c, it)


# ============================================================ filenames ===
class FilenamesTab(QWidget):
    def __init__(self, win: "MainWindow"):
        super().__init__()
        self.win = win
        self.folder = make_field("dir", None)
        self.n = QSpinBox(); self.n.setRange(10, 5000); self.n.setValue(200)
        btn = QPushButton("Check names"); btn.clicked.connect(self.check)
        top = QHBoxLayout(); top.addWidget(QLabel("Folder:")); top.addWidget(self.folder, 1)
        top.addWidget(QLabel("newest")); top.addWidget(self.n); top.addWidget(QLabel("files")); top.addWidget(btn)
        self.summary = QLabel("Uses the current (even unsaved) Filenames settings, so you can try a regex here.")
        self.summary.setWordWrap(True)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["File", "Recording time", "Bird / box", "Parsed as",
                                              "Duration (s)", "Rate / ch", "Problem"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False); self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        lay = QVBoxLayout(self); lay.addLayout(top); lay.addWidget(self.summary); lay.addWidget(self.table)

    def showEvent(self, e):
        if not self.folder.get():
            roots = self.win.cfg()["watch"]["roots"]
            if roots:
                self.folder.set(roots[0])
        super().showEvent(e)

    def check(self):
        from chirpwatcher import audio
        from chirpwatcher.filenames import FilenameParser
        cfg = self.win.cfg()
        folder = self.folder.get()
        if not folder or not os.path.isdir(folder):
            QMessageBox.warning(self, "Folder", "Choose an existing folder.")
            return
        try:
            parser = FilenameParser(cfg["filenames"], cfg["watch"]["roots"] or [folder])
        except Exception as e:
            QMessageBox.warning(self, "Filename settings", str(e))
            return
        exts = tuple(e.lower() for e in cfg["watch"]["extensions"])
        files = []
        for root, _, names in os.walk(folder):
            files += [os.path.join(root, n) for n in names if n.lower().endswith(exts)]
            if not cfg["watch"]["recursive"]:
                break
        files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        files = files[: self.n.value()]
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
                        times.append(r.time); sources.add(r.source)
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
                row = self.table.rowCount(); self.table.insertRow(row)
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
            f"birds/boxes: {', '.join(sorted(map(str, sources))) or '-'}; times {span}; "
            f"<b style='color:{BAD_C if problems else OK_C}'>{problems} with problems</b>")


# =============================================================== tools ====
class ToolsTab(QWidget):
    def __init__(self, win: "MainWindow"):
        super().__init__()
        self.win = win
        self.proc: QProcess | None = None
        self.exclusive: list[QPushButton] = []  # not allowed while the watcher runs

        def button(text, fn, exclusive=False, tip=""):
            b = QPushButton(text); b.clicked.connect(fn); b.setToolTip(tip)
            if exclusive:
                self.exclusive.append(b)
            return b

        a = QGroupBox("Analysis")
        al = QGridLayout(a)
        al.addWidget(button("Analyse everything now", lambda: self.run(["scan"]), True,
                            "Process all new files once, then write reports (like the watcher, but exits)."), 0, 0)
        al.addWidget(button("Rewrite reports", lambda: self.run(["report"])), 0, 1)
        al.addWidget(button("Re-score all files with Perch...", self.redo, True,
                            "Needed after changing reference songs, method or Perch settings. Slow."), 0, 2)
        self.thr = QDoubleSpinBox(); self.thr.setRange(-1, 1); self.thr.setSingleStep(0.01); self.thr.setDecimals(3)
        self.thr.setValue(0.5)
        al.addWidget(QLabel("Song threshold:"), 1, 0, Qt.AlignRight); al.addWidget(self.thr, 1, 1)
        al.addWidget(button("Re-flag song files (fast)", lambda: self.run(
            ["rethreshold", "--threshold", f"{self.thr.value():.3f}"]),
            tip="Uses stored scores, no Perch run. Also set the threshold in Settings for new files."), 1, 2)
        al.addWidget(button("Measure Perch speed", lambda: self.run(["benchmark"])), 2, 0)
        al.addWidget(button("Re-score song from stored embeddings", lambda: self.run(["rescore"]), True,
                            "After changing reference songs or the song method. Fast: no Perch run."), 2, 1)
        al.addWidget(button("Make starter reference clips", lambda: self.run(["starter-reference"]),
                            tip="For birds without reference songs: writes each bird's most song-like 5 s "
                                "clips to output/starter_reference/<bird>. Review them, delete non-song, "
                                "then add the folder under Song > reference per bird."), 2, 2)

        lab = QGroupBox("Train a song detector from labelled examples (optional)")
        ll = QGridLayout(lab)
        self.n = QSpinBox(); self.n.setRange(10, 5000); self.n.setValue(150)
        self.label_dir = make_field("dir", None)
        ll.addWidget(QLabel("1. Copy"), 0, 0); ll.addWidget(self.n, 0, 1)
        ll.addWidget(QLabel("files to label into"), 0, 2); ll.addWidget(self.label_dir, 0, 3)
        ll.addWidget(button("Copy", self.sample), 0, 4)
        ll.addWidget(QLabel("2. Move each file from to_label into song or not_song (delete unclear ones)."),
                     1, 0, 1, 5)
        ll.addWidget(QLabel("3."), 2, 0)
        ll.addWidget(button("Train from song / not_song", self.train, True), 2, 1, 1, 2)
        ll.setColumnStretch(3, 1)

        self.out = QPlainTextEdit(); self.out.setReadOnly(True); self.out.setFont(QFont("Consolas", 9))
        self.btn_kill = button("Stop this command", self.kill); self.btn_kill.setEnabled(False)
        self.running_lbl = QLabel("")
        ob = QGroupBox("Command output")
        ol = QVBoxLayout(ob)
        r = QHBoxLayout(); r.addWidget(self.running_lbl); r.addStretch(); r.addWidget(self.btn_kill)
        ol.addLayout(r); ol.addWidget(self.out)

        self.note = QLabel("Greyed-out commands are unavailable while the watcher runs (they would compete "
                           "for the same files). Stop it on the Run tab first.")
        self.note.setStyleSheet(f"color:{MUTED_C}"); self.note.setWordWrap(True)
        lay = QVBoxLayout(self); lay.addWidget(a); lay.addWidget(lab); lay.addWidget(self.note); lay.addWidget(ob, 1)
        self.watcher_running = False

    def set_watcher_running(self, running: bool):
        self.watcher_running = running
        busy = self.proc is not None
        for b in self.exclusive:
            b.setEnabled(not running and not busy)

    def run(self, args: list[str]):
        if self.proc is not None:
            QMessageBox.information(self, "Busy", "Another command is still running.")
            return
        path = self.win.ensure_saved("run this command")
        if not path:
            return
        self.out.clear()
        self.out.appendPlainText(f"$ chirpwatcher {' '.join(args)}\n")
        p = QProcess(self)
        env = QProcessEnvironment.systemEnvironment(); env.insert("PYTHONUNBUFFERED", "1")
        p.setProcessEnvironment(env)
        p.setProcessChannelMode(QProcess.MergedChannels)
        p.setWorkingDirectory(str(Path(path).parent))
        p.readyReadStandardOutput.connect(lambda: self._append(bytes(p.readAllStandardOutput())))
        p.finished.connect(lambda code, _s: self._done(code))
        self.proc = p
        self.running_lbl.setText(f"Running: chirpwatcher {args[0]} ...")
        self.btn_kill.setEnabled(True)
        self.set_watcher_running(self.watcher_running)
        p.start(python_exe(), ["-m", "chirpwatcher"] + args[:1] + ["-c", str(path)] + args[1:])

    def _append(self, data: bytes):
        text = data.decode("utf-8", errors="replace")
        keep = [l for l in text.splitlines(keepends=True)
                if not any(s in l for s in ("I0000 ", "oneDNN", "rebuild TensorFlow", "absl::InitializeLog"))]
        self.out.moveCursor(QTextCursor.End); self.out.insertPlainText("".join(keep)); self.out.ensureCursorVisible()

    def _done(self, code):
        self.out.appendPlainText(f"\n[finished with exit code {code}]")
        self.running_lbl.setText("")
        self.proc = None
        self.btn_kill.setEnabled(False)
        self.set_watcher_running(self.watcher_running)

    def kill(self):
        if self.proc:
            self.proc.kill()

    def redo(self):
        if QMessageBox.question(self, "Re-score everything?",
                                "Re-run Perch on every file in the database. This takes about as long as the "
                                "original analysis (roughly 10-25 min per day of recordings). Continue?") \
                == QMessageBox.Yes:
            self.run(["scan", "--redo-perch"])

    def sample(self):
        d = self.label_dir.get()
        if not d:
            QMessageBox.warning(self, "Folder", "Choose a folder for the labelling files.")
            return
        self.run(["sample", "--n", str(self.n.value()), "--out", d])

    def train(self):
        d = Path(self.label_dir.get() or ".")
        if not (d / "song").is_dir() or not (d / "not_song").is_dir():
            QMessageBox.warning(self, "Labels", f"Expected folders {d / 'song'} and {d / 'not_song'}.")
            return
        self.run(["train", "--song", str(d / "song"), "--not-song", str(d / "not_song")])


# ========================================================== main window ===
class MainWindow(QMainWindow):
    def __init__(self, config_path: str | None):
        super().__init__()
        self.cfg_path: str | None = None
        self.base: dict = copy.deepcopy(DEFAULTS)
        self.dirty = False

        self.settings = SettingsTab(self._changed)
        self.tools = ToolsTab(self)
        self.run_tab = RunTab(self)
        self.names = FilenamesTab(self)
        tabs = QTabWidget()
        tabs.addTab(self.run_tab, "Run")
        tabs.addTab(self.settings, "Settings")
        tabs.addTab(self.names, "Filenames")
        tabs.addTab(self.tools, "Tools")
        self.setCentralWidget(tabs)

        tb = self.addToolBar("File"); tb.setMovable(False)
        for text, fn, key in (("New", self.new, "Ctrl+N"), ("Open...", self.open, "Ctrl+O"),
                              ("Save", self.save, "Ctrl+S"), ("Save as...", self.save_as, "Ctrl+Shift+S")):
            a = QAction(text, self); a.setShortcut(key); a.triggered.connect(fn); tb.addAction(a)
        self.path_lbl = QLabel(); self.path_lbl.setStyleSheet(f"color:{MUTED_C}; margin-left:12px")
        tb.addWidget(self.path_lbl)

        self.resize(1150, 860)
        if config_path and Path(config_path).exists():
            self.load(config_path)
        else:
            last = QSettings("ChirpWatcher", "gui").value("last_config")
            if not config_path and last and Path(last).exists():
                self.load(last)
            else:
                self.new()
        self.run_tab.refresh(); self.run_tab.refresh_table()

    # --------------------------------------------------------------- config
    def cfg(self) -> Config:
        c = Config(self.settings.collect(self.base))
        c.path = Path(self.cfg_path).resolve() if self.cfg_path else None
        return c

    def _changed(self):
        if not self.dirty:
            self.dirty = True
            self._title()

    def _title(self):
        name = self.cfg_path or "unsaved config"
        self.setWindowTitle(f"ChirpWatcher - {Path(name).name}{' *' if self.dirty else ''}")
        self.path_lbl.setText(str(name))

    def new(self):
        if not self._maybe_discard():
            return
        self.cfg_path, self.base, self.dirty = None, copy.deepcopy(DEFAULTS), False
        self.settings.load(self.base)
        self._title()

    def load(self, path):
        try:
            c = load_config(path)
        except Exception as e:
            QMessageBox.critical(self, "Cannot read config", f"{path}\n\n{e}")
            return
        self.cfg_path, self.base, self.dirty = str(Path(path).resolve()), dict(c), False
        self.settings.load(self.base)
        QSettings("ChirpWatcher", "gui").setValue("last_config", self.cfg_path)
        self._title()
        self.run_tab._log_file = None

    def open(self):
        if not self._maybe_discard():
            return
        p, _ = QFileDialog.getOpenFileName(self, "Open config", self.cfg_path or "", "YAML (*.yaml *.yml)")
        if p:
            self.load(p)
            self.run_tab.refresh(); self.run_tab.refresh_table()

    def save(self) -> bool:
        if not self.cfg_path:
            return self.save_as()
        data = self.settings.collect(self.base)
        try:
            save_config(data, self.cfg_path)
        except OSError as e:
            QMessageBox.critical(self, "Cannot save", str(e))
            return False
        self.base, self.dirty = data, False
        QSettings("ChirpWatcher", "gui").setValue("last_config", self.cfg_path)
        self._title()
        return True

    def save_as(self) -> bool:
        p, _ = QFileDialog.getSaveFileName(self, "Save config", self.cfg_path or "config.yaml", "YAML (*.yaml)")
        if not p:
            return False
        self.cfg_path = str(Path(p).resolve())
        return self.save()

    def ensure_saved(self, purpose: str) -> str | None:
        if self.dirty or not self.cfg_path:
            r = QMessageBox.question(self, "Save settings?", f"Save the settings to a config file to {purpose}?",
                                     QMessageBox.Save | QMessageBox.Cancel)
            if r != QMessageBox.Save or not self.save():
                return None
        return self.cfg_path

    def _maybe_discard(self) -> bool:
        if not self.dirty:
            return True
        r = QMessageBox.question(self, "Unsaved changes", "Save changes to the settings first?",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if r == QMessageBox.Save:
            return self.save()
        return r == QMessageBox.Discard

    def closeEvent(self, e):
        if not self._maybe_discard():
            e.ignore()
            return
        if self.tools.proc is not None:
            if QMessageBox.question(self, "Command running", "A command is still running. Stop it and quit?") \
                    != QMessageBox.Yes:
                e.ignore()
                return
            self.tools.proc.kill()
        if runtime.running_watcher(self.cfg().output_dir):
            QMessageBox.information(self, "Watcher keeps running",
                                    "The watcher keeps analysing in the background.\n"
                                    "Open the GUI again to see its status or stop it.")
        e.accept()


def main(config_path: str | None = None):
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("ChirpWatcher")
    if config_path is None and len(sys.argv) > 1 and sys.argv[-1].endswith((".yaml", ".yml")):
        config_path = sys.argv[-1]
    w = MainWindow(config_path)
    w.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
