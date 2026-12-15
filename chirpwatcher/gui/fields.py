"""Config form: one declarative list of fields -> editor widgets.

Each field maps a dotted config key to a widget with get()/set(). Adding a
config option to the GUI is one line in SECTIONS.
"""
from __future__ import annotations

import os

from PyQt5.QtCore import QDate, QEvent, QObject, Qt, pyqtSignal
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDateEdit, QDoubleSpinBox, QFileDialog,
                             QHBoxLayout, QHeaderView, QLineEdit, QListWidget, QPushButton, QSpinBox,
                             QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

CPU = os.cpu_count() or 4
RULE_CHOICES = ["critical", "log", "local", "ignore"]
RULE_HELP = ("critical: the healthchecks.io check goes down at once and you are notified ('go and look'); "
             "while it stands no 'all is well' ping goes out, so keep it for what cannot wait.\n"
             "log: an entry in the check's timeline; nobody is notified.\n"
             "local: alerts.log, the GUI and the station page only.\n"
             "ignore: written to alerts.log, nothing else.")

# (section title, advanced?, [(key, label, kind, options, help)])
SECTIONS = [
    ("Folders", False, [
        ("watch.roots", "Folders to watch", "dirlist", None,
         "Recording folders (or .7z/.zip archives). Subfolders are included when 'Include subfolders' is on."),
        ("watch.recursive", "Include subfolders", "bool", None, ""),
        ("watch.archives", "Read archives", "bool", None,
         "Also analyse recordings inside .7z/.zip archives found in these folders, in place (never extracted)."),
        ("output_dir", "Output folder", "dir", None,
         "Database, HTML reports, logs and model caches go here. Relative paths are relative to the config file."),
    ]),
    ("Song detection", False, [
        ("song.method", "Method", "choice", ["auto", "reference", "trained", "zero_shot"],
         "auto: trained head if present, else reference songs (the bird's own, else the species library), "
         "else zero_shot.\n"
         "reference: similarity to the bird's own song (recommended).\n"
         "trained: head trained on labelled clips (Tools tab).\n"
         "zero_shot: Perch's species score; responds to calls too."),
        ("song.reference.by_source", "Reference songs per bird", "sourcemap", None,
         "Bird/box id (as parsed from filenames) and folder(s) of that bird's song recordings."),
        ("song.reference.default", "Reference songs for other birds", "dirlist", None,
         "Used for any bird without its own reference."),
        ("song.reference.species_dir", "Species song libraries", "dir", None,
         "One folder per species (e.g. 'zebra finch') of song examples shared by all birds of that species. "
         "Empty: <station output folder>/species_songs."),
        ("song.reference.use_species", "Use the species library", "bool", None,
         "A bird without its own reference is scored against its species' song library (when it has songs), "
         "instead of Perch's species score."),
        ("song.threshold", "Song threshold", "optfloat", (0.0, 1.0, 0.01, 0.5),
         "A window counts as song when its score is at least this. Unchecked: method default (0.5)."),
        ("perch.target_labels", "Species (Perch class names)", "strlist", None,
         "Used for the 'bird sound' score, e.g. Taeniopygia guttata, Lonchura striata, Serinus canaria."),
        ("song.vocal_threshold", "Bird-sound threshold", "float", (0.0, 1.0, 0.01), ""),
        ("song.bout_gap_seconds", "Join song bouts closer than (s)", "float", (0.0, 5.0, 0.1),
         "Song sound separated by less than this counts as one bout. Re-cut with `chirpwatcher bouts`."),
        ("song.bout_min_seconds", "Shortest song bout (s)", "float", (0.0, 5.0, 0.1),
         "Shorter bouts are dropped."),
        ("song.join_files", "Join bouts across back-to-back recordings", "bool", None,
         "A song that runs from the end of one recording into the next (a recorder writing e.g. 60 s files) "
         "counts as one bout, and the player shows the two recordings as one."),
        ("song.join_files_max_gap_seconds", "Back-to-back recordings: at most apart (s)", "float",
         (0.0, 5.0, 0.05), "Two recordings are back to back when the second starts within this of the end of "
         "the first. The silence across the boundary must still be shorter than the bout join above."),
        ("song.refine_edges", "Refine bout edges by sound content", "bool", None,
         "Perch listens to the single sound events at each bout's edges: noise and calls are cut off, song "
         "cut at a 5 s window edge is added, and a 'bout' without song is removed. About 4-5 extra Perch "
         "inputs per bout. Re-cut earlier files with `chirpwatcher bouts`."),
        ("song.refine_split", "Split bouts where the song stops", "bool", None,
         "A pause in the song as long as the bout join above splits the bout even when calls or noise fill it: "
         "only song holds a bout together. Perch checks the middle of each such pause (a few more inputs per bout)."),
        ("song.refine_keep_intro", "Keep introductory notes", "bool", None,
         "Notes just before the first song syllable that score between noise and song stay in the bout."),
        ("song.refine_threshold", "Edge event: song from score", "optfloat", (0.0, 1.0, 0.01, 0.25),
         "Unchecked: calibrated from the bird's own data (midway between non-song and song events)."),
        ("song.refine_intro_threshold", "Edge event: intro note from score", "optfloat", (0.0, 1.0, 0.01, 0.15),
         "Unchecked: calibrated (the score 95% of non-song events stay below)."),
    ]),
    ("Performance", False, [
        ("resources.max_threads", "CPU threads", "int", (1, CPU),
         f"Threads for Perch/numpy. This PC has {CPU}. Fewer = gentler on the recorder."),
        ("resources.priority", "Process priority", "choice", ["below_normal", "idle", "normal"], ""),
        ("resources.device", "Device", "choice", ["auto", "cpu", "gpu", "wsl"],
         "Native Windows TensorFlow is CPU-only. wsl: Perch runs on the GPU in WSL2 (a server ChirpWatcher "
         "starts on demand; needs TensorFlow with CUDA in WSL, see README)."),
        ("resources.prep_threads", "File-reading threads", "int", (1, CPU),
         "Files read and analysed in parallel while Perch runs."),
    ]),
    ("Watching", False, [
        ("watch.poll_seconds", "Check for new files every (s)", "int", (2, 3600), ""),
        ("watch.settle_seconds", "File must be unchanged for (s)", "float", (0, 600, 1), ""),
        ("watch.invalid_grace_seconds", "Retry unreadable files for (s)", "int", (0, 86400), ""),
        ("watch.today_report_minutes", "Update day pages every (min)", "float", (0.1, 1440, 1), ""),
        ("watch.overview_report_minutes", "Update overview every (min)", "float", (1, 1440, 1), ""),
    ]),
    ("Filenames", False, [
        ("filenames.format", "Format", "choice", ["auto", "chirp", "sap", "regex"],
         "Check how names are parsed on the Filenames tab."),
        ("filenames.source", "Bird/box id from", "choice", ["auto", "prefix", "suffix", "folder", "root", "regex"], ""),
        ("filenames.regex", "Custom regex", "str", None,
         "Named groups: (?P<datetime>...) or year month day hour minute second [ms]; optional (?P<source>...)."),
        ("filenames.datetime_format", "Datetime format (strptime)", "str", None, "e.g. %Y%m%d_%H%M%S"),
        ("filenames.fallback_to_mtime", "Unparseable names: use file time", "bool", None, ""),
        ("watch.extensions", "File extensions", "strlist", None, ""),
    ]),
    ("Reports", False, [
        ("report.day_start_hour", "Day starts at hour", "int", (0, 23),
         "e.g. 6 to count 00:00-05:59 as the previous day."),
        ("report.top_n_files", "Top song files listed", "int", (0, 1000), ""),
        ("report.events", "Experiment events", "lines", None,
         "One per line: date, optional time, label. Drawn as labelled lines on the report's day axes.\n"
         "e.g.  2026-09-22 tutor on\n       2026-09-25 14:30 surgery"),
        ("map.enabled", "Sound map", "bool", None,
         "Build a map of the bird's sounds (similar windows close together; UMAP of Perch embeddings) "
         "with the overview report, and rebuild it as data grows."),
        ("map.max_points", "Windows on the map", "int", (500, 100000),
         "A sample spread evenly over the days. More = slower to build (about 30 s for 15000)."),
        ("map.bout_max_points", "Bouts on the bout map", "int", (100, 50000),
         "The bout map (Choose clips… > Map: song bouts, or `chirpwatcher bout-map`) places song bouts, one dot "
         "each, heard from their start with the sound around them masked. Built on request: each new bout "
         "needs a Perch run (about 1-3 inputs per bout)."),
        ("map.bout_embedding", "Bout map: a bout is", "choice", ["mean", "first"],
         "mean: the mean of its 5 s Perch inputs (the whole bout); first: its first 5 s only (intro notes and "
         "first motifs, the same length for every bout). Rebuild the bout map after changing it (no new Perch run)."),
    ]),
    ("Song development", False, [
        ("development.enabled", "Song development analyses", "bool", None,
         "Adds a Song development section to the overview: day-by-day similarity to the final (or tutor) song, "
         "song variability, change from the day before, syllable types per day and their order (syntax). "
         "The syllables are redone with the report when a new day of song has come in."),
        ("development.per_day", "Song windows per day", "int", (20, 5000), "Sample size per day."),
        ("development.target_days", "Compare with the last N days", "int", (1, 30),
         "Without a tutor: similarity to the bird's song of its last N days."),
        ("development.tutor", "Tutor / adult song", "dirlist", None,
         "Folders of the tutor's (or an adult's) song: similarity to it instead. Embedded once with "
         "Tools > Compute tutor similarity."),
        ("development.syllables.bouts_per_day", "Syllables: bouts per day", "int", (1, 1000), ""),
        ("development.syllables.max_bouts", "Syllables: at most bouts", "int", (50, 100000), ""),
        ("development.syllables.min_syllable_ms", "Syllables: shortest (ms)", "float", (1, 500, 1), ""),
        ("development.syllables.min_gap_ms", "Syllables: shortest gap (ms)", "float", (0, 200, 1), ""),
        ("development.syllables.threshold_db", "Syllables: dB above the quiet", "float", (1, 60, 0.5), ""),
    ]),
    ("Alerts", False, [
        ("alerts.enabled", "Alerts", "bool", None,
         "The watcher warns when a bird stops being recorded, sings far less than usual, or fails. Alerts show "
         "on the station page and here, go to alerts.log in the output folder, and to the healthchecks.io "
         "check below."),
        ("alerts.url", "Healthchecks.io ping URL", "str", None,
         "Where this bird's alerts leave the PC: https://hc-ping.com/<uuid> (or a self-hosted Healthchecks). "
         "Each bird can have its own (a station shared by a few people: each sets their own on their birds); "
         "set here in the station's settings it is the URL of every bird without its own. Birds with the same "
         "URL share one check, and a check only hears about its own birds. "
         "Create a check there (Period 5 min, Grace 30 min) and add how you want to be told (e-mail, phone "
         "app, ntfy, Slack, Teams...) as its integrations. While the watcher runs and nothing critical "
         "stands for its birds it pings 'all is well'; a critical alert takes the check down at once; other "
         "alerts are entries in its timeline. If the PC restarts, is switched off, or the watcher dies or "
         "freezes, the pings stop and healthchecks.io tells you. Empty = nothing leaves the PC. Send test "
         "alert checks every check. Not in a bird's exported settings: set it again where it is imported."),
        ("alerts.url_env", "Or read it from environment variable", "str", None,
         "When this environment variable is set, its value is used instead of the URL above."),
        ("alerts.ping_minutes", "Ping every (min)", "float", (1, 1440, 1),
         "How often 'all is well' is sent. Set the check's Period to this and its Grace to a few times it."),
        ("alerts.refail_minutes", "Repeat a failure every (min)", "float", (1, 1440, 5),
         "While something critical stands, /fail is posted again this often: the timeline says 'still "
         "failing', and a /fail lost on the way is corrected. (healthchecks.io notifies on a change, so this "
         "does not nag; its Account Settings > Email Reports can remind you hourly or daily.)"),
        ("alerts.stale_minutes", "Frozen after (min)", "float", (2, 1440, 5),
         "The watcher's status not moving for this long counts as frozen: the ping is withheld, so the "
         "check goes down. Long enough for writing a large report."),
        ("alerts.max_per_hour", "At most alerts an hour", "int", (1, 1000),
         "A cap on what is sent to the check; an alert storm teaches people to ignore it."),
        ("alerts.active_hours", "Awake hours", "pair", (0, 24),
         "e.g. 7 and 21 for lights on. The rest is sleep time: no recording or song is expected, so no "
         "alerts then (but errors), and 'no new recording' counts awake time only: with 7-21 and 60 min, "
         "a silent morning first alerts at 8:00, not at 7:00."),
        ("alerts.no_files_minutes", "No new recording for (min)", "optfloat", (1, 10000, 5, 60),
         "Unchecked: the station's stale time (60 min)."),
        ("alerts.no_song_by", "No song yet by (HH:MM)", "str", None, "e.g. 10:00. Empty = off."),
        ("alerts.low_song_method", "Little song is judged by", "choice", ["model", "percent"],
         "model: how improbable the song so far is for the time of day, against the bird's learned usual "
         "and its day-to-day spread (a p-value; early in the day, when little is expected, the range is "
         "wide). percent: below a fixed share of the median of the 7 days before. Both are always shown; "
         "this picks which one raises the alert."),
        ("alerts.low_song_p", "Model: alert below p", "optfloat", (0.0001, 0.5, 0.001, 0.01),
         "Alert when the song so far is this improbable for the time of day, or more so. Only while "
         "recordings come in. Unchecked: the default, 0.01 (on the 7 birds of the test station, 0.01 "
         "alerted on 12 of 182 days, all of them real drops). To switch it off, set Little song is to ignore."),
        ("alerts.low_song_percent", "Percent: song below % of usual", "optfloat", (1, 100, 5, 30),
         "Song so far today below this share of the bird's usual by the same time (median of the 7 days "
         "before; only when that usual is at least 5 min)."),
        ("alerts.song_half_life_days", "Model: memory (half-life, days)", "float", (1, 60, 1),
         "How fast the model forgets: a day's weight halves every this many days."),
        ("alerts.song_adapt", "Model: learn a change fast", "choice", ["up", "both", "off"],
         "After 2 surprising days in a row the same way, mostly forget the old days. up (default): only for "
         "more song, so a lasting drop keeps being reported instead of being learned as normal in 2 days."),
        ("alerts.song_judge_from_percent", "Model: judge from (% of usual day)", "float", (0.5, 90, 1),
         "Today is judged once the bird's usual day has reached this share of its song (10 = from the time "
         "it has usually sung a tenth of a day's song). Lower: earlier alerts, more false alarms at dawn, "
         "when a late start is common."),
        ("alerts.error_files", "Unreadable files per day", "int", (0, 100000), "0 = off."),
        ("alerts.rules.no_files", "No new recording is", "choice", RULE_CHOICES, RULE_HELP),
        ("alerts.rules.processing_stopped", "Processing stopped is", "choice", RULE_CHOICES, RULE_HELP),
        ("alerts.rules.error_files", "Unreadable files are", "choice", RULE_CHOICES, RULE_HELP),
        ("alerts.rules.no_song", "No song yet is", "choice", RULE_CHOICES, RULE_HELP),
        ("alerts.rules.low_song", "Little song is", "choice", RULE_CHOICES, RULE_HELP),
        ("alerts.rules.check_unreachable", "Check unreachable is", "choice", ["local", "ignore"],
         "Said in alerts.log, the watcher log and here when posts to the check keep failing. It cannot be "
         "sent through the check it is about."),
        ("digest.enabled", "Daily digest", "bool", None,
         "When a day ends, write a one-page summary of every bird (digests folder in the output folder)."),
        ("digest.send", "Send the digest to the check", "bool", None,
         "Also put the digest text in the healthchecks.io check's timeline (a log entry: nobody is notified)."),
        ("digest.email.to", "E-mail the digest to", "strlist", None, "Comma-separated addresses. Empty = off."),
        ("digest.email.smtp_host", "SMTP server", "str", None, "e.g. smtp.gmail.com (port and login below)."),
        ("digest.email.smtp_port", "SMTP port", "int", (1, 65535), ""),
        ("digest.email.username", "SMTP user name", "str", None,
         "The password is read from the environment variable named below (never stored in the settings)."),
        ("digest.email.password_env", "Password environment variable", "str", None, ""),
    ]),
    ("Perch model", True, [
        ("perch.enabled", "Run Perch", "bool", None, "Off = only file counts and signal features."),
        ("perch.model", "Model", "editchoice", ["perch_v2", "perch_v2_cpu"], "Or a SavedModel folder path."),
        ("perch.window_seconds", "Window (s)", "float", (1, 10, 0.5), ""),
        ("perch.hop_seconds", "Hop (s)", "float", (0.5, 10, 0.5), "Smaller than the window = overlap (more CPU)."),
        ("perch.batch_size", "Batch size", "int", (1, 256), ""),
        ("perch.channel", "Channel", "editchoice", ["mean", "0", "1"], ""),
        ("perch.store_embeddings", "Store embeddings", "bool", None, "Needed for future repertoire analysis."),
        ("song.reference.purify_iterations", "Reference purify iterations", "int", (0, 10), ""),
        ("song.reference.keep_fraction", "Reference keep fraction", "float", (0.05, 1, 0.05), ""),
        ("song.zero_shot_logit_offset", "Zero-shot logit offset", "float", (-10, 10, 0.1), ""),
    ]),
    ("Signal features (tier 1)", True, [
        ("tier1.band_hz", "Band (Hz)", "pair", (0, 48000), ""),
        ("tier1.nfft", "FFT size", "int", (64, 8192), ""),
        ("tier1.hop", "FFT hop", "int", (16, 8192), ""),
        ("tier1.threshold_db_above_floor", "Sound threshold (dB above floor)", "float", (0, 60, 0.5), ""),
        ("tier1.min_syllable_ms", "Min syllable (ms)", "float", (0, 1000, 1), ""),
        ("tier1.min_gap_ms", "Min gap (ms)", "float", (0, 1000, 1), ""),
        ("tier1.gate_min_sound_sec", "Skip Perch below sound (s)", "float", (0, 60, 0.05), ""),
    ]),
]


def get_key(d: dict, key: str):
    for k in key.split("."):
        d = d[k]
    return d


def set_key(d: dict, key: str, value):
    parts = key.split(".")
    for k in parts[:-1]:
        d = d.setdefault(k, {})
    d[parts[-1]] = value


class Field(QWidget):
    changed = pyqtSignal()


class BoolField(Field):
    def __init__(self, *_):
        super().__init__()
        self.w = QCheckBox()
        self.w.stateChanged.connect(self.changed)
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.addWidget(self.w); lay.addStretch()

    def get(self): return self.w.isChecked()
    def set(self, v): self.w.setChecked(bool(v))


class IntField(Field):
    def __init__(self, opts):
        super().__init__()
        self.w = QSpinBox(); self.w.setRange(*opts)
        self.w.valueChanged.connect(self.changed)
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.addWidget(self.w); lay.addStretch()

    def get(self): return int(self.w.value())
    def set(self, v): self.w.setValue(int(v))


class FloatField(Field):
    def __init__(self, opts):
        super().__init__()
        lo, hi, step = opts[:3]
        self.w = QDoubleSpinBox(); self.w.setRange(lo, hi); self.w.setSingleStep(step)
        self.w.setDecimals(3 if step < 0.1 else 2)
        self.w.valueChanged.connect(self.changed)
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.addWidget(self.w); lay.addStretch()

    def get(self): return float(self.w.value())
    def set(self, v): self.w.setValue(float(v))


class OptFloatField(Field):
    """Checkbox 'custom' + value; unchecked means None (use the default)."""

    def __init__(self, opts):
        super().__init__()
        lo, hi, step, self.default = opts
        self.cb = QCheckBox("custom")
        self.w = QDoubleSpinBox(); self.w.setDecimals(4 if 0 < lo < 0.001 else 3)  # before the range: it rounds
        self.w.setRange(lo, hi); self.w.setSingleStep(step)
        self.cb.stateChanged.connect(lambda: (self.w.setEnabled(self.cb.isChecked()), self.changed.emit()))
        self.w.valueChanged.connect(self.changed)
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.cb); lay.addWidget(self.w); lay.addStretch()

    def get(self): return float(self.w.value()) if self.cb.isChecked() else None

    def set(self, v):
        self.cb.setChecked(v is not None)
        self.w.setValue(float(v if v is not None else self.default))
        self.w.setEnabled(v is not None)


class OptDateField(Field):
    """Checkbox + date; unchecked means None. Value is a 'YYYY-MM-DD' string."""

    def __init__(self, opts=None):
        super().__init__()
        self.cb = QCheckBox(opts or "set")
        self.w = QDateEdit(); self.w.setCalendarPopup(True); self.w.setDisplayFormat("yyyy-MM-dd")
        self.w.setDate(QDate.currentDate())
        self.cb.stateChanged.connect(lambda: (self.w.setEnabled(self.cb.isChecked()), self.changed.emit()))
        self.w.dateChanged.connect(self.changed)
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.cb); lay.addWidget(self.w); lay.addStretch()

    def get(self): return self.w.date().toString("yyyy-MM-dd") if self.cb.isChecked() else None

    def set(self, v):
        self.cb.setChecked(bool(v))
        if v:
            self.w.setDate(QDate.fromString(str(v)[:10], "yyyy-MM-dd"))
        self.w.setEnabled(bool(v))


class StrField(Field):
    def __init__(self, *_):
        super().__init__()
        self.w = QLineEdit()
        self.w.textChanged.connect(self.changed)
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.addWidget(self.w)

    def get(self): return self.w.text().strip() or None
    def set(self, v): self.w.setText("" if v is None else str(v))


class StrListField(StrField):
    """Comma-separated list."""

    def get(self): return [s.strip() for s in self.w.text().split(",") if s.strip()]
    def set(self, v): self.w.setText(", ".join(v or []))


class LinesField(Field):
    """One item per line."""

    def __init__(self, *_):
        super().__init__()
        from PyQt5.QtWidgets import QPlainTextEdit
        self.w = QPlainTextEdit()
        self.w.setFixedHeight(90)
        self.w.textChanged.connect(self.changed)
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.addWidget(self.w)

    def get(self): return [s.strip() for s in self.w.toPlainText().splitlines() if s.strip()]
    def set(self, v): self.w.setPlainText("\n".join(str(x) for x in (v or [])))


class ChoiceField(Field):
    def __init__(self, opts, editable=False):
        super().__init__()
        self.w = QComboBox(); self.w.setEditable(editable); self.w.addItems(opts)
        self.w.currentTextChanged.connect(self.changed)
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.addWidget(self.w); lay.addStretch()

    def get(self):
        t = self.w.currentText().strip()
        return int(t) if t.isdigit() else t

    def set(self, v):
        v = str(v)
        if self.w.findText(v) < 0:
            self.w.addItem(v)
        self.w.setCurrentText(v)


class PairField(Field):
    def __init__(self, opts):
        super().__init__()
        self.a, self.b = QSpinBox(), QSpinBox()
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        for w in (self.a, self.b):
            w.setRange(*opts); w.valueChanged.connect(self.changed); lay.addWidget(w)
        lay.addStretch()

    def get(self): return [int(self.a.value()), int(self.b.value())]
    def set(self, v): self.a.setValue(int(v[0])); self.b.setValue(int(v[1]))


class DirField(Field):
    """A folder; with opts == "archive" also a .7z/.zip archive of recordings (read in place)."""
    def __init__(self, opts=None, *_):
        super().__init__()
        self.w = QLineEdit(); b = QPushButton("Browse...")
        b.clicked.connect(self._browse); self.w.textChanged.connect(self.changed)
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.addWidget(self.w); lay.addWidget(b)
        if opts == "archive":
            a = QPushButton("Archive...")
            a.setToolTip("A .7z or .zip of recordings, read in place (no need to extract it)")
            a.clicked.connect(self._archive); lay.addWidget(a)

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Choose folder", self.w.text())
        if d:
            self.w.setText(d)

    def _archive(self):
        f, _ = QFileDialog.getOpenFileName(self, "Choose archive", self.w.text(), "Archives (*.7z *.zip)")
        if f:
            self.w.setText(f)

    def get(self): return self.w.text().strip()
    def set(self, v): self.w.setText(str(v or ""))


class DirListField(Field):
    def __init__(self, *_):
        super().__init__()
        self.list = QListWidget(); self.list.setMaximumHeight(90)
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        add, arc, rem = QPushButton("Add folder..."), QPushButton("Add archive..."), QPushButton("Remove")
        arc.setToolTip("A .7z or .zip of recordings, read in place (no need to extract it)")
        add.clicked.connect(self._add); arc.clicked.connect(self._add_archive); rem.clicked.connect(self._remove)
        btns = QVBoxLayout(); btns.addWidget(add); btns.addWidget(arc); btns.addWidget(rem); btns.addStretch()
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.addWidget(self.list); lay.addLayout(btns)

    def _add(self):
        d = QFileDialog.getExistingDirectory(self, "Add folder")
        if d:
            self.list.addItem(d); self.changed.emit()

    def _add_archive(self):
        f, _ = QFileDialog.getOpenFileName(self, "Add archive", "", "Archives (*.7z *.zip)")
        if f:
            self.list.addItem(f); self.changed.emit()

    def _remove(self):
        for it in self.list.selectedItems():
            self.list.takeItem(self.list.row(it))
        self.changed.emit()

    def get(self): return [self.list.item(i).text() for i in range(self.list.count())]

    def set(self, v):
        self.list.clear()
        self.list.addItems([str(x) for x in (v or [])])


class SourceMapField(Field):
    """Table: bird id | folders (';'-separated)."""

    def __init__(self, *_):
        super().__init__()
        self.t = QTableWidget(0, 2); self.t.setHorizontalHeaderLabels(["Bird / box id", "Song folder(s)"])
        self.t.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.t.verticalHeader().setVisible(False); self.t.setMaximumHeight(130)
        self.t.itemChanged.connect(self.changed)
        add, rem = QPushButton("Add bird..."), QPushButton("Remove")
        add.clicked.connect(self._add); rem.clicked.connect(self._remove)
        btns = QVBoxLayout(); btns.addWidget(add); btns.addWidget(rem); btns.addStretch()
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.addWidget(self.t); lay.addLayout(btns)

    def _row(self, src, folders):
        r = self.t.rowCount(); self.t.insertRow(r)
        self.t.setItem(r, 0, QTableWidgetItem(str(src)))
        self.t.setItem(r, 1, QTableWidgetItem("; ".join(folders)))

    def _add(self):
        d = QFileDialog.getExistingDirectory(self, "Folder with this bird's song recordings")
        if d:
            self._row("bird id", [d]); self.t.editItem(self.t.item(self.t.rowCount() - 1, 0)); self.changed.emit()

    def _remove(self):
        for r in sorted({i.row() for i in self.t.selectedIndexes()}, reverse=True):
            self.t.removeRow(r)
        self.changed.emit()

    def get(self):
        out = {}
        for r in range(self.t.rowCount()):
            src = (self.t.item(r, 0).text() if self.t.item(r, 0) else "").strip()
            fol = [f.strip() for f in (self.t.item(r, 1).text() if self.t.item(r, 1) else "").split(";") if f.strip()]
            if src and fol:
                out[src] = fol
        return out

    def set(self, v):
        self.t.blockSignals(True)
        self.t.setRowCount(0)
        for src, folders in (v or {}).items():
            self._row(src, [folders] if isinstance(folders, str) else folders)
        self.t.blockSignals(False)


KINDS = {"bool": BoolField, "int": IntField, "float": FloatField, "optfloat": OptFloatField, "str": StrField,
         "optdate": OptDateField,
         "strlist": StrListField, "lines": LinesField, "choice": ChoiceField, "editchoice": lambda o: ChoiceField(o, editable=True),
         "pair": PairField, "dir": DirField, "dirlist": DirListField, "sourcemap": SourceMapField}


class _WheelGuard(QObject):
    """Scrolling the settings page must not change spin boxes/combos under the mouse."""

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Wheel and not obj.hasFocus():
            ev.ignore()
            return True
        return False


_guard = _WheelGuard()


def make_field(kind, opts) -> Field:
    w = KINDS[kind](opts)
    for child in w.findChildren((QSpinBox, QDoubleSpinBox, QComboBox)):
        child.setFocusPolicy(Qt.StrongFocus)
        child.installEventFilter(_guard)
    return w
