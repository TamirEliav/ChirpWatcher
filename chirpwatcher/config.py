"""Configuration: a YAML file merged over built-in defaults.

Every key is optional; see ``config.example.yaml`` for documentation.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "watch": {
        "roots": [],                 # folders to scan (recursively)
        "recursive": True,
        "extensions": [".wav"],
        "archives": True,            # also read recordings inside .7z/.zip archives found under the roots
        "poll_seconds": 30,          # how often the watcher looks for new files
        "settle_seconds": 5,         # skip files modified more recently than this
        "invalid_grace_seconds": 600,  # unreadable files younger than this are retried, not flagged
        "today_report_minutes": 5,   # watcher: refresh today's page at most this often
        "overview_report_minutes": 30,  # watcher: refresh the overview this often
        "stale_minutes": 60,         # health warning when a bird has no new file for this long
    },
    "filenames": {
        "format": "auto",            # auto | chirp | sap | regex
        "regex": None,               # used when format == regex (named groups)
        "datetime_format": None,     # strptime format for a (?P<datetime>...) group
        "source": "auto",            # auto | prefix | suffix | folder | root | regex
        "fallback_to_mtime": True,   # unparseable names: use file mtime
    },
    "output_dir": "output",
    "resources": {
        "priority": "below_normal",  # normal | below_normal | idle
        "max_threads": 4,            # CPU threads for numpy/TensorFlow
        "device": "auto",            # auto | cpu | gpu | wsl (Perch on the GPU through WSL2, see perch_server)
        "prep_threads": 4,           # files read + analysed in parallel while Perch runs
        "wsl": {},                   # for device wsl: distro, python, port, batch, idle_minutes (see perch.py)
    },
    "tier1": {
        "band_hz": [500, 10000],     # band used for loudness/sound detection
        "nfft": 512,
        "hop": 256,
        "threshold_db_above_floor": 12.0,  # sound = band energy this far above the noise floor
        "min_syllable_ms": 10,
        "min_gap_ms": 5,
        "gate_min_sound_sec": 0.1,   # files with less sound than this skip Perch
    },
    "perch": {
        "enabled": True,
        "model": "perch_v2",         # perch_v2 | perch_v2_cpu | path to a SavedModel folder
        "window_seconds": 5.0,
        "hop_seconds": 5.0,          # < window_seconds for overlapping windows
        "batch_size": 16,
        "channel": "mean",           # mean | 0 | 1 ...
        "target_labels": ["Taeniopygia guttata"],  # Perch class names used by the zero-shot score
        "store_embeddings": True,
    },
    "song": {
        "method": "auto",            # auto | reference | trained | zero_shot
        "reference": {
            "default": [],           # folders/files of song used for any bird without its own
            "by_source": {},         # {bird_id: [folders/files]}
            "species_dir": None,     # species song libraries (<dir>/<species>/); None = <station output
                                     # folder>/species_songs (single-bird config: <output_dir>/species_songs)
            "use_species": True,     # no own reference: score against the species library when it has songs
            "purify_iterations": 3,
            "keep_fraction": 0.5,
        },
        "head_path": None,           # default: <output_dir>/models/song_head.joblib
        "threshold": None,           # window is "song" when score >= threshold (None = per-method default)
        "vocal_threshold": 0.5,      # species score above this = "vocal activity" (calls or song)
        "zero_shot_logit_offset": 0.0,  # added to the target logit before the sigmoid
        "bout_gap_seconds": 0.5,     # song sound closer than this = one bout (rendition)
        "bout_min_seconds": 0.3,     # shorter bouts are dropped
        "join_files": True,          # a bout running into the next recording (back to back) is one bout
        "join_files_max_gap_seconds": 0.1,  # "back to back": the next file starts within this of the end
        "refine_edges": True,        # bout edges set by what the sound is: Perch on single sound events (refine.py)
        "refine_keep_intro": True,   # introductory notes just before the song stay in the bout
        "refine_split": True,        # song events bout_gap_seconds apart split a bout, even with calls between
        "refine_threshold": None,    # an event is song when its score >= this (None = calibrated per bird)
        "refine_intro_threshold": None,  # ... an intro note when >= this (None = calibrated per bird)
    },
    "report": {
        "day_start_hour": 0,         # a "day" starts at this local hour
        "top_n_files": 30,
        "ref_date": None,            # day 0 for "days since" (hatch or first day in the box); None = from
                                     # Chirp's day folders (dph46, day_3, ...) when there are any
        "day_label": None,           # e.g. "dph"; None = from the folder names, else "day"
        "events": [],                # experiment events drawn on the day axes: "YYYY-MM-DD [HH:MM] label"
    },
    "alerts": {                      # checked by the watcher about once a minute (see alerts.py, healthcheck.py)
        "enabled": True,
        # Off the PC a bird's alerts go to ONE healthchecks.io check: the "all is well" ping, the /fail of
        # a critical alert, the /log of everything else. Notification methods are set up THERE.
        "url": None,                 # the check's ping URL, https://hc-ping.com/<uuid>; per bird (a shared
                                     # station: one per person), else the station's. Same URL = same check
        "url_env": "CHIRPWATCHER_HC_URL",  # or an environment variable holding it (wins over url)
        "ping_minutes": 5,           # "all is well", while the watcher is publishing AND nothing critical stands
        "refail_minutes": 60,        # re-post /fail this often while something critical stands
        "stale_minutes": 30,         # watcher status not moving for this long = frozen: the ping is withheld
        "max_per_hour": 10,          # at most this many alerts an hour to the check
        "active_hours": [0, 24],     # awake hours, e.g. [7, 21] for lights on; the rest is sleep time: no
                                     # recording or song is expected, no alerts but errors, and the time
                                     # without a new recording counts awake time only
        "no_files_minutes": None,    # no new recording for this long (None = watch.stale_minutes)
        "no_song_by": None,          # "10:00": alert when there is no song yet by this time (recordings needed)
        "low_song_method": "model",  # what raises low_song: "model" (low_song_p) or "percent" (low_song_percent);
                                     # both are always computed and shown
        "low_song_p": 0.01,          # model: song so far this improbable for the time of day (None = off)
        "low_song_percent": None,    # percent: song so far below this % of the usual by now (usual >= 5 min)
        "song_half_life_days": 7,    # model: how fast old days are forgotten (weight halves every this many days)
        "song_adapt": "up",          # model: after 2 surprising days in a row, learn fast: up | both | off
        "song_judge_from_percent": 10,  # model: judge today once the usual day has this % of its song
        "error_files": 20,           # this many unreadable files in a day (0 = off)
        # What each rule is worth: critical (the check goes down, healthchecks notifies), log (an entry in
        # the check's timeline, nobody is notified), local (alerts.log, GUI, station page only), ignore.
        "rules": {
            "no_files": "critical",
            "processing_stopped": "critical",
            "error_files": "log",
            "no_song": "log",
            "low_song": "log",
            "check_unreachable": "local",   # local or ignore only
        },
    },
    "digest": {                      # daily summary of every bird, written when a day ends
        "enabled": True,
        "send": False,               # also send its text to the healthchecks.io check (a /log entry)
        "email": {"to": [], "from": None, "smtp_host": None, "smtp_port": 587, "starttls": True,
                  "username": None, "password_env": "CHIRPWATCHER_SMTP_PASSWORD"},
    },
    "development": {                 # song-development analyses (see development.py, syllables.py)
        "enabled": True,
        "per_day": 300,              # song windows per day in the sample
        "target_days": 3,            # similarity to the song of the last N days (when no tutor)
        "tutor": [],                 # folders of tutor/adult song: similarity to it instead
        "syllables": {
            "bouts_per_day": 30,     # song bouts per day cut into syllables
            "max_bouts": 2000,
            "min_syllable_ms": 15,
            "min_gap_ms": 5,
            "threshold_db": 12.0,    # syllable = band energy this far above the bout's quietest 10%
            "follow_song": True,     # with corrections: types follow the song as it changes (see README)
        },
    },
    "map": {                         # sound map: windows placed by similarity (UMAP of Perch embeddings)
        "enabled": True,             # build it with the overview report (and rebuild as data grows)
        "max_points": 15000,         # windows on the map, spread evenly over the days
        "min_sound_sec": 0.2,        # only windows with at least this much sound
        "rebuild_growth": 0.25,      # rebuild when windows with sound grew by this fraction
        "n_neighbors": 15,           # UMAP: larger = more global structure
        "min_dist": 0.1,             # UMAP: smaller = tighter islands
        "bout_max_points": 3000,     # bout map (on request): song bouts on it, spread evenly over the days
        "bout_embedding": "mean",    # bout map: "mean" of a bout's 5 s inputs, or its "first" (the song's start)
    },
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


class Config(dict):
    """Nested dict with attribute access for the top level and a few helpers."""

    path: Path | None = None
    bird: str | None = None            # set for a bird of a station
    station_index: Path | None = None  # the station's all-birds page, linked from reports

    @property
    def output_dir(self) -> Path:
        p = Path(os.path.expandvars(os.path.expanduser(self["output_dir"])))
        if not p.is_absolute() and self.path is not None:
            p = self.path.parent / p
        return p

    @property
    def db_path(self) -> Path:
        return self.output_dir / "chirpwatcher.sqlite"

    @property
    def head_path(self) -> Path:
        hp = self["song"].get("head_path")
        return Path(hp) if hp else self.output_dir / "models" / "song_head.joblib"


def save_config(data: dict, path: str | os.PathLike):
    """Write a full config (all keys, defaults included) as YAML."""
    plain = json_safe(data)
    text = ("# ChirpWatcher configuration (written by the GUI; all options, see config.example.yaml)\n"
            + yaml.safe_dump(plain, sort_keys=False, allow_unicode=True, default_flow_style=None))
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def json_safe(d):
    if isinstance(d, dict):
        return {str(k): json_safe(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [json_safe(v) for v in d]
    return d


def load_config(path: str | os.PathLike | None) -> Config:
    data: dict = {}
    if path is not None:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    cfg = Config(_merge(DEFAULTS, data))
    cfg.path = Path(path).resolve() if path is not None else None
    from chirpwatcher import guard
    base = cfg.path.parent if cfg.path is not None else Path.cwd()
    guard.register([base / r for r in cfg["watch"]["roots"] or ()])
    unknown = set(data) - set(DEFAULTS)
    if unknown:
        print(f"[config] warning: unknown top-level keys ignored: {sorted(unknown)}")
    return cfg
