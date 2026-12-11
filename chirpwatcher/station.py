"""A station: several birds, each with its own recordings folder, settings,
database and reports, watched by one process that loads Perch once.

station.yaml::

    output_root: D:/chirpwatcher_out     # each bird writes to <output_root>/<name>/
    defaults:                            # any setting from config.example.yaml
      resources: {max_threads: 8}
    birds:
      - name: ZF_26251
        root: D:/data/ZF_26251           # or roots: [..., ...]
        species: zebra finch             # or Perch class name(s)
        reference: [D:/songs/ZF_26251]   # folders/files of this bird's song
        threshold: 0.5                   # song threshold (omit: method default)
        ref_date: 2026-03-15             # day 0 (hatch, or first day in the box); omit: from Chirp's
                                         # day folders (dph46, day_3, ...)
        day_label: dph                   # how days since ref_date are labelled (omit: from the folders)
        enabled: true
        output: null                     # optional: a different output folder
        overrides: {tier1: {band_hz: [400, 9000]}}   # any other per-bird setting

A plain single-bird config (no ``birds:`` key) still works: it is treated as a
station with one bird whose output folder is the config's ``output_dir``.
"""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

from chirpwatcher.config import DEFAULTS, Config, _merge, json_safe, load_config

# Friendly species names -> Perch 2 class names (used for the "bird sound" score).
SPECIES: dict[str, list[str]] = {
    "zebra finch": ["Taeniopygia guttata"],
    "bengalese finch": ["Lonchura striata"],
    "canary": ["Serinus canaria"],
    "nightingale": ["Luscinia megarhynchos", "Luscinia luscinia"],
    "budgerigar": ["Melopsittacus undulatus"],
    "starling": ["Sturnus vulgaris"],
    "house sparrow": ["Passer domesticus"],
}

# Settings shared by all birds: the watcher is one process with one model.
# (alerts.url / url_env are per bird: a station is often shared, and each person has their own check.)
STATION_ONLY = ["resources", "perch.model", "watch.poll_seconds",
                "alerts.ping_minutes", "alerts.refail_minutes", "alerts.stale_minutes", "alerts.max_per_hour"]
# Settings that have their own field in a bird entry (not set through overrides).
BIRD_FIELDS = ["watch.roots", "output_dir", "perch.target_labels", "song.threshold", "song.reference.default",
               "report.ref_date", "report.day_label"]
STATION_FILE_DEFAULTS = {"filenames": {"source": "root"}}  # bird id = the bird's folder name
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def species_labels(species) -> list[str]:
    if not species:
        return []
    if isinstance(species, (list, tuple)):
        out: list[str] = []
        for s in species:
            out += species_labels(s)
        return out
    return list(SPECIES.get(str(species).strip().lower(), [str(species).strip()]))


def species_name(labels: list[str]):
    """Inverse of species_labels: a friendly name when one matches exactly."""
    for name, lab in SPECIES.items():
        if sorted(lab) == sorted(labels):
            return name
    return labels[0] if len(labels) == 1 else list(labels)


def _as_list(v) -> list[str]:
    if v is None:
        return []
    return [str(v)] if isinstance(v, (str, os.PathLike)) else [str(x) for x in v]


def _has_key(d: dict, key: str) -> bool:
    for k in key.split("."):
        if not isinstance(d, dict) or k not in d:
            return False
        d = d[k]
    return True


def _pop_key(d: dict, key: str):
    parts = key.split(".")
    for k in parts[:-1]:
        if not isinstance(d, dict) or k not in d:
            return
        d = d[k]
    if isinstance(d, dict):
        d.pop(parts[-1], None)


def _prune(d: dict) -> dict:
    """Drop empty sub-dicts left behind by _pop_key."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            v = _prune(v)
            if not v:
                continue
        out[k] = v
    return out


def _diff(data: dict, base: dict) -> dict:
    """Keys of ``data`` whose values differ from ``base``."""
    out = {}
    for k, v in data.items():
        b = base.get(k) if isinstance(base, dict) else None
        if isinstance(v, dict) and isinstance(b, dict):
            sub = _diff(v, b)
            if sub:
                out[k] = sub
        elif v != b:
            out[k] = v
    return out


class Station:
    def __init__(self, data: dict | None = None, path: str | os.PathLike | None = None,
                 legacy: Config | None = None):
        data = copy.deepcopy(data or {})
        self.path = Path(path).resolve() if path else None
        self.legacy = legacy
        self.output_root: str = str(data.get("output_root") or "chirpwatcher_output")
        self.defaults: dict = data.get("defaults") or {}
        self.birds: list[dict] = list(data.get("birds") or [])
        unknown = set(data) - {"output_root", "defaults", "birds"}
        if unknown:
            print(f"[station] warning: unknown top-level keys ignored: {sorted(unknown)}")
        for b in self.birds:
            check_bird(b)
            self._protect(b)
        names = [b["name"] for b in self.birds]
        dup = {n for n in names if names.count(n) > 1}
        if dup:
            raise ValueError(f"duplicate bird names in station: {sorted(dup)}")

    def _protect(self, bird: dict):
        from chirpwatcher import guard
        guard.register([self._resolve(r) for r in _as_list(bird.get("roots") or bird.get("root")) if r])

    def check_outputs(self):
        """Refuse a station whose file or output folders are inside a bird's recordings."""
        from chirpwatcher import guard
        try:
            if self.path is not None:
                guard.refuse(self.path, what="save the station file")
            if self.legacy is None:
                for b in self.birds:
                    guard.check_outputs(self.config_for(b))
            else:
                guard.check_outputs(self.legacy)
        except guard.DataWriteRefused as e:
            raise ValueError(str(e)) from None

    # ------------------------------------------------------------- paths --
    def _resolve(self, p) -> Path:
        q = Path(os.path.expandvars(os.path.expanduser(str(p))))
        if not q.is_absolute() and self.path is not None:
            q = self.path.parent / q
        return q

    @property
    def root_dir(self) -> Path:
        """Station-wide files: watcher status/lock/log and the all-birds index.html."""
        if self.legacy is not None:
            return self.legacy.output_dir
        return self._resolve(self.output_root)

    @property
    def index_path(self) -> Path:
        return self.root_dir / "index.html"

    def bird_dir(self, bird: dict) -> Path:
        if self.legacy is not None:
            return self.legacy.output_dir
        return self._resolve(bird["output"]) if bird.get("output") else self.root_dir / bird["name"]

    # ------------------------------------------------------------- birds --
    def names(self) -> list[str]:
        return [b["name"] for b in self.birds]

    def get(self, name: str) -> dict:
        for b in self.birds:
            if b["name"] == name:
                return b
        raise KeyError(name)

    def select(self, names: list[str] | None = None, include_disabled: bool = False) -> list[dict]:
        """Birds named in ``names`` (comma-separated entries allowed), else every enabled bird."""
        if not names:
            return [b for b in self.birds if include_disabled or b.get("enabled", True)]
        wanted = [n.strip() for item in names for n in item.split(",") if n.strip()]
        unknown = [n for n in wanted if n not in self.names()]
        if unknown:
            raise SystemExit(f"Unknown bird(s) {unknown}; this station has {self.names()}")
        return [self.get(n) for n in wanted]

    def add(self, bird: dict):
        check_bird(bird)
        if bird["name"] in self.names():
            raise ValueError(f"a bird named {bird['name']!r} already exists")
        self._protect(bird)
        self.birds.append(bird)

    def remove(self, name: str):
        self.birds = [b for b in self.birds if b["name"] != name]

    # ----------------------------------------------------------- configs --
    def base_config(self) -> Config:
        """Station-wide settings (defaults merged over built-ins)."""
        if self.legacy is not None:
            return self.legacy
        cfg = Config(_merge(_merge(DEFAULTS, STATION_FILE_DEFAULTS), self.defaults))
        cfg.path = self.path
        cfg["output_dir"] = str(self.root_dir)
        return cfg

    def config_for(self, bird: dict) -> Config:
        """The full config one bird runs with."""
        if self.legacy is not None:
            return self.legacy  # cfg.bird stays None: messages and reports read as before
        data = _merge(_merge(DEFAULTS, STATION_FILE_DEFAULTS), self.defaults)
        ov = copy.deepcopy(bird.get("overrides") or {})
        for key in STATION_ONLY + BIRD_FIELDS:
            _pop_key(ov, key)
        data = _merge(data, ov)
        roots = _as_list(bird.get("roots") or bird.get("root"))
        data["watch"]["roots"] = [str(self._resolve(r)) for r in roots]
        self._protect(bird)
        data["output_dir"] = str(self.bird_dir(bird))
        labels = species_labels(bird.get("species"))
        if labels:
            data["perch"]["target_labels"] = labels
        if not data["song"]["reference"].get("species_dir"):
            data["song"]["reference"]["species_dir"] = str(self.root_dir / "species_songs")
        else:
            data["song"]["reference"]["species_dir"] = str(self._resolve(data["song"]["reference"]["species_dir"]))
        if bird.get("reference"):
            data["song"]["reference"]["default"] = [str(self._resolve(r)) for r in _as_list(bird["reference"])]
        if bird.get("threshold") is not None:
            data["song"]["threshold"] = float(bird["threshold"])
        if bird.get("ref_date"):
            data["report"]["ref_date"] = str(bird["ref_date"])
        if bird.get("day_label"):
            data["report"]["day_label"] = str(bird["day_label"])
        cfg = Config(data)
        cfg.path = self.path
        cfg.bird = bird["name"]
        cfg.station_index = self.index_path
        return cfg

    def inherited(self, bird: dict) -> dict:
        """Settings this bird would get without its overrides (for the GUI)."""
        b = dict(bird, overrides={})
        return dict(self.config_for(b))

    # -------------------------------------------------------------- save --
    def to_dict(self) -> dict:
        birds = []
        for b in self.birds:
            b = {k: v for k, v in b.items() if v not in (None, [], {}, "") or k == "name"}
            if b.get("enabled", True) is True:
                b.pop("enabled", None)
            if "overrides" in b:
                b["overrides"] = _prune(b["overrides"])
                if not b["overrides"]:
                    del b["overrides"]
            birds.append(b)
        return json_safe({"output_root": self.output_root, "defaults": _prune(self.defaults), "birds": birds})

    def save(self, path: str | os.PathLike | None = None):
        if self.legacy is not None:
            raise ValueError("this is a single-bird config; convert it to a station first")
        path = Path(path or self.path)
        for b in self.birds:
            self._protect(b)
        self.check_outputs()
        from chirpwatcher import guard
        try:
            guard.refuse(path, what="save the station file")
        except guard.DataWriteRefused as e:
            raise ValueError(str(e)) from None
        text = ("# ChirpWatcher station: shared defaults + one entry per bird.\n"
                "# Any setting from config.example.yaml can go under defaults: or a bird's overrides:.\n"
                + yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True, default_flow_style=None))
        tmp = Path(str(path) + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
        self.path = path.resolve()


def check_bird(b: dict):
    name = str(b.get("name") or "")
    if not NAME_RE.fullmatch(name):
        raise ValueError(f"bird name {name!r}: use letters, digits, '.', '_' or '-' (it becomes a folder name)")
    if not (b.get("root") or b.get("roots")):
        raise ValueError(f"bird {name}: set root (its recordings folder)")
    extra = set(b) - {"name", "root", "roots", "species", "reference", "threshold", "enabled", "output",
                      "ref_date", "day_label", "overrides"}
    if b.get("ref_date"):
        parse_ref_date(b["ref_date"], name)
    if extra:
        raise ValueError(f"bird {name}: unknown keys {sorted(extra)} (put other settings under overrides:)")


def parse_ref_date(v, name: str = ""):
    """A bird's ref_date as a date (YAML may already have turned it into one)."""
    import datetime as dt
    if isinstance(v, dt.date):
        return v if not isinstance(v, dt.datetime) else v.date()
    try:
        return dt.date.fromisoformat(str(v).strip())
    except ValueError:
        raise ValueError(f"bird {name}: ref_date {v!r} is not a date (use YYYY-MM-DD)") from None


def is_station_file(path) -> bool:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except OSError:
        return False
    return isinstance(data, dict) and "birds" in data


def load_station(path: str | os.PathLike) -> Station:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if "birds" in data:
        return Station(data, path)
    cfg = load_config(path)
    st = Station({"birds": [{"name": _legacy_name(cfg), "root": cfg["watch"]["roots"] or ["."]}]},
                 path, legacy=cfg)
    return st


def _legacy_name(cfg: Config) -> str:
    stem = cfg.path.stem if cfg.path else "bird"
    return stem if NAME_RE.fullmatch(stem) else "bird"


def bird_from_config(path, station: Station, name: str | None = None) -> dict:
    """Turn an old single-bird config into a bird entry for ``station``.

    The bird keeps the config's output folder, so nothing is re-analysed.
    Settings that differ from the station defaults become overrides."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = load_config(path)
    name = name or _legacy_name(cfg)
    bird: dict[str, Any] = {"name": name}
    roots = cfg["watch"]["roots"]
    bird["root" if len(roots) == 1 else "roots"] = roots[0] if len(roots) == 1 else roots
    labels = (raw.get("perch") or {}).get("target_labels")
    if labels:
        bird["species"] = species_name(labels)
    song = raw.get("song") or {}
    if song.get("threshold") is not None:
        bird["threshold"] = song["threshold"]
    rep = raw.get("report") or {}
    if rep.get("ref_date"):
        bird["ref_date"] = str(rep["ref_date"])
    if rep.get("day_label"):
        bird["day_label"] = str(rep["day_label"])
    ref = song.get("reference") or {}
    by = ref.get("by_source") or {}
    if ref.get("default"):
        bird["reference"] = _as_list(ref["default"])
    elif len(by) == 1:
        bird["reference"] = _as_list(next(iter(by.values())))
        by = {}
    bird["output"] = cfg.output_dir.as_posix()

    ov = copy.deepcopy(raw)
    for key in STATION_ONLY + BIRD_FIELDS + ["song.reference.by_source"]:
        _pop_key(ov, key)
    if by:
        ov.setdefault("song", {}).setdefault("reference", {})["by_source"] = by
    base = station.base_config()
    ov = _diff(_prune(ov), dict(base))
    if ov:
        bird["overrides"] = ov
    check_bird(bird)
    return bird
