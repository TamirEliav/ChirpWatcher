"""Recording-time and source extraction from WAV filenames.

Supported layouts
-----------------
chirp : ``[<prefix>_]<epoch_ms>_<YYYYMMDD>_<HHMMSS>_<mmm>[_<suffix>][_rNN].wav``
        (Chirp's writer; the date/time tokens are local wall-clock time.)
sap   : ``<bird>_<excel_serial>.<ms_since_midnight>_<M>_<D>_<h>_<m>_<s>[_tag].wav``
        (Sound Analysis Pro; e.g. ``24250_45517.10002944_8_13_2_46_42.wav``.)
regex : any user regex with named groups, either ``datetime`` (+ ``datetime_format``)
        or ``year month day hour minute second [ms]``; optional ``source``.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from pathlib import Path

CHIRP_RE = re.compile(
    r"^(?:(?P<prefix>.+?)_)?"
    r"(?P<epoch_ms>\d{12,14})_(?P<date>\d{8})_(?P<time>\d{6})_(?P<ms>\d{3})"
    r"(?:_(?P<suffix>.+?))?(?:_r\d{2})?$"
)

SAP_RE = re.compile(
    r"^(?P<bird>[^_]+)_(?P<serial>\d{5})\.(?P<msday>\d+)"
    r"_(?P<month>\d{1,2})_(?P<day>\d{1,2})"
    r"_(?P<hour>\d{1,2})_(?P<minute>\d{1,2})_(?P<second>\d{1,2})"
    r"(?:_+(?P<tag>.*))?$"
)

EXCEL_EPOCH = dt.datetime(1899, 12, 30)


@dataclass
class ParsedName:
    time: dt.datetime          # naive local wall-clock time of the recording onset
    source: str                # bird / box / stream identifier
    fmt: str                   # which parser matched ("chirp", "sap", "regex", "mtime")
    tag: str = ""              # leftover suffix/tag, if any


def _parse_chirp(stem: str) -> tuple[dt.datetime, dict] | None:
    m = CHIRP_RE.match(stem)
    if not m:
        return None
    t = dt.datetime.strptime(m["date"] + m["time"], "%Y%m%d%H%M%S")
    t += dt.timedelta(milliseconds=int(m["ms"]))
    return t, {"prefix": m["prefix"] or "", "suffix": m["suffix"] or ""}


def _parse_sap(stem: str) -> tuple[dt.datetime, dict] | None:
    m = SAP_RE.match(stem)
    if not m:
        return None
    date = EXCEL_EPOCH + dt.timedelta(days=int(m["serial"]))
    # The decimal part is milliseconds since midnight (not zero-padded).
    t = date + dt.timedelta(milliseconds=int(m["msday"]))
    hms = (int(m["hour"]), int(m["minute"]), int(m["second"]))
    if (t.hour, t.minute, t.second) != hms or (t.month, t.day) != (int(m["month"]), int(m["day"])):
        # Trust the explicit tokens if the encoded fraction disagrees.
        t = date.replace(hour=hms[0], minute=hms[1], second=hms[2])
    return t, {"prefix": m["bird"], "suffix": m["tag"] or ""}


def _parse_regex(stem: str, pattern: re.Pattern, dt_format: str | None) -> tuple[dt.datetime, dict] | None:
    m = pattern.search(stem)
    if not m:
        return None
    g = m.groupdict()
    if g.get("datetime"):
        if not dt_format:
            raise ValueError("filenames.regex has a 'datetime' group but no filenames.datetime_format")
        t = dt.datetime.strptime(g["datetime"], dt_format)
    else:
        t = dt.datetime(
            int(g["year"]) + (2000 if len(g["year"]) == 2 else 0),
            int(g["month"]), int(g["day"]),
            int(g.get("hour") or 0), int(g.get("minute") or 0), int(g.get("second") or 0),
        )
        if g.get("ms"):
            t += dt.timedelta(milliseconds=int(g["ms"]))
    return t, {"prefix": g.get("source") or "", "suffix": "", "source": g.get("source")}


def _label(name: str) -> str:
    """A folder name as a source label; an archive (.7z/.zip) acts as a folder named without its suffix."""
    low = name.lower()
    for suf in (".7z", ".zip"):
        if low.endswith(suf) and len(name) > len(suf):
            return name[: -len(suf)]
    return name


class FilenameParser:
    def __init__(self, cfg: dict, roots: list[str] | None = None):
        self.fmt = cfg.get("format", "auto")
        self.source_mode = cfg.get("source", "auto")
        self.fallback_to_mtime = cfg.get("fallback_to_mtime", True)
        self.dt_format = cfg.get("datetime_format")
        self.regex = re.compile(cfg["regex"]) if cfg.get("regex") else None
        if self.fmt == "regex" and self.regex is None:
            raise ValueError("filenames.format is 'regex' but filenames.regex is empty")
        self.roots = [Path(r).resolve() for r in (roots or [])]

    def _folder_source(self, path: Path) -> str:
        parent = path.parent.resolve()
        for root in self.roots:
            try:
                rel = parent.relative_to(root)
            except ValueError:
                continue
            # First folder below the watch root (e.g. the bird/box folder).
            return _label(rel.parts[0] if rel.parts else root.name)
        return _label(parent.name)

    def _root_source(self, path: Path) -> str:
        parent = path.parent.resolve()
        for root in self.roots:
            if parent == root or root in parent.parents:
                return _label(root.name)
        return _label(parent.name)

    def parse(self, path: str | Path) -> ParsedName | None:
        path = Path(path)
        stem = path.stem
        order = {
            "auto": ["chirp", "sap"] + (["regex"] if self.regex else []),
            "chirp": ["chirp"], "sap": ["sap"], "regex": ["regex"],
        }[self.fmt]
        result = None
        for name in order:
            if name == "chirp":
                r = _parse_chirp(stem)
            elif name == "sap":
                r = _parse_sap(stem)
            else:
                r = _parse_regex(stem, self.regex, self.dt_format)
            if r:
                result = (r[0], r[1], name)
                break
        if result is None:
            if not self.fallback_to_mtime:
                return None
            from chirpwatcher import archives
            t = dt.datetime.fromtimestamp(archives.stat(path)[1])
            src = self._root_source(path) if self.source_mode == "root" else self._folder_source(path)
            return ParsedName(t, src, "mtime")

        t, tokens, fmt = result
        mode = self.source_mode
        if mode == "folder":
            source = self._folder_source(path)
        elif mode == "root":
            # One watch root per bird: the root folder's name is the bird.
            source = self._root_source(path)
        elif mode == "suffix":
            source = tokens.get("suffix") or self._folder_source(path)
        elif mode in ("prefix", "regex"):
            source = tokens.get("prefix") or self._folder_source(path)
        else:  # auto
            source = tokens.get("source") or tokens.get("prefix") or self._folder_source(path)
        return ParsedName(t, source, fmt, tokens.get("suffix", ""))
