"""A bird's settings in a file of their own, to take it to another station (another PC).

``export_bird`` writes the bird's station entry (species, threshold, day 0 and its label,
references, overrides) to a small YAML file, by default ``<bird output>/bird_settings.yaml`` so
that it travels with the bird's output folder. Paths inside the bird's output folder (its song
reference) are written as ``<output>/...`` and paths in the station's species library as
``<species library>/...``, so they follow the folders to wherever they are copied. The station's
own settings (GPU, threads) are not in it: they belong to each PC. Nor is the bird's healthchecks.io
check (alerts.url / url_env): a settings file gets copied, and a second PC pinging the same check
would report it healthy while the first is dead. Set the check again where the bird is imported.

``import_bird`` adds the bird to a station: its output folder is ``<output_root>/<name>`` there
(copy the bird's output folder in, to keep its analysis), and its recordings are where you say
(a folder or a .7z/.zip archive). Recordings analysed before they moved are found again under
the new root by their path inside it (see locate.py), so nothing is analysed twice.
"""
from __future__ import annotations

import copy
import datetime as dt
import os
from pathlib import Path

import yaml

from chirpwatcher.station import Station, _as_list, check_bird

KIND = "chirpwatcher bird settings"
FILE = "bird_settings.yaml"
OUT, LIB = "<output>", "<species library>"


def _species_dir(st: Station, bird: dict) -> Path:
    return Path(st.config_for(bird)["song"]["reference"]["species_dir"])


def _portable(p: str, out: Path, lib: Path, st: Station) -> str:
    q = st._resolve(p)
    for base, tag in ((out, OUT), (lib, LIB)):
        try:
            rel = q.resolve().relative_to(base.resolve())
            return tag + ("/" + rel.as_posix() if rel.parts else "")
        except (ValueError, OSError):
            pass
    return q.as_posix()


def export_bird(st: Station, name: str, out: str | os.PathLike | None = None) -> Path:
    """Write the bird's settings file; returns its path."""
    from chirpwatcher import __version__
    bird = copy.deepcopy(st.get(name))
    out_dir, lib = st.bird_dir(bird), _species_dir(st, bird)
    roots = [st._resolve(r).as_posix() for r in _as_list(bird.pop("roots", None) or bird.pop("root", None))]
    bird.pop("root", None)
    bird.pop("output", None)  # an output folder is the importing station's business
    al = (bird.get("overrides") or {}).get("alerts")
    if isinstance(al, dict):  # the healthchecks.io check belongs to the PC that watches the bird
        al.pop("url", None)
        al.pop("url_env", None)
        if not al:
            bird["overrides"].pop("alerts")
        if not bird["overrides"]:
            bird.pop("overrides")
    if bird.get("reference"):
        bird["reference"] = [_portable(r, out_dir, lib, st) for r in _as_list(bird["reference"])]
    if bird.get("ref_date"):
        bird["ref_date"] = str(bird["ref_date"])
    data = {"kind": KIND, "version": 1, "chirpwatcher": __version__,
            "exported": dt.datetime.now().isoformat(timespec="seconds"),
            "from_station": st.path.as_posix() if st.path else None,
            "analysed_root": roots[0] if len(roots) == 1 else roots,
            "bird": bird}
    path = Path(out) if out else out_dir / FILE
    if path.is_dir():
        path = path / FILE
    from chirpwatcher import guard
    guard.refuse(path, what="write the bird's settings file")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = ("# ChirpWatcher: one bird's settings. Import it into a station with\n"
            "#   chirpwatcher import-bird -c station.yaml <this file> --root <its recordings: folder or .7z/.zip>\n"
            "# (or the control panel's Import bird...). <output> = the bird's output folder there.\n"
            + yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=None))
    path.write_text(text, encoding="utf-8")
    return path


def read_bird_file(path: str | os.PathLike) -> dict:
    """The settings file's contents (a file, or a bird output folder holding one)."""
    p = Path(path)
    if p.is_dir():
        p = p / FILE
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except OSError as e:
        raise ValueError(f"cannot read {p}: {e}") from None
    if not isinstance(data, dict) or data.get("kind") != KIND or not isinstance(data.get("bird"), dict):
        raise ValueError(f"{p} is not a ChirpWatcher bird settings file (export one with chirpwatcher export-bird)")
    data["_file"] = str(p)
    return data


def import_bird(st: Station, data: dict, root=None, name: str | None = None,
                output: str | None = None) -> tuple[dict, list[str]]:
    """Add the bird of a settings file to the station (not saved). Returns (bird entry, notes):
    what was found in its output folder, recordings found again in their new place, and any
    path that does not exist here."""
    bird = copy.deepcopy(data["bird"])
    bird["name"] = name or bird.get("name")
    roots = _as_list(root) if root else _as_list(data.get("analysed_root"))
    bird.pop("roots", None)
    bird.pop("root", None)
    if len(roots) == 1:
        bird["root"] = roots[0]
    else:
        bird["roots"] = roots
    if output:
        bird["output"] = output
    notes = []
    if bird["name"] in st.names():
        raise ValueError(f"this station already has a bird named {bird['name']!r} (import it under another name)")
    check_bird(bird)
    out_dir, lib = st.bird_dir(bird), _species_dir(st, bird)

    def local(p: str) -> str:
        for tag, base in ((OUT, out_dir), (LIB, lib)):
            if p == tag or p.startswith(tag + "/"):
                return _station_relative(st, base / p[len(tag) + 1:] if p != tag else base)
        return p
    if bird.get("reference"):
        bird["reference"] = [local(r) for r in _as_list(bird["reference"])]
    st.add(bird)
    for r in roots:
        if not st._resolve(r).exists():
            notes.append(f"recordings: {r} does not exist here (set the bird's root to where they are)")
    for r in _as_list(bird.get("reference")):
        if not st._resolve(r).exists():
            notes.append(f"reference: {r} does not exist here")
    db = out_dir / "chirpwatcher.sqlite"
    if not db.exists():
        notes.append(f"no analysis in {out_dir} yet: copy the bird's output folder there to keep it "
                     "(else it starts from scratch)")
        return bird, notes
    from chirpwatcher import locate
    from chirpwatcher.db import Store
    cfg = st.config_for(bird)
    store = Store(db)
    try:
        n = len(store.paths())
        said = []
        ok = locate.check(cfg, store, say=said.append)
        notes.append(f"analysis found in {out_dir}: {n:,} recordings")
        notes += [s.split("] ", 1)[-1] for s in said]
        if ok and not said and n:
            notes.append("its recordings are where they were analysed")
    finally:
        store.close()
    return bird, notes


def _station_relative(st: Station, p: Path) -> str:
    """A path as the station file writes it: relative to the station's folder when inside it."""
    if st.path is not None:
        try:
            return p.resolve().relative_to(Path(st.path).parent.resolve()).as_posix()
        except (ValueError, OSError):
            pass
    return Path(p).as_posix()
