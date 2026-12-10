"""The recordings are never changed: a hard rule.

ChirpWatcher only reads a bird's recordings (its root folders and .7z/.zip archives). It never
writes, adds, moves, renames or deletes anything inside them, and never touches their dates.
Everything it makes goes to the output folders. This module is the one check every place that
writes files goes through: a path inside any bird's recordings (any bird this process has seen,
not only the one being worked on) is refused with ``DataWriteRefused``.

Roots are registered when a station or config is loaded and when a bird's config is made, so
the check also covers the other birds of the station.
"""
from __future__ import annotations

import os
from pathlib import Path

_ROOTS: set[str] = set()


class DataWriteRefused(PermissionError):
    """An attempt to write inside a bird's recordings (refused, nothing written)."""


def _norm(p) -> str:
    p = os.path.expanduser(str(p))
    try:
        p = os.path.realpath(p)
    except OSError:
        p = os.path.abspath(p)
    return os.path.normcase(os.path.normpath(p))


def register(roots) -> None:
    """Remember recordings roots (folders or archives) to protect."""
    for r in roots or ():
        if r:
            _ROOTS.add(_norm(r))


def roots(cfg=None) -> list[str]:
    extra = []
    if cfg is not None:
        try:
            extra = [_norm(r) for r in cfg["watch"]["roots"] or ()]
        except (KeyError, TypeError):
            extra = []
    return sorted(_ROOTS.union(extra))


def data_root_of(path, cfg=None) -> str | None:
    """The recordings root that ``path`` is (or is inside), or None."""
    p = _norm(path)
    for r in roots(cfg):
        if p == r or p.startswith(r.rstrip(os.sep) + os.sep):
            return r
    return None


def refuse(path, cfg=None, what: str = "write") -> Path:
    """Raise DataWriteRefused if ``path`` is inside any bird's recordings; else return it."""
    r = data_root_of(path, cfg)
    if r is not None:
        raise DataWriteRefused(
            f"refused to {what} {path}: it is inside a bird's recordings ({r}). ChirpWatcher never changes "
            "the recordings; choose a folder outside them (e.g. the bird's output folder).")
    return Path(path)


def check_outputs(cfg) -> None:
    """A bird's output and species-library folders must be outside every bird's recordings."""
    refuse(cfg["output_dir"], cfg, "put output in")
    sd = (cfg.get("song", {}).get("reference", {}) or {}).get("species_dir")
    if sd:
        refuse(sd, cfg, "put the species song library in")


def clear() -> None:
    """Forget registered roots (tests)."""
    _ROOTS.clear()
