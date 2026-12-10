"""Recordings that moved: found again by their path inside the data folder.

Everything a bird has analysed (database, embeddings, sound map, syllables, corrections) names a
recording by the path it had when it was analysed, e.g. ``E:/rec/BF_1/day_3/x.wav``. When the
bird's data is somewhere else now (another PC, another drive, or compressed into
``D:/data/BF_1.7z``) and its root points there, :func:`check` finds the same recordings under the
new root by their path below the old folder (``day_3/x.wav``, also inside an archive with a top
folder, ``BF_1.7z/BF_1/day_3/x.wav``), and keeps the move (old folder -> new place) in the bird's
database. Nothing that was saved is rewritten: every read goes through :func:`here`, so the data
can move again by pointing the root at its new place.
"""
from __future__ import annotations

import os

# (old folder, new place), as stored; matched case-insensitively on Windows
_MOVES: list[tuple[str, str]] = []
_warned: set = set()


def _norm(p) -> str:
    return os.path.normcase(os.path.normpath(str(p)))


def _under(p: str, prefix: str) -> bool:
    """Is the (normcased) path ``p`` the folder ``prefix`` or inside it?"""
    return p == prefix or p.startswith(prefix.rstrip(os.sep) + os.sep)


def add(old: str, new: str):
    """Know that what was under ``old`` is under ``new`` now (for every reader in this process)."""
    old, new = os.path.normpath(str(old)), os.path.normpath(str(new))
    for i, (o, _) in enumerate(_MOVES):
        if _norm(o) == _norm(old):
            _MOVES[i] = (old, new)
            break
    else:
        _MOVES.append((old, new))
    _MOVES.sort(key=lambda m: -len(m[0]))  # the most specific folder first


def clear():
    _MOVES.clear()


def _swap(path, frm: int, to: int) -> str:
    p = str(path)
    n = _norm(p)
    for m in _MOVES:
        a = _norm(m[frm])
        if _under(n, a):
            rest = os.path.normpath(p)[len(os.path.normpath(m[frm])):].lstrip("\\/")
            return os.path.join(m[to], rest) if rest else m[to]
    return p


def here(path) -> str:
    """Where a recording is now (its path as analysed, unless its folder moved)."""
    return _swap(path, 0, 1) if _MOVES else str(path)


def identity(path) -> str:
    """The path a recording found at ``path`` was analysed under (``path`` itself if it never moved)."""
    return _swap(path, 1, 0) if _MOVES else str(path)


def _in_roots(p: str, roots: list[str]) -> bool:
    n = _norm(p)
    return any(_under(n, r) for r in roots)


def check(cfg, store, found: list[str] | None = None, say=print) -> bool:
    """Make sure the bird's analysed recordings are found under its current root(s): when they are
    not, look for them there (``found``: the recordings under the roots, listed if not given) and
    keep the move. Returns False when the analysed recordings are nowhere under the roots, so that
    a scan does not take them all for new ones (and analyse everything again)."""
    for old, new in store.moves():
        add(old, new)
    paths = store.paths()
    if not paths:
        return True
    roots = [_norm(r) for r in cfg["watch"]["roots"]]
    lost = [p for p in paths if not _in_roots(here(p), roots)]
    if not lost:
        return True
    if found is None:
        from chirpwatcher.pipeline import iter_audio_files
        found = [os.path.normpath(p) for p, _, _ in iter_audio_files(cfg)]
    have = {_norm(p): p for p in found}
    name = getattr(cfg, "bird", None) or "this bird"
    for _ in range(4):  # recordings from more than one old folder: one move each
        if not lost or not have:
            break
        mv = _find(lost, have)
        if mv is None:
            break
        old, new = mv
        add(old, new)
        store.add_move(old, new)
        n = len(lost)
        lost = [p for p in lost if not _in_roots(here(p), roots)]
        say(f"[locate] {name}: {n - len(lost):,} analysed recordings found in their new place: {old} -> {new}")
    if not lost:
        return True
    key = (str(store.db_path), len(lost))
    whole = len(lost) == len(paths)
    if key not in _warned:
        _warned.add(key)
        if whole:
            say(f"[locate] {name}: none of its {len(paths):,} analysed recordings (e.g. {lost[0]}) were found under "
                f"{', '.join(cfg['watch']['roots'])}. Nothing new is analysed until they are: point the bird's root "
                f"at the folder or archive that holds them (same folders inside, e.g. day_3/...).")
        else:
            say(f"[locate] {name}: {len(lost):,} of {len(paths):,} analysed recordings are not under its root(s) "
                f"(e.g. {lost[0]}).")
    return not (whole and have)


def _find(lost: list[str], have: dict[str, str]) -> tuple[str, str] | None:
    """(old folder, new place) that puts most of ``lost`` among ``have``, or None."""
    try:
        old = os.path.commonpath(lost) if len(lost) > 1 else os.path.dirname(lost[0])
    except ValueError:  # on different drives: no one folder they came from
        return None
    step = max(1, len(lost) // 40)
    sample = lost[::step][:40]
    tails = [os.path.normcase(os.path.relpath(p, old)) for p in sample]
    t0 = os.sep + tails[0]
    best, score = None, 0
    seen = set()
    for n, real in have.items():
        if not n.endswith(t0):
            continue
        new = real[:len(real) - len(t0)]
        if _norm(new) in seen:
            continue
        seen.add(_norm(new))
        s = sum(_norm(os.path.join(new, t)) in have for t in tails)
        if s > score:
            best, score = new, s
    if best is None or score < 0.8 * len(tails):
        return None
    return old, best
