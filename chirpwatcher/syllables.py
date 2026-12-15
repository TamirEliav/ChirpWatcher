"""Syllable-level analysis (part of song development, on by default).

A sample of song bouts (``development.syllables.bouts_per_day`` per day, spread over the day,
at most ``max_bouts`` in all) is cut into syllables: runs of band energy at least
``threshold_db`` above the bout's quietest 10 %, gaps shorter than ``min_gap_ms`` closed and
syllables shorter than ``min_syllable_ms`` dropped. Each syllable is described by its
spectrogram (stretched to a fixed size, so the shape counts and not the length) plus its
duration; these are reduced (PCA), placed in 2-D (UMAP) and grouped into syllable types
(HDBSCAN, the sound map's clustering). Types are lettered A, B, ... in song order (see
`position_order`), assigned when loaded, so A is the type that usually comes first in a bout.

Syntax: the order of the types within each bout gives transition probabilities (what follows
what), their entropy and consistency per day, how much they change from day to day, and the
most common sequences.

Corrections: the report's syllable map lets the user merge, rename and move types and mark
noise; *Save corrections* writes ``<output>/syllable_corrections.json`` (a label for every
syllable shown). The next build takes it in as **reference examples**
(``models/syllable_reference.npz``: each labelled syllable's patch, duration and label, kept even
after its bout leaves the sample) and from then on types come from the labels instead of the
clustering: each syllable gets the label of its nearest reference examples in the features
(``_assign``). A syllable far from every example (see ``_assign``) is not forced into a type:
groups of such syllables become provisional types ("new 1", ...), the rest stay unsorted.
Type names then stay as saved (letters only for analyses without corrections).
Following the song (``development.syllables.follow_song``): syllables typed surely from the
labels become extra examples of half the weight, so a syllable that is unsure or far from the
user's examples but close to recent syllables of a type (a type that drifts as the song
develops) still gets that type (how 5).

Review aids, kept with the analysis: each syllable's NBR nearest neighbours by sound (for
`merge_suggestions`: two types that sound alike and sit in the same places in the song), its
cluster on the map, and its distance from the user's examples (in units of their usual spacing).

Saved to ``<output>/models/syllables.npz`` and rebuilt with the overview report when a new day
of song has come in or the bouts grew by a quarter (``needs_build``), or on
``chirpwatcher development --syllables``. Bouts already cut are kept in
``syllable_cache.npz``, so a rebuild reads only the new bouts' audio.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import string
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

NAME = "syllables.npz"
CACHE = "syllable_cache.npz"
REFERENCE = "syllable_reference.npz"     # labelled examples, from the user's corrections
CORRECTIONS = "syllable_corrections.json"  # written by the report page, in the bird's output folder
NOISE = -2                               # type of a sound marked "not a syllable"
NOISE_LABEL = "noise"
KNN = 7                                  # reference examples consulted per syllable
NEAR = 2.0                               # "near": within NEAR x the 95th percentile of a type's spacing
SURE = 0.6                               # the winning label's share of the neighbours' (weighted) votes
REF_CAP = 600                            # reference examples kept per label
FOLLOW_SURE = 0.8                        # following the song: a syllable typed this surely ...
FOLLOW_W = 0.5                           # ... becomes an example of half the weight of the user's own
FOLLOW_PASSES = 5                        # rounds of following (each can reach one step further)
NBR = 10                                 # each syllable's nearest neighbours by sound, kept for merge suggestions
NF, NT = 40, 32          # spectrogram patch size (frequency bins x time bins)
NFFT, HOP = 512, 64      # finer time steps than tier 1: syllables are tens of ms long
PAD = 0.3                # s read around each bout, so its quiet floor is found
MIN_SYLLABLES = 50
MIN_BOUTS = 5
REBUILD_GROWTH = 0.25
REBUILD_GONE = 0.2       # redone when this share of the bouts it was cut from is gone (bouts re-cut)
PARAMS = ("bouts_per_day", "max_bouts", "min_syllable_ms", "min_gap_ms", "threshold_db")


def path(cfg) -> Path:
    return cfg.output_dir / "models" / NAME


# The loaded analysis' type names and colour slots (set by `load`); None = letters A, B, ... and
# colours by type number (an analysis without corrections).
_NAMES: list[str] | None = None
_COLOURS: list[int] | None = None


def type_name(c: int) -> str:
    if c == NOISE:
        return "not a syllable"
    if c < 0:
        return "unsorted"
    if _NAMES is not None and c < len(_NAMES):
        return _NAMES[c]
    letters = string.ascii_uppercase
    return letters[c] if c < 26 else letters[c // 26 - 1] + letters[c % 26]


def colour_slot(c: int) -> int:
    """A type's place in the colour list: fixed per name once corrections exist."""
    return _COLOURS[c] if _COLOURS is not None and 0 <= c < len(_COLOURS) else c


def _signature(cfg) -> str:
    sc = cfg["development"]["syllables"]
    return json.dumps({"p": {k: sc[k] for k in PARAMS}, "band": list(cfg["tier1"]["band_hz"]),
                       "shift": int(cfg["report"]["day_start_hour"]), "v": 1}, sort_keys=True)


def _song_bouts(cfg, store, bouts: pd.DataFrame | None = None) -> pd.DataFrame:
    if bouts is None:
        from chirpwatcher.exports import prepared
        _, bouts = prepared(cfg, store)
    if "n_files" in bouts:  # syllables are cut from one recording: not bouts running into the next
        bouts = bouts[bouts["n_files"] == 1]
    return bouts[(bouts["offset"] - bouts["onset"]) >= 0.2]


def pick_bouts(cfg, store, bouts: pd.DataFrame | None = None) -> pd.DataFrame:
    """Song bouts to cut: per day `bouts_per_day` spread over the day, fewer per day when
    there are more days than `max_bouts` allows."""
    from chirpwatcher.exports import pick_spread
    sc = cfg["development"]["syllables"]
    b = _song_bouts(cfg, store, bouts)
    if b.empty:
        return b
    n_days = b["day"].nunique()
    per_day = max(1, min(int(sc["bouts_per_day"]), int(sc["max_bouts"]) // max(1, n_days)))
    picks = [g.iloc[pick_spread(g["time"], per_day)] for _, g in b.groupby("day")]
    return pd.concat(picks).reset_index(drop=True)


def meta(cfg) -> dict | None:
    p = path(cfg)
    if not p.exists():
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            return json.loads(str(z["meta"]))
    except Exception:
        return None


def needs_build(cfg, store, bouts: pd.DataFrame | None = None) -> bool:
    """True when there is no analysis yet, its settings changed, a new day of song came in, the
    song bouts grew by REBUILD_GROWTH since it was built, or more than REBUILD_GONE of the bouts it
    was cut from are gone (the bouts were re-cut: new thresholds, a new song model)."""
    b = _song_bouts(cfg, store, bouts)
    if len(b) < MIN_BOUTS:
        return False
    m = meta(cfg)
    if not m or m.get("sig") != _signature(cfg):
        return True
    last = str(max(b["day"]))
    if corrections_pending(cfg) or m.get("reference", "") != _ref_stamp(load_reference(cfg)):
        return True  # new corrections, or the reference was removed or replaced
    if last > str(m.get("last_day", "")) or len(b) >= (1 + REBUILD_GROWTH) * float(m.get("all_bouts") or 0):
        return True
    return gone_share(cfg, b) > REBUILD_GONE


def gone_share(cfg, bouts: pd.DataFrame) -> float:
    """Share of the bouts the analysis was cut from that are no longer among `bouts` (song bouts)."""
    try:
        with np.load(path(cfg), allow_pickle=False) as z:
            cut = set(zip(z["path"].astype(str), np.round(z["bout_on" if "bout_on" in z else "onset"], 3)))
    except Exception:
        return 0.0
    if not cut:
        return 0.0
    live = set(zip(bouts["path"].astype(str), np.round(bouts["onset"].to_numpy(np.float64), 3)))
    return len(cut - live) / len(cut)


# -------------------------------------------------------------- corrections --
def corrections_path(cfg) -> Path:
    return cfg.output_dir / CORRECTIONS


def _ref_path(cfg) -> Path:
    return cfg.output_dir / "models" / REFERENCE


def read_corrections(cfg) -> dict | None:
    p = corrections_path(cfg)
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) and isinstance(d.get("labels"), list) else None
    except Exception:
        return None


def load_reference(cfg) -> dict | None:
    """The reference examples: {path, onset, dur, patch (uint8), label, day, names (in the order
    first seen: their colour slots), absorbed (the "saved" stamp of the last corrections taken in)}."""
    p = _ref_path(cfg)
    if not p.exists():
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            if str(z["sig"]) != _signature(cfg):
                return None  # cut with other settings: the examples' patches would not match
            return {"path": z["path"].astype(str), "onset": z["onset"], "dur": z["dur"], "patch": z["patch"],
                    "label": z["label"].astype(str), "day": z["day"].astype(str),
                    "names": [str(x) for x in z["names"]], "absorbed": str(z["absorbed"])}
    except Exception:
        return None


def _save_reference(cfg, ref: dict):
    p = _ref_path(cfg)
    from chirpwatcher import guard
    guard.refuse(p, cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, sig=_signature(cfg), path=np.asarray(ref["path"], str),
                        onset=np.asarray(ref["onset"], np.float64), dur=np.asarray(ref["dur"], np.float32),
                        patch=np.asarray(ref["patch"], np.uint8), label=np.asarray(ref["label"], str),
                        day=np.asarray(ref["day"], str), names=np.asarray(ref["names"], str),
                        absorbed=str(ref["absorbed"]))
    os.replace(tmp, p)


def corrections_pending(cfg) -> bool:
    """A corrections file saved after the last one taken in."""
    c = read_corrections(cfg)
    if c is None:
        return False
    r = load_reference(cfg)
    return str(c.get("saved", "")) != (r["absorbed"] if r else None)


def _ref_stamp(ref: dict | None) -> str:
    """Which reference a build used: the save it took in last ("" without one)."""
    return str(ref["absorbed"]) if ref is not None and len(ref["label"]) else ""


def _ids(paths, onsets) -> list[tuple[str, float]]:
    return [(str(p), round(float(o), 3)) for p, o in zip(paths, onsets)]


def _match_labels(rows, paths, onsets, ids, tol: float = 0.002) -> dict:
    """{syllable id: saved label} for the syllables the saved labels name: same file, onset within
    ``tol`` seconds (the page rounds onsets, so exact keys would miss some)."""
    by_path: dict[str, list[tuple[float, str]]] = {}
    for row in rows:
        try:
            by_path.setdefault(str(row[0]), []).append((float(row[1]), str(row[2])))
        except (TypeError, ValueError, IndexError):
            continue
    found = {}
    for p, o, k in zip(paths, onsets, ids):
        cand = by_path.get(str(p))
        if not cand:
            continue
        d, name = min((abs(on - float(o)), n) for on, n in cand)
        if d <= tol:
            found[k] = name
    return found


def _spacing(F: np.ndarray, labels: np.ndarray) -> dict:
    """Per label, how far "near" reaches: NEAR x the 95th percentile of its examples' distance to
    their nearest other example (of any label). Labels with fewer than 3 examples use all examples."""
    from sklearn.neighbors import NearestNeighbors
    if len(F) < 2:
        return {}
    d, _ = NearestNeighbors(n_neighbors=2).fit(F).kneighbors(F)
    sp = d[:, 1]
    allq = float(np.percentile(sp, 95))
    out = {}
    for n in set(labels.tolist()):
        m = labels == n
        out[n] = NEAR * (float(np.percentile(sp[m], 95)) if m.sum() >= 3 else allq)
    return out


def _absorb(corr: dict, t: pd.DataFrame, P8: np.ndarray, F: np.ndarray, ref: dict | None,
            Fr: np.ndarray) -> tuple[dict, np.ndarray]:
    """The reference after a save: the saved labels of this sample's syllables, plus earlier
    examples whose bouts left the sample, relabelled from the save when near one of its examples
    (so merges and renames carry over to them) and kept as they were otherwise."""
    from sklearn.neighbors import NearestNeighbors
    ids = _ids(t["path"], t["onset"])
    lab = _match_labels(corr["labels"], t["path"], t["onset"], ids)
    rows = [i for i, k in enumerate(ids) if k in lab]
    got = {ids[i] for i in rows}
    new = {"path": [ids[i][0] for i in rows], "onset": t["onset"].to_numpy()[rows].tolist(),
           "dur": t["dur"].to_numpy()[rows].tolist(), "patch": list(P8[rows]),
           "label": [lab[ids[i]] for i in rows], "day": t["day"].astype(str).to_numpy()[rows].tolist()}
    Fn = [F[rows]]
    if ref is not None and len(ref["label"]):
        old = [j for j, k in enumerate(_ids(ref["path"], ref["onset"])) if k not in got]
        if old:
            olab = ref["label"][old].copy()
            if rows:
                nl = np.array(new["label"])
                tau = _spacing(F[rows], nl)
                d, ix = NearestNeighbors(n_neighbors=1).fit(F[rows]).kneighbors(Fr[old])
                near = d[:, 0] <= np.array([tau.get(nl[i], 0.0) for i in ix[:, 0]])
                olab[near] = nl[ix[near, 0]]
            for key in ("path", "onset", "dur", "patch", "day"):
                new[key] += list(np.asarray(ref[key])[old])
            new["label"] += olab.tolist()
            Fn.append(Fr[old])
    Fn = np.concatenate(Fn) if Fn else np.zeros((0, F.shape[1]))
    # at most REF_CAP examples per label: those of the save first, then a spread of the rest
    labels = np.array(new["label"])
    keep = []
    for n in dict.fromkeys(labels.tolist()):
        ix = np.flatnonzero(labels == n)
        keep += ix[np.linspace(0, len(ix) - 1, REF_CAP).astype(int)].tolist() if len(ix) > REF_CAP else ix.tolist()
    keep = sorted(set(keep))
    if ref is not None:
        names = list(ref["names"])
    else:  # the first save: the page's types in colour order, so the colours stay as they were
        names = [str(n) for n in (corr.get("names") or []) if isinstance(n, str)]
    for e in corr.get("edits") or []:  # a renamed type keeps its place (and so its colour)
        if isinstance(e, dict) and e.get("op") == "rename" and e.get("from") in names and e.get("to") not in names:
            names[names.index(e["from"])] = str(e["to"])
    order_seen = [str(r[2]) for r in corr["labels"] if len(r) > 2]
    for n in dict.fromkeys(order_seen + labels.tolist()):
        if n not in names:
            names.append(n)
    out = {k: [new[k][i] for i in keep] for k in ("path", "onset", "dur", "patch", "label", "day")}
    out["patch"] = np.stack(out["patch"]) if keep else np.zeros((0, NF, NT), np.uint8)
    out["names"], out["absorbed"] = names, str(corr.get("saved", ""))
    return {k: (np.asarray(v) if k not in ("names", "absorbed", "patch") else v) for k, v in out.items()}, Fn[keep]


def _assign(t: pd.DataFrame, F: np.ndarray, ref: dict, Fr: np.ndarray, cl: np.ndarray,
            min_new: int, follow: bool = True) -> tuple[np.ndarray, np.ndarray, list[str], list[int], np.ndarray]:
    """Types from the reference examples. A syllable that is an example keeps its label (how 1).
    Any other gets the label of its KNN nearest examples (votes weighted by 1 / distance; how 2),
    unless
      - it is *far*: its nearest example is further than that example's label reaches ("near" =
        within NEAR x the 95th percentile of the distances between neighbouring examples of that
        label, so tight types reach less far than loose ones) -> how 4;
      - or *unsure*: the winning label has less than SURE of the votes -> unsorted (how 3).
    With `follow` (a type that drifts as the song develops): the syllables typed with at least
    FOLLOW_SURE of the votes and within 1.5 usual spacings of the examples that typed them join the
    examples (weight FOLLOW_W, the reach of their label) and the far ones are voted again, up to
    FOLLOW_PASSES times, each reaching a step further: those typed now are how 5. (Unsure ones,
    between two of the user's types, stay unsorted: the user's call.)
    Far syllables left that share a cluster of the map (at least `min_new` of them) become a
    provisional type "new 1", ...; the others stay unsorted.
    Returns (type codes, how, names, colour slots, distance from the user's examples in units of
    the usual spacing of the nearest one's label: NEAR = far); "noise" becomes NOISE."""
    from sklearn.neighbors import NearestNeighbors
    labels = np.asarray(ref["label"]).astype(str)
    names = [n for n in ref["names"] if n != NOISE_LABEL and (labels == n).any()]
    slots = [ref["names"].index(n) for n in names]
    code = {n: i for i, n in enumerate(names)}
    code[NOISE_LABEL] = NOISE
    n = len(t)
    typ, how = np.full(n, -1, np.int32), np.full(n, 3, np.int8)
    share = np.zeros(n)
    own = {k: j for j, k in enumerate(_ids(ref["path"], ref["onset"]))}
    ownrow = np.array([own.get(k, -1) for k in _ids(t["path"], t["onset"])])
    tau = _spacing(Fr, labels)

    def vote(rows, E, lab, wt):
        """Votes for `rows` among examples E (labels lab, weights wt): (label, share, far, distance
        to the nearest in units of its label's usual spacing)."""
        if not len(rows):
            return []
        d, ix = NearestNeighbors(n_neighbors=min(KNN, len(lab))).fit(E).kneighbors(F[rows])
        reach = np.array([tau.get(x, np.inf) for x in lab[ix[:, 0]]])
        out = []
        for i in range(len(rows)):
            w = wt[ix[i]] / (d[i] + 1e-6)
            votes = {}
            for wj, j in zip(w, ix[i]):
                votes[lab[j]] = votes.get(lab[j], 0.0) + wj
            best = max(votes, key=votes.get)
            out.append((best, votes[best] / sum(votes.values()), d[i, 0] > reach[i], d[i, 0] / reach[i] * NEAR))
        return out

    dist = np.zeros(n, np.float32)
    rest = np.flatnonzero(ownrow < 0)
    for i in np.flatnonzero(ownrow >= 0):
        typ[i], how[i], share[i] = code[labels[ownrow[i]]], 1, 1.0
    for i, (best, sh, far, du) in zip(rest, vote(rest, Fr, labels, np.ones(len(labels)))):
        dist[i] = du
        if far:
            how[i] = 4
        elif sh >= SURE:
            typ[i], how[i], share[i] = code[best], 2, sh
    lab_of = {v: k for k, v in code.items()}
    step = dist.copy()  # distance to the examples that typed it (the user's, or for how 5 the followers')
    for _ in range(FOLLOW_PASSES if follow else 0):
        fol = np.flatnonzero(np.isin(how, (2, 5)) & (share >= FOLLOW_SURE) & (step <= NEAR * 0.75))
        todo = np.flatnonzero(how == 4)
        if not len(fol) or not len(todo):
            break
        flab = np.array([lab_of[c] for c in typ[fol]])
        keep = []
        for nm in set(flab.tolist()):  # at most REF_CAP followers per label, spread over the sample
            ix = np.flatnonzero(flab == nm)
            keep += ix[np.linspace(0, len(ix) - 1, REF_CAP).astype(int)].tolist() if len(ix) > REF_CAP else ix.tolist()
        fol, flab = fol[sorted(set(keep))], flab[sorted(set(keep))]
        E = np.concatenate([Fr, F[fol]])
        lab = np.concatenate([labels, flab])
        wt = np.concatenate([np.ones(len(labels)), np.full(len(fol), FOLLOW_W)])
        changed = 0
        for i, (best, sh, far, du) in zip(todo, vote(todo, E, lab, wt)):
            if not far and sh >= SURE:
                typ[i], how[i], share[i], step[i] = code[best], 5, sh, du
                changed += 1
        if not changed:
            break
    # far syllables that group together on the map: provisional new types, biggest first
    far = how == 4
    groups = pd.Series(cl[far]).value_counts()
    taken, j = set(names) | set(ref["names"]), 1
    for c, m in groups.items():
        if c < 0 or m < min_new:
            continue
        while f"new {j}" in taken:
            j += 1
        nm = f"new {j}"
        taken.add(nm)
        code[nm] = len(names)
        names.append(nm)
        slots.append(len(ref["names"]) + len(slots))
        typ[far & (cl == c)] = code[nm]
    return typ, how, names, slots, dist


def _neighbours(F: np.ndarray) -> np.ndarray:
    """Each syllable's NBR nearest other syllables by sound (row numbers)."""
    from sklearn.neighbors import NearestNeighbors
    k = min(NBR + 1, len(F))
    _, ix = NearestNeighbors(n_neighbors=k).fit(F).kneighbors(F)
    return ix[:, 1:].astype(np.int32)


def neighbours(cfg) -> np.ndarray | None:
    """The NBR nearest syllables by sound of each syllable of the analysis (row numbers in `load`'s
    table), or None when built before they were kept."""
    try:
        with np.load(path(cfg), allow_pickle=False) as z:
            return z["nbr"] if "nbr" in z else None
    except Exception:
        return None


def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence (bits, 0..1) of two count vectors."""
    p, q = p / max(p.sum(), 1e-12), q / max(q.sum(), 1e-12)
    m = (p + q) / 2
    kl = lambda a: float(np.sum(a[a > 0] * np.log2(a[a > 0] / m[a > 0])))
    return 0.5 * kl(p) + 0.5 * kl(q)


def merge_suggestions(t: pd.DataFrame, nbr: np.ndarray, min_n: int = 10, min_sound: float = 0.02,
                      min_context: float = 0.5, top: int = 12) -> list[dict]:
    """Pairs of types that may be one syllable split in two: they **sound alike** (of the NBR
    nearest syllables by sound of one type's syllables, the share that are of the other type; the
    larger of the two ways round) and sit in the **same places in the song** (1 - the Jensen-
    Shannon divergence of what follows them and of what precedes them, averaged; the two counted
    as one where they follow each other). `t` is `load`'s table (all rows, in order), `nbr` from
    `neighbours`. Best first (score = sound x context): [{a, b, na, nb, sound, context, score}]."""
    ty = t["type"].to_numpy()
    k = int(ty.max()) + 1 if (ty >= 0).any() else 0
    cnt = np.bincount(ty[ty >= 0], minlength=k) if k else np.zeros(0, int)
    if k < 2 or nbr is None or len(nbr) != len(t):
        return []
    # sound: neighbour shares, S[a, b] = share of a's syllables' neighbours that are b
    S = np.zeros((k, k))
    nt = ty[nbr]
    for a in range(k):
        rows = ty == a
        if rows.any():
            v = nt[rows].ravel()
            v = v[v >= 0]
            S[a] = np.bincount(v, minlength=k)[:k] / max(1, rows.sum() * nbr.shape[1])
    # context: next / previous symbol counts (types, k = unsorted, k + 1 = start or end of the bout)
    u = t.sort_values(["bout", "onset"], kind="stable")
    u = u[u["type"] != NOISE]
    b, y = u["bout"].to_numpy(), u["type"].to_numpy()
    y = np.where(y < 0, k, y)
    nxt, prv = np.zeros((k + 1, k + 2)), np.zeros((k + 1, k + 2))
    for i in range(len(y)):
        nx = y[i + 1] if i + 1 < len(y) and b[i + 1] == b[i] else k + 1
        pv = y[i - 1] if i > 0 and b[i - 1] == b[i] else k + 1
        nxt[y[i], nx] += 1
        prv[y[i], pv] += 1
    out = []
    for a in range(k):
        for c in range(a + 1, k):
            if cnt[a] < min_n or cnt[c] < min_n:
                continue
            sound = max(S[a, c], S[c, a])
            if sound < min_sound:
                continue

            def ctx(M):  # the two as one symbol: a -> c and c -> a count as "itself"
                ra, rc = M[a].copy(), M[c].copy()
                for r in (ra, rc):
                    r[a] += r[c]
                    r[c] = 0
                return 1 - _jsd(ra, rc)
            context = (ctx(nxt) + ctx(prv)) / 2
            if context < min_context:
                continue
            out.append({"a": a, "b": c, "na": int(cnt[a]), "nb": int(cnt[c]), "sound": round(float(sound), 3),
                        "context": round(float(context), 3), "score": round(float(sound * context), 4)})
    return sorted(out, key=lambda r: -r["score"])[:top]


# ------------------------------------------------------------------ cutting --
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _interp_matrix(n_in: int, n_out: int) -> np.ndarray:
    """(n_out x n_in) linear interpolation weights."""
    pos = np.linspace(0, n_in - 1, n_out)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n_in - 1)
    w = pos - lo
    m = np.zeros((n_out, n_in))
    m[np.arange(n_out), lo] += 1 - w
    m[np.arange(n_out), hi] += w
    return m


def _resize(a: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Linear resampling of a 2-D array to rows x cols."""
    return _interp_matrix(a.shape[0], rows) @ a @ _interp_matrix(a.shape[1], cols).T


def segment(x: np.ndarray, sr: int, band, sc: dict, onset: float, offset: float, t0: float) -> list[dict]:
    """Syllables of one bout. `x` holds the bout plus padding and starts at file time `t0`;
    syllables are kept when they overlap [onset, offset]. Returns dicts with times in the file,
    the normalised spectrogram patch and acoustic measures."""
    from scipy.signal import stft
    if len(x) < NFFT * 2:
        return []
    f, t, Z = stft(x, fs=sr, nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=False)
    lo, hi = band
    keep = (f >= lo) & (f <= min(hi, sr / 2))
    P = (np.abs(Z[keep]) ** 2).astype(np.float64) + 1e-20
    fb = f[keep]
    e_db = 10 * np.log10(P.sum(axis=0))
    floor = np.percentile(e_db, 10)
    mask = e_db > floor + float(sc["threshold_db"])
    dt_frame = HOP / sr
    min_gap = max(1, int(round(float(sc["min_gap_ms"]) / 1000 / dt_frame)))
    min_len = max(2, int(round(float(sc["min_syllable_ms"]) / 1000 / dt_frame)))
    for a, b in _runs(~mask):
        if 0 < a and b < mask.size and (b - a) < min_gap:
            mask[a:b] = True
    S_db = 10 * np.log10(P)
    noise = np.percentile(S_db, 20, axis=1, keepdims=True)  # per frequency: removes steady hum
    out = []
    for a, b in _runs(mask):
        if b - a < min_len or a == 0 or b == mask.size:  # cut off by the padding's edges: skip
            continue
        on, off = t0 + t[a] - HOP / sr / 2, t0 + t[b - 1] + HOP / sr / 2
        if off < onset or on > offset:
            continue
        seg = P[:, a:b]
        patch = np.clip((S_db[:, a:b] - noise) / 40.0, 0, 1)
        spec = seg.sum(axis=1)
        w = spec / spec.sum()
        wiener = np.mean(np.log(seg), axis=0) - np.log(np.mean(seg, axis=0))
        out.append({"onset": float(on), "offset": float(off), "dur": float(off - on),
                    "freq": float((w * fb).sum()), "peak": float(fb[int(np.argmax(spec))]),
                    "entropy": float(np.mean(wiener)), "patch": _resize(patch, NF, NT).astype(np.float32)})
    return out


def _bout_key(p: str, onset: float) -> str:
    return f"{p}|{float(onset):.3f}"


SYL_COLS = ("onset", "offset", "dur", "freq", "peak", "entropy")


def _load_cache(cfg) -> tuple[pd.DataFrame, np.ndarray, set]:
    """Bouts cut before (same settings): (syllables with their bout 'key', uint8 patches, keys of
    every bout cut, with or without syllables)."""
    p = cfg.output_dir / "models" / CACHE
    empty = pd.DataFrame(columns=["key", *SYL_COLS]), np.zeros((0, NF, NT), np.uint8), set()
    if not p.exists():
        return empty
    try:
        with np.load(p, allow_pickle=False) as z:
            if str(z["sig"]) != _signature(cfg):
                return empty
            t = pd.DataFrame({"key": z["key"].astype(str), **{c: z[c] for c in SYL_COLS}})
            return t, z["patch"], set(z["done"].astype(str))
    except Exception:
        return empty


def _save_cache(cfg, t: pd.DataFrame, patches: np.ndarray, done_keys: list[str]):
    """Keeps the bouts of this build; `done_keys` includes bouts without syllables (so they are
    not read again)."""
    p = cfg.output_dir / "models" / CACHE
    from chirpwatcher import guard
    guard.refuse(p, cfg)
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, sig=_signature(cfg), key=t["key"].to_numpy(str), patch=patches,
                        done=np.array(done_keys, str), **{c: t[c].to_numpy(np.float64) for c in SYL_COLS})
    os.replace(tmp, p)


def build(cfg, store, progress=print, bouts: pd.DataFrame | None = None) -> dict | None:
    """Cut the sampled bouts into syllables (reusing bouts cut before), place them in 2-D and
    find syllable types; saves NAME."""
    from chirpwatcher import audio
    sc = cfg["development"]["syllables"]
    band = cfg["tier1"]["band_hz"]
    t_start = time.time()
    allb = _song_bouts(cfg, store, bouts)
    b = pick_bouts(cfg, store, bouts)
    if b.empty:
        progress("[syllables] no song bouts yet")
        return None
    b = b.assign(key=[_bout_key(p, o) for p, o in zip(b["path"], b["onset"])])
    ct, cpatch, done_before = _load_cache(cfg)
    todo = b[~b["key"].isin(done_before)]
    progress(f"[syllables] {len(b)} bouts from {b['day'].nunique()} days; cutting {len(todo)} new ones")
    rows, patches, n = [], [], 0
    for p, g in todo.groupby("path", sort=False):
        try:
            x, sr = audio.load_mono(p, cfg["perch"].get("channel", "mean"))
        except Exception as err:
            progress(f"[syllables] skipped {p}: {type(err).__name__}: {err}")
            continue
        for r in g.itertuples():
            a = max(0.0, float(r.onset) - PAD)
            z = min(len(x) / sr, float(r.offset) + PAD)
            for s in segment(x[int(a * sr):int(z * sr)], sr, band, sc, float(r.onset), float(r.offset), a):
                patches.append(np.round(255 * s.pop("patch")).astype(np.uint8))
                s["key"] = r.key
                rows.append(s)
            done_before.add(r.key)
        n += len(g)
        if n % 100 < len(g):
            progress(f"[syllables] {n}/{len(todo)} bouts cut, {len(rows):,} syllables")
    new = pd.DataFrame(rows, columns=["key", *SYL_COLS])
    keep = set(b["key"])
    old_rows = ct["key"].isin(keep).to_numpy()
    t = pd.concat([ct[old_rows], new], ignore_index=True).astype({c: np.float64 for c in SYL_COLS})
    P8 = np.concatenate([cpatch[old_rows], np.stack(patches) if patches else np.zeros((0, NF, NT), np.uint8)])
    cfg.output_dir.joinpath("models").mkdir(parents=True, exist_ok=True)
    _save_cache(cfg, t, P8, sorted(done_before & keep))

    info = {"built": dt.datetime.now().isoformat(timespec="seconds"), "sig": _signature(cfg),
            "all_bouts": int(len(allb)), "last_day": str(max(allb["day"])), "bouts": int(len(b)),
            "days": int(b["day"].nunique()), "syllables": int(len(t)), "band_hz": list(band),
            "params": {k: sc[k] for k in PARAMS}}
    p = path(cfg)
    tmp = p.with_suffix(".tmp.npz")
    if len(t) < MIN_SYLLABLES:
        progress(f"[syllables] only {len(t)} syllables found; need at least {MIN_SYLLABLES}")
        info.update(types=0, seconds=round(time.time() - t_start, 1))
        np.savez_compressed(tmp, meta=json.dumps(info))  # remembered, so it is not retried until the data grows
        os.replace(tmp, p)
        return None
    bk = b.set_index("key")
    t = t.join(bk[["path", "day", "time", "onset", "offset"]].rename(
        columns={"onset": "bout_on", "offset": "bout_off", "time": "bout_time"}), on="key")
    t["bout"] = t["key"].map({k: i for i, k in enumerate(b["key"])}).astype(np.int32)
    order = np.lexsort((t["onset"].to_numpy(), t["bout"].to_numpy()))  # bouts in time, syllables in order
    t, P8 = t.iloc[order].reset_index(drop=True), P8[order]
    X = P8.astype(np.float32) / 255
    # the user's corrections: reference examples, featured together with the sample
    ref, corr = load_reference(cfg), read_corrections(cfg)
    nr = len(ref["label"]) if ref is not None else 0
    Xa = np.concatenate([X, ref["patch"].astype(np.float32) / 255]) if nr else X
    da = np.concatenate([t["dur"].to_numpy(), ref["dur"]]) if nr else t["dur"].to_numpy()
    Fa = _features(Xa, da)
    F, Fr = Fa[:len(X)], Fa[len(X):]
    if corr is not None and str(corr.get("saved", "")) != (ref["absorbed"] if ref else None):
        ref, Fr = _absorb(corr, t, P8, F, ref, Fr)
        _save_reference(cfg, ref)
        progress(f"[syllables] took in the corrections saved {corr.get('saved', '?')}: "
                 f"{len(ref['label']):,} reference examples, {len(set(ref['label'].tolist()))} labels")
    xy, cl = _types(X, t["dur"].to_numpy(), F)
    cluster = cl.copy()  # the map's own clusters, kept for the review of what the labels don't cover
    names, slots, how = None, None, np.zeros(len(t), np.int8)
    refd = np.full(len(t), np.nan, np.float32)
    if ref is not None and len(ref["label"]):
        follow = bool(sc.get("follow_song", True))
        cl, how, names, slots, refd = _assign(t, F, ref, Fr, cl, max(15, len(t) // 100), follow)
        info.update(names=names, colours=slots, follow=follow,
                    assigned={str(h): int((how == h).sum()) for h in range(1, 6)})
    info["reference"] = _ref_stamp(ref)
    kk = len(names) if names is not None else int(cl.max()) + 1
    mean = np.stack([X[cl == c].mean(axis=0) if (cl == c).any() else np.zeros((NF, NT), np.float32)
                     for c in range(kk)]) if kk > 0 else np.zeros((0, NF, NT), np.float32)
    times = [(bt + pd.Timedelta(seconds=float(o) - float(bo))).isoformat()
             for bt, o, bo in zip(t["bout_time"], t["onset"], t["bout_on"])]
    info.update(types=int(kk), seconds=round(time.time() - t_start, 1))
    from chirpwatcher import guard
    guard.refuse(tmp, cfg)
    np.savez_compressed(tmp, path=t["path"].to_numpy(str), day=t["day"].astype(str).to_numpy(str),
                        time=np.array(times, str), bout=t["bout"].to_numpy(np.int32),
                        onset=t["onset"].to_numpy(np.float64), offset=t["offset"].to_numpy(np.float64),
                        bout_on=t["bout_on"].to_numpy(np.float64), bout_off=t["bout_off"].to_numpy(np.float64),
                        dur=t["dur"].to_numpy(np.float32), freq=t["freq"].to_numpy(np.float32),
                        peak=t["peak"].to_numpy(np.float32), entropy=t["entropy"].to_numpy(np.float32),
                        x=xy[:, 0].astype(np.float32), y=xy[:, 1].astype(np.float32), type=cl.astype(np.int32),
                        how=how.astype(np.int8), cluster=cluster.astype(np.int32), refd=refd.astype(np.float32),
                        nbr=_neighbours(F), mean_patch=mean.astype(np.float32), meta=json.dumps(info))
    os.replace(tmp, p)
    progress(f"[syllables] {len(t):,} syllables from {len(b)} bouts, {info['types']} types, "
             f"in {info['seconds']:.0f}s -> {p}")
    return info


def _features(X: np.ndarray, dur: np.ndarray) -> np.ndarray:
    """Each syllable's features: the patch's main components (PCA) plus its log duration, weighed
    like a strong component. The reference examples are passed in with the sample, so both share
    the same features."""
    from sklearn.decomposition import PCA
    flat = X.reshape(len(X), -1)
    k = int(min(20, len(X) - 1, flat.shape[1]))
    pcs = PCA(n_components=k, random_state=0).fit_transform(flat - flat.mean(axis=0))
    ld = np.log(np.maximum(dur, 1e-3))
    ld = (ld - ld.mean()) / (ld.std() or 1.0) * pcs[:, 0].std() * 1.5  # duration weighs like a strong component
    return np.column_stack([pcs, ld])


def _types(X: np.ndarray, dur: np.ndarray, F: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """2-D placement (UMAP) and clusters (HDBSCAN) from the features."""
    import warnings

    from chirpwatcher.embedmap import _umap_class, clusters
    if F is None:
        F = _features(X, dur)
    with warnings.catch_warnings():  # umap's notes on its future defaults and on random_state
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", UserWarning)
        xy = _umap_class()(n_neighbors=15, min_dist=0.05, random_state=0).fit_transform(F)
    return xy, clusters(xy)


def load(cfg) -> tuple[pd.DataFrame, np.ndarray, dict] | None:
    """(syllables table in bout and time order, mean patch per type, meta), or None when not built."""
    p = path(cfg)
    if not p.exists():
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            if "type" not in z:
                return None
            cols = ("path", "day", "time", "bout", "onset", "offset", "bout_on", "bout_off", "dur", "freq", "peak",
                    "entropy", "x", "y", "type", "how", "cluster", "refd")
            t = pd.DataFrame({c: z[c] for c in cols if c in z})
            mean = z["mean_patch"]
            info = json.loads(str(z["meta"]))
    except Exception:
        return None
    if "bout_on" not in t:  # built by 0.5.0
        t["bout_on"], t["bout_off"] = t["onset"], t["offset"]
    t["path"] = t["path"].astype(str)
    t["time"] = pd.to_datetime(t["time"].astype(str), format="ISO8601", errors="coerce")
    t["day"] = pd.to_datetime(t["day"].astype(str)).dt.date
    if "how" not in t:
        t["how"] = 0
    if "cluster" not in t:
        t["cluster"] = -1
    if "refd" not in t:
        t["refd"] = np.nan
    global _NAMES, _COLOURS
    names, slots = info.get("names"), info.get("colours")
    t, mean, perm = song_letters(t, mean, with_order=True)
    if names:  # corrected: names stay as saved, only the numbering follows the song
        _NAMES = [names[o] for o in perm]
        _COLOURS = [int(slots[o]) for o in perm] if slots else None
    else:
        _NAMES, _COLOURS = None, None
    return t, mean, info


def patch_png(patch: np.ndarray, width: int, height: int = 64) -> str:
    """The average spectrogram of a type as a data: URI (greyscale, low frequencies at the bottom)."""
    import base64
    import io

    from PIL import Image
    img = (255 * (1 - np.clip(patch, 0, 1) ** 0.8)[::-1]).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img, "L").resize((max(8, width), height), Image.BILINEAR).save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ------------------------------------------------------------------- syntax --
def sequences(t: pd.DataFrame) -> pd.DataFrame:
    """One row per bout: its day and its syllable types in order (-1 = unsorted)."""
    g = t.sort_values(["bout", "onset"]).groupby("bout", sort=True)
    return pd.DataFrame({"day": g["day"].first(), "seq": g["type"].agg(list)}).reset_index()


def transition_counts(seqs, k: int) -> np.ndarray:
    """(k+1) x (k+1) counts: row i = from type i, row k = bout start; column j = to type j,
    column k = bout end. Transitions to or from an unsorted syllable are left out."""
    c = np.zeros((k + 1, k + 1))
    for s in seqs:
        s = [int(v) for v in s]
        if not s:
            continue
        if s[0] >= 0:
            c[k, s[0]] += 1
        if s[-1] >= 0:
            c[s[-1], k] += 1
        for a, b in zip(s[:-1], s[1:]):
            if a >= 0 and b >= 0:
                c[a, b] += 1
    return c


def syntax_stats(c: np.ndarray) -> dict:
    """Of a transition-count matrix (start row and end column included): `entropy`, the bits of
    uncertainty about the next syllable (0 = always the same order); `consistency`, the share of
    transitions that are each syllable's most common one; `linearity`, syllable types per
    transition type (1 = a fixed sequence)."""
    rows = c[:-1]  # from syllables (not from the start)
    n = rows.sum(axis=1)
    used = n > 0
    if not used.any():
        return {"entropy": np.nan, "consistency": np.nan, "linearity": np.nan, "transitions": 0}
    P = rows[used] / n[used, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(P > 0, P * np.log2(P), 0), axis=1)
    w = n[used] / n[used].sum()
    return {"entropy": float((w * h).sum()), "consistency": float(rows[used].max(axis=1).sum() / n[used].sum()),
            "linearity": float(used.sum() / max(1, int((rows[used] > 0).sum()))), "transitions": int(n.sum())}


def type_syntax(c: np.ndarray) -> pd.DataFrame:
    """Per syllable type, from a transition-count matrix: how many times it occurs, its usual next
    and previous syllable (type, k = end / start) with their shares, and the entropy (bits) of the
    next and of the previous syllable. High next entropy = a branch point (the song goes on in
    several ways); high previous entropy = a meeting point (reached from several syllables)."""
    k = c.shape[0] - 1

    def ent(v, n):
        if n <= 0:
            return np.nan
        p = v[v > 0] / n
        return float(-(p * np.log2(p)).sum())
    rows = []
    for j in range(k):
        nx, pv = c[j], c[:, j]
        n_n, n_p = nx.sum(), pv.sum()
        if n_n + n_p == 0:
            continue
        rows.append({"type": j, "n": int(max(n_n, n_p)),
                     "next": int(nx.argmax()) if n_n else -1, "next_share": float(nx.max() / n_n) if n_n else np.nan,
                     "prev": int(pv.argmax()) if n_p else -1, "prev_share": float(pv.max() / n_p) if n_p else np.nan,
                     "entropy_next": ent(nx, n_n), "entropy_prev": ent(pv, n_p)})
    return pd.DataFrame(rows)


def graph_layout(c: np.ndarray, order: list[int], iters: int = 400) -> np.ndarray:
    """Positions (k + 2) x 2 in [0, 1] for a transition graph: the k types, then start (k) and end
    (k + 1). Left to right in song `order` (start at 0, end at 1, the types evenly between), so
    the song reads left to right; up and down by a force layout (strongly linked syllables close,
    all others pushed apart), with start and end level with what they link to. Deterministic."""
    k = c.shape[0] - 1
    n = k + 2
    W = np.zeros((n, n))
    rs, cs = c.sum(axis=1, keepdims=True), c.sum(axis=0, keepdims=True)
    P = c / np.maximum(rs, 1) + c / np.maximum(cs, 1)  # P(next) + P(previous)
    idx = list(range(k)) + [k]                         # rows: types, start
    for a, i in enumerate(idx):
        for j in range(k + 1):
            u, v = i, (j if j < k else k + 1)          # column k = end node
            if u != v:
                W[u, v] += P[a if i < k else k, j]
    W = W + W.T
    seq = [t for t in order if t < k] + [t for t in range(k) if t not in order]
    x = np.zeros(n)
    x[seq] = (np.arange(len(seq)) + 1) / (len(seq) + 1)
    x[k], x[k + 1] = 0.0, 1.0
    X = x * 1.85                                       # the drawing is about 1.85 times wider than high
    y = np.zeros(n)
    y[seq] = 0.3 * np.sin(np.arange(len(seq)) * 2.4)   # a deterministic spread to start from
    kk = 1.0 / np.sqrt(n)
    step = 0.1
    for _ in range(iters):
        dx, dy = X[:, None] - X[None, :], y[:, None] - y[None, :]
        dist = np.maximum(np.hypot(dx, dy), 1e-3)
        f = kk * kk / dist ** 2 * dy - W * dist / kk * dy * 0.5
        f[np.arange(n), np.arange(n)] = 0
        disp = f.sum(axis=1)
        y[:k] += np.clip(disp[:k], -step, step)
        y -= y[:k].mean()
        for e in (k, k + 1):                           # start and end: level with what they link to
            w = W[e, :k]
            y[e] = float((w * y[:k]).sum() / w.sum()) if w.sum() > 0 else 0.0
        step = max(0.001, step * 0.985)
    lo, hi = y.min(), y.max()
    y = (y - lo) / (hi - lo) if hi - lo > 1e-9 else np.full(n, 0.5)
    return np.column_stack([x, y])


def representatives(t: pd.DataFrame, n: int = 8) -> dict[int, list[int]]:
    """For each type, up to `n` of its syllables (row positions in `t`), the most typical first:
    those nearest the middle of the type's island on the map, among the ones whose length is
    near the type's usual length (within a quarter)."""
    out = {}
    for c, g in t[t["type"] >= 0].groupby("type"):
        mx, my, md = g["x"].median(), g["y"].median(), g["dur"].median()
        near = g[(g["dur"] - md).abs() <= 0.25 * md]
        g = near if len(near) >= min(n, len(g)) else g
        d = pd.Series(np.hypot(g["x"] - mx, g["y"] - my), index=g.index)
        out[int(c)] = [int(t.index.get_loc(i)) for i in d.sort_values(kind="stable").index[:n]]
    return out


def transition_gaps(t: pd.DataFrame, k: int, min_n: int = 3) -> tuple[np.ndarray, float]:
    """The usual silence (median, seconds) between a syllable of type a and the next one of type b
    in the same bout: a k x k matrix (NaN where seen fewer than `min_n` times), and the median of all."""
    u = t.sort_values(["bout", "onset"])
    same = u["bout"].to_numpy()[1:] == u["bout"].to_numpy()[:-1]
    a, b = u["type"].to_numpy()[:-1][same], u["type"].to_numpy()[1:][same]
    gap = (u["onset"].to_numpy()[1:] - u["offset"].to_numpy()[:-1])[same]
    ok = (a >= 0) & (b >= 0) & (gap >= 0)
    G = np.full((k, k), np.nan)
    if not ok.any():
        return G, 0.03
    df = pd.DataFrame({"a": a[ok], "b": b[ok], "g": gap[ok]})
    for (i, j), g in df.groupby(["a", "b"])["g"]:
        if len(g) >= min_n and i < k and j < k:
            G[int(i), int(j)] = float(g.median())
    return G, float(df["g"].median())


def syntax_distance(c1: np.ndarray, c2: np.ndarray, min_n: int = 5) -> float:
    """How differently two transition matrices continue each syllable: the Jensen-Shannon
    divergence (bits, 0 = same, 1 = nothing in common) of each row, weighted by how often the
    row's syllable occurs; rows with fewer than `min_n` transitions in either are left out."""
    n1, n2 = c1.sum(axis=1), c2.sum(axis=1)
    ok = (n1 >= min_n) & (n2 >= min_n)
    if not ok.any():
        return float("nan")
    p, q = c1[ok] / n1[ok, None], c2[ok] / n2[ok, None]
    m = (p + q) / 2

    def kl(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.nansum(np.where(a > 0, a * np.log2(a / b), 0), axis=1)
    js = (kl(p, m) + kl(q, m)) / 2
    w = n1[ok] + n2[ok]
    return float((w * js).sum() / w.sum())


def position_order(t: pd.DataFrame, window: int = 4) -> list[int]:
    """Syllable types in song order, so a fixed song reads left to right (a diagonal in the
    transition matrix): first by where each type usually first appears in a bout (median syllable
    number, over the bouts that have it), then tidied by moving single types up to `window` places
    to wherever fewer transitions go backwards. A repeated motif thus starts where the bird starts
    it, not at its weakest link."""
    u = t[t["type"] >= 0]
    if u.empty:
        return []
    a = t.sort_values(["bout", "onset"])
    i = a.groupby("bout").cumcount().rename("i")
    first = a.assign(i=i)[a["type"] >= 0].groupby(["bout", "type"])["i"].min().groupby("type").median()
    order = [int(x) for x in first.sort_values(kind="stable").index]
    kk = int(t["type"].max()) + 1
    c = transition_counts(sequences(t)["seq"], kk)
    return _fewer_backward(order, c[:kk, :kk], window)


def _fewer_backward(order: list[int], c: np.ndarray, window: int, passes: int = 50) -> list[int]:
    """`order` improved by moving one type at a time (to at most `window` places from where it
    started) to wherever the fewest transitions (counted) go backwards, until no move helps.
    Repeats do not count. Deterministic."""
    T = c.astype(float).copy()
    np.fill_diagonal(T, 0)
    cost = lambda o: float(np.tril(T[np.ix_(o, o)], -1).sum())  # row later than column = backwards
    home = {x: i for i, x in enumerate(order)}
    o, best = list(order), cost(order)
    for _ in range(passes):
        better = False
        for x in list(o):
            rest = [y for y in o if y != x]
            for i in range(max(0, home[x] - window), min(len(o), home[x] + window + 1)):
                cand = rest[:i] + [x] + rest[i:]
                v = cost(cand)
                if v < best - 1e-9:
                    o, best, better = cand, v, True
                    break
        if not better:
            break
    return o


def song_letters(t: pd.DataFrame, mean: np.ndarray | None = None, with_order: bool = False):
    """Types renumbered in song order (0 = A = usually first; unsorted and noise stay as they are),
    and the mean patches to match. Renumbering an already ordered table changes nothing. With
    `with_order`, also the old number of each new one."""
    k = max(int(t["type"].max()) + 1, len(mean) if mean is not None else 0) if len(t) else 0
    if not (t["type"] >= 0).any():
        return (t, mean, list(range(k))) if with_order else (t, mean)
    order = position_order(t[t["type"] != NOISE])
    old = order + [c for c in range(k) if c not in order]
    lut = np.arange(k, dtype=np.int32)
    lut[old] = np.arange(k)
    ty = t["type"].to_numpy()
    t = t.assign(type=np.where(ty >= 0, lut[np.clip(ty, 0, None)], ty))
    if mean is not None and len(mean) == k:
        mean = mean[old]
    return (t, mean, old) if with_order else (t, mean)


def day_syntax(t: pd.DataFrame, target_days: int = 3) -> tuple[pd.DataFrame, dict]:
    """Per day: entropy, consistency, linearity, change from the day before and difference from
    the last `target_days` days, of the next syllable and (the `_prev` columns) of the previous one.
    Also returns the per-day transition counts {day: matrix}."""
    k = int(t["type"].max()) + 1 if (t["type"] >= 0).any() else 0
    sq = sequences(t)
    per = {d: transition_counts(g["seq"], k) for d, g in sq.groupby("day")}
    days = sorted(per)
    last = sum((per[d] for d in days[-target_days:]), np.zeros((k + 1, k + 1)))
    rows, prev = [], None
    for d in days:
        st = syntax_stats(per[d])
        g = sq[sq["day"] == d]
        sp = syntax_stats(per[d].T)
        rows.append({"day": d, "bouts": len(g), "syllables_per_bout": float(g["seq"].map(len).mean()), **st,
                     "change": syntax_distance(per[d], prev) if prev is not None else np.nan,
                     "from_last": syntax_distance(per[d], last),
                     "entropy_prev": sp["entropy"], "consistency_prev": sp["consistency"],
                     "change_prev": syntax_distance(per[d].T, prev.T) if prev is not None else np.nan,
                     "from_last_prev": syntax_distance(per[d].T, last.T)})
        prev = per[d]
    return pd.DataFrame(rows), per


def ngrams(seqs, n: int) -> Counter:
    """Counts of runs of n sorted syllables (runs across an unsorted one are left out)."""
    out = Counter()
    for s in seqs:
        for i in range(len(s) - n + 1):
            w = tuple(int(v) for v in s[i:i + n])
            if min(w) >= 0:
                out[w] += 1
    return out
