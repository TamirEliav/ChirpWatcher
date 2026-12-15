"""How much a bird usually sings by each time of day, and how unusual today is: a p-value.

The second way to judge "little song", next to the old one (song so far against a percentage of
the median of the 7 days before at the same time of day, station_report.song_so_far). Both are
computed and shown; alerts.low_song_method picks which one raises the low_song alert.

The model
---------
Song comes in bouts. Today's song by time t, S(t), is modelled as a compound process:
independent song *events* (clusters of bouts) arrive at a rate that follows the bird's usual
time-of-day profile, scaled by a day-level gain g (some days the bird just sings more), and each
event brings a gamma-distributed amount of song. Then

    E[S(t)]   = M(t)                       the usual curve
    Var[S(t)] = a * Q(t) + phi * M(t)^2

where Q(t) is the usual sum of squared bout durations by t (the variance of a Poisson stream of
bouts), a >= 1 says how clustered the bouts are, and phi is the day-to-day variance of the gain.
Early in the day the first term dominates (few events: a wide band, relative to the expected
amount); later the second (the band narrows to the day-to-day spread). The p-value of today is
P(S(t) <= song so far), from the exact compound distribution: a negative-binomial number of events
(Poisson with a gamma-distributed gain), each a gamma amount of song.

Learning it, recursively and day by day
---------------------------------------
* M(t), the usual bout count L(t) and Q(t) are exponentially weighted means over complete past
  days, weighted by calendar age (half-life alerts.song_half_life_days): no fixed window, a gap
  in the recordings ages the old days.
* The spread is learned from one-day-ahead errors (each day against the model of the day
  before), also exponentially weighted; a and phi are a least-squares fit of their squared
  coefficient of variation against Q/M^2 over the singing part of the day. Until a few days are
  known, phi is pulled toward a wide prior (0.5) that fades like the data.
* The spread is learned as relative error (a share of the expected song), so it stays right when
  the level changes, and the model needs about 3 recent days (faded weights add up to 2.5): after
  a long gap in the recordings it learns afresh.
* Robust: a day the model itself finds unusually low (below a 2.5-SD tail) does not widen the
  band, as unusually low days are what is tested for, and one odd high day counts as at most a
  2.5-SD day.
* Adaptive (alerts.song_adapt): after two surprising days in a row the same way (beyond 2 SD),
  the old days are mostly forgotten, so a lasting change is learned in days, not weeks. "up"
  (the default) does this only for more song: a lasting drop keeps being reported until it has
  aged out over the half-life, rather than being learned as normal in two days.
* Complete days only: a past day is learned when its recordings cover the bird's singing hours
  (from where 5% to where 95% of its bouts usually fall, give or take 30 min), so a recording
  that stopped at noon is not learned as a quiet day.
* Today is only judged from when the usual day has reached 10% of its song: around dawn a slow
  start is common and says little (a later lights-on would look like a crisis). On the test
  station, judging from 5% added two early-morning alerts on days that ended normal, and found
  no drop that 10% missed.
"""
from __future__ import annotations

import datetime as dt
import math
import sqlite3
import threading

import numpy as np

STEP = 300.0
GRID = np.arange(0, 86400 + 1, STEP)        # seconds since the day start, every 5 min
BAND_STEP = 6                               # the band is drawn every 30 min
HISTORY_DAYS = 60                           # learned from at most this many days back
CAP = 2.5                                   # robust weights: a day counts as at most a 2.5-SD day
FAST = 0.25                                 # adapting: the old days keep this weight
PHI0, PRIOR_DAYS = 0.5, 3.0                 # wide prior on the day-to-day spread
FIT_FROM = 0.05                             # the spread is fitted from where the usual day has 5% of its song
JUDGE_FROM = 0.10                           # today is judged once the usual day has reached 10% of its song
                                            # (alerts.song_judge_from_percent)
READY_WEIGHT = 2.5                          # judged once about 3 recent days are learned


def day_curves(end_sec, dur):
    """Cumulative song seconds, bout count and sum of squared bout durations on GRID
    (end_sec: seconds since the day start at each bout's end)."""
    e = np.asarray(end_sec, float)
    d = np.asarray(dur, float)
    o = np.argsort(e)
    e, d = e[o], d[o]
    idx = np.searchsorted(e, GRID, side="right")
    cs = np.concatenate([[0.0], np.cumsum(d)])
    cq = np.concatenate([[0.0], np.cumsum(d * d)])
    return cs[idx], idx.astype(float), cq[idx]


# --------------------------------------------------------- the distribution --
def _parts(M, L, Q, a, phi):
    lam = L / a                                       # independent song events expected
    me = M / lam                                      # song per event
    r2 = Q * L / (M * M)                              # E[d^2] / E[d]^2 of a bout
    kappa = 1.0 / max(r2 - 1.0, 1e-3)                 # gamma shape of an event's song
    return lam, me, kappa


def _terms(M, L, Q, a, phi):
    """The number of song events, negative binomial (mean L/a, size 1/phi): its values that matter and
    their probabilities; and the gamma (mean, shape) of one event's song."""
    from scipy import special as sp
    lam, me, kappa = _parts(M, L, Q, a, phi)
    r = 1.0 / phi
    p = r / (r + lam)
    sd = np.sqrt(lam + lam * lam / r)
    n = np.arange(0, int(lam + 14 * sd + 30) + 1, dtype=float)
    pn = np.exp(sp.gammaln(n + r) - sp.gammaln(r) - sp.gammaln(n + 1) + r * np.log(p) + n * np.log1p(-p))
    keep = pn > 1e-15
    keep[0] = True
    return n[keep], pn[keep], me, kappa


def _cdf_of(terms, s: float) -> float:
    from scipy import special as sp
    n, pn, me, kappa = terms
    if s < 0:
        return 0.0
    c = np.ones(len(n))
    nz = n > 0
    c[nz] = sp.gammainc(n[nz] * kappa, s * kappa / me)   # the song of n events: gamma(n*kappa)
    return float(min(1.0, max(0.0, np.sum(pn * c))))


def compound_cdf(s: float, M: float, L: float, Q: float, a: float, phi: float) -> float:
    """P(S <= s) when S has mean M, bout count L, squared-duration sum Q, clustering a, day spread phi."""
    if M <= 0 or L <= 0:
        return 1.0
    return _cdf_of(_terms(M, L, Q, a, phi), s)


def compound_ppf(q: float, M, L, Q, a, phi) -> float:
    """The song amount s with P(S <= s) = q (to 0.1% of M)."""
    from scipy import optimize
    if M <= 0 or L <= 0:
        return 0.0
    t = _terms(M, L, Q, a, phi)
    if _cdf_of(t, 0.0) >= q:
        return 0.0
    hi = 2 * M + 10
    while _cdf_of(t, hi) < q:
        hi *= 2
    return float(optimize.brentq(lambda v: _cdf_of(t, v) - q, 0.0, hi, xtol=1e-3 * max(M, 1.0), rtol=1e-6))


# ----------------------------------------------------------------- the model --
class SongModel:
    def __init__(self, half_life_days: float = 7.0, adapt: str = "up"):
        self.lam = 0.5 ** (1.0 / max(float(half_life_days), 0.5))
        self.adapt = str(adapt or "off")
        self.W = self.W2 = self.Wv = 0.0
        self.Wp = PRIOR_DAYS
        self.A = {k: np.zeros(len(GRID)) for k in "SNQ"}
        self.Av = np.zeros(len(GRID))
        self.last_day: int | None = None
        self.n = 0
        self.prev_z = 0.0
        self.a, self.phi = 1.0, PHI0
        self.log: list[dict] = []   # per learned day: what the model said of it (for reports)

    def recent(self) -> int:
        """Complete days learned in the last 2 weeks (said when the model is not ready)."""
        if self.last_day is None:
            return 0
        return sum(1 for x in self.log if self.last_day - x["ord"] < 14)

    def mean(self) -> dict | None:
        return {k: v / self.W for k, v in self.A.items()} if self.W > 0 else None

    def at(self, t_sec: float) -> tuple[float, float, float]:
        """M, L, Q at t_sec since the day start (interpolated)."""
        m = self.mean()
        return tuple(float(np.interp(t_sec, GRID, m[k])) for k in "SNQ")

    def cdf_at(self, t_sec: float, s: float) -> float:
        M, L, Q = self.at(t_sec)
        return compound_cdf(s, M, L, Q, self.a, self.phi)

    def judged_at(self, t_sec: float, judge_from: float = JUDGE_FROM) -> bool:
        """From when today is judged: once the usual day has reached `judge_from` of its song."""
        m = self.mean()
        return bool(m is not None and m["S"][-1] > 0 and np.interp(t_sec, GRID, m["S"]) >= judge_from * m["S"][-1])

    def judge_start(self, judge_from: float = JUDGE_FROM) -> float | None:
        """The time of day (s) from which today is judged."""
        m = self.mean()
        if m is None or m["S"][-1] <= 0:
            return None
        return float(GRID[int(np.argmax(m["S"] >= judge_from * m["S"][-1]))])

    def z_day(self, total: float) -> float:
        """How unusual a whole day was, as a z from the model's own tail probability (song is
        skewed: a normal z would call a twentieth of the usual song only -2)."""
        from scipy import stats
        p = self.cdf_at(86400.0, total)
        return float(stats.norm.ppf(min(max(p, 1e-12), 1 - 1e-12)))

    def _decay(self, day: int):
        if self.last_day is not None:
            f = self.lam ** max(0, day - self.last_day)
            self.W *= f
            self.W2 *= f * f
            self.Wv *= f
            self.Wp *= f
            for k in self.A:
                self.A[k] *= f
            self.Av *= f

    def update(self, day: int, S, N, Q, label=None):
        """Learn a complete day (`day`: its ordinal)."""
        self._decay(day)
        entry = {"day": label, "ord": int(day), "total": float(S[-1])}
        if self.W > 0:
            m = self.mean()
            entry.update(expected=float(m["S"][-1]))
            # relative error: the spread is learned as a share of the expected song, so it stays right
            # when the level changes (or after a gap, when the old days have faded)
            rel2 = np.where(m["S"] > 0, (S - m["S"]) ** 2 / np.maximum(m["S"], 1e-9) ** 2, 0.0)
            z = self.z_day(float(S[-1]))
            entry["z"] = z
            w = 1.0
            if self.ready() and z < -CAP:     # unusually low: what is tested for, it must not widen the band
                w = 0.0
            elif self.ready() and z > CAP:    # an odd high day counts as a CAP-SD day
                w = (CAP / z) ** 2
            if (self.adapt in ("up", "both") and z > 2 and self.prev_z > 2) or \
                    (self.adapt == "both" and z < -2 and self.prev_z < -2):
                self.W *= FAST                # a lasting change: forget the old days faster
                self.W2 *= FAST * FAST
                for k in self.A:
                    self.A[k] *= FAST
                entry["adapted"] = True
            self.prev_z = z
            self.Wv += w
            self.Av += w * rel2
            entry["weight"] = w
        self.W += 1.0
        self.W2 += 1.0
        self.A["S"] += S
        self.A["N"] += N
        self.A["Q"] += Q
        self.last_day = day
        self.n += 1
        self._fit()
        entry.update(a=self.a, phi=self.phi)
        self.log.append(entry)

    def _fit(self):
        if self.Wv <= 0:
            return
        m = self.mean()
        M, Q, N = m["S"], m["Q"], m["N"]
        tot = M[-1]
        if tot <= 0:
            return
        # the singing part of the day: 5% to 99% of the usual day (not the plateau after it)
        ok = (M >= FIT_FROM * tot) & np.concatenate([[True], M[:-1] < 0.99 * tot]) & (N >= 5)
        if ok.sum() < 3:
            return
        y = (self.Av / self.Wv)[ok]             # squared CV of the one-day-ahead error
        x = Q[ok] / M[ok] ** 2                  # squared CV of a Poisson stream of these bouts
        a, phi = (float(c) for c in np.linalg.lstsq(np.stack([x, np.ones(len(x))], 1), y, rcond=None)[0])
        if phi < 0.005:                         # all of the spread is clustering
            phi = 0.005
            a = float(np.sum(x * (y - phi)) / np.sum(x * x))
        if a < 1.0:                             # no less spread than independent bouts
            a = 1.0
            phi = max(float(np.mean(y - x)), 0.005)
        self.a = a
        self.phi = (self.Wp * PHI0 + self.Wv * phi) / (self.Wp + self.Wv)

    def ready(self) -> bool:
        """At least about 3 recent days learned (weights fade: after a long gap it learns afresh)."""
        m = self.mean()
        return self.W >= READY_WEIGHT and m is not None and m["S"][-1] > 0

    def band(self, step: int = BAND_STEP, alert_p: float | None = None) -> dict:
        """The usual curve and its 5-95% band (minutes), every `step` grid points; with `alert_p`, also
        "alert": the song so far at which p = alert_p (less raises the alert, once judged)."""
        idx = list(range(0, len(GRID), step))
        m = self.mean()
        lo, hi, al = [], [], []
        for i in idx:
            M, L, Q = m["S"][i], m["N"][i], m["Q"][i]
            lo.append(compound_ppf(0.05, M, L, Q, self.a, self.phi) / 60)
            hi.append(compound_ppf(0.95, M, L, Q, self.a, self.phi) / 60)
            if alert_p:
                al.append(compound_ppf(alert_p, M, L, Q, self.a, self.phi) / 60)
        out = {"grid_min": [float(GRID[i] / 60) for i in idx],
               "mean": [round(float(m["S"][i] / 60), 2) for i in idx],
               "lo": [round(v, 2) for v in lo], "hi": [round(v, 2) for v in hi]}
        if alert_p:
            out["alert"] = [round(v, 2) for v in al]
        return out


# ---------------------------------------------------------- from a database --
def _bouts(con, start: dt.datetime) -> list[tuple[str, float, float]]:
    try:
        return con.execute("SELECT f.rec_time, b.onset, b.offset FROM bouts b JOIN files f ON f.path = b.path "
                           "WHERE f.is_song = 1 AND f.rec_time >= ?", (start.isoformat(sep=" "),)).fetchall()
    except sqlite3.Error:
        return []


def days_from_db(con, shift: int, today: dt.date, n_days: int = HISTORY_DAYS) -> list[dict]:
    """The days before `today` that have recordings: their song curves and whether they are complete."""
    start = dt.datetime.combine(today - dt.timedelta(days=n_days), dt.time()) + dt.timedelta(hours=shift)
    end = dt.datetime.combine(today, dt.time()) + dt.timedelta(hours=shift)
    try:
        files = con.execute("SELECT rec_time FROM files WHERE rec_time >= ? AND rec_time < ?",
                            (start.isoformat(sep=" "), end.isoformat(sep=" "))).fetchall()
    except sqlite3.Error:
        return []
    days: dict = {}

    def where(t):
        t = dt.datetime.fromisoformat(str(t)) - dt.timedelta(hours=shift)
        return t.date(), (t - dt.datetime.combine(t.date(), dt.time())).total_seconds()
    for (rt,) in files:
        try:
            d, s = where(rt)
        except (TypeError, ValueError):
            continue
        x = days.setdefault(d, {"first": s, "last": s, "be": [], "bd": []})
        x["first"], x["last"] = min(x["first"], s), max(x["last"], s)
    tod = []
    for rt, on, off in _bouts(con, start):
        try:
            d, s = where(rt)
        except (TypeError, ValueError):
            continue
        s += float(off)
        while s >= 86400:          # a bout ending after the day end belongs to the next day
            d, s = d + dt.timedelta(days=1), s - 86400
        if d >= today or d not in days:
            continue
        days[d]["be"].append(s)
        days[d]["bd"].append(float(off) - float(on))
        tod.append(s)
    q05, q95 = (np.quantile(tod, [0.05, 0.95]) if len(tod) >= 20 else (8 * 3600.0, 18 * 3600.0))
    out = []
    for d in sorted(days):
        x = days[d]
        S, N, Q = day_curves(x["be"], x["bd"])
        out.append({"day": d, "S": S, "N": N, "Q": Q, "last": x["last"],
                    "complete": bool(x["first"] <= q05 + 1800 and x["last"] >= q95 - 1800)})
    return out


def fit(days: list[dict], half_life_days: float = 7.0, adapt: str = "up") -> SongModel:
    m = SongModel(half_life_days, adapt)
    for x in days:
        if x["complete"]:
            m.update(x["day"].toordinal(), x["S"], x["N"], x["Q"], label=x["day"])
    return m


P_STEP = 2                                  # the replay's p-value: every 10 min
REPLAY_VERSION = 2                          # bump when a replayed day's result changes meaning


def _rl(a, nd: int = 2) -> list:
    return [None if v is None or not np.isfinite(v) else round(float(v), nd) for v in a]


def replay(days: list[dict], half_life_days: float = 7.0, adapt: str = "up", last_k: int = 7,
           judge_from: float = JUDGE_FROM, alert_p: float | None = None, cache: dict | None = None) -> list[dict]:
    """The model as it stood on each of the last `last_k` days, learned from the days before it only
    (as the watcher judged them live). Per day (JSON-ready): "day" (ISO), "today" (song so far in
    minutes on GRID, None after the last recording), "old" (the old usual: median of the 7 days before,
    with at least 3 of them), and once the model was ready: "band" (5-95% range and the alert curve,
    every 30 min), "p_all" (the p-value every P_STEP grid points, before the day was judged too), "p"
    (only where judged), "start" (from when it was judged). "key" names the result in `cache`: a day's
    result depends only on its own curves, the days before it and the settings, so a caller that keeps
    {key: result} (e.g. in a file) computes each day once."""
    import hashlib
    import json
    m = SongModel(half_life_days, adapt)
    targets = {x["day"] for x in days[-last_k:]}
    chain = hashlib.sha1(json.dumps([REPLAY_VERSION, half_life_days, adapt, judge_from, alert_p]).encode())
    out = []
    for k, x in enumerate(days):
        for v in (x["day"].isoformat().encode(), np.round(np.asarray(x["S"], float), 1).tobytes(),
                  np.asarray(x["N"], float).tobytes(), np.round(np.asarray(x["Q"], float)).tobytes(),
                  f"{bool(x['complete'])} {round(float(x.get('last', 86400)))}".encode()):
            chain.update(v)
        if x["day"] in targets:
            key = chain.hexdigest()
            r = (cache or {}).get(key)
            if r is None:
                r = _replay_day(m, x, days[:k], judge_from, alert_p)
                r["key"] = key
            out.append(r)
        if x["complete"]:
            m.update(x["day"].toordinal(), x["S"], x["N"], x["Q"], label=x["day"])
    return out


def _replay_day(m: SongModel, x: dict, before: list[dict], judge_from: float, alert_p: float | None) -> dict:
    prev = [y for y in before if 0 < (x["day"] - y["day"]).days <= 7]
    seen = GRID <= x.get("last", 86400) + STEP
    r = {"day": x["day"].isoformat(), "complete": bool(x["complete"]), "ready": bool(m.ready()), "n_days": int(m.n),
         "today": _rl(np.where(seen, np.asarray(x["S"], float) / 60, np.nan)),
         "old": _rl(np.median([y["S"] for y in prev], axis=0) / 60) if len(prev) >= 3 else None}
    if m.ready():
        r["band"] = m.band(BAND_STEP, alert_p)
        r["a"], r["phi"] = round(float(m.a), 3), round(float(m.phi), 4)
        mean = m.mean()["S"]
        r["p_all"] = [float(f"{m.cdf_at(t, s):.3g}") if (ok and mean[i] >= 0.01 * mean[-1] > 0) else None
                      for i, (t, s, ok) in enumerate(zip(GRID, x["S"], seen)) if i % P_STEP == 0]
        r["p"] = [p if (p is not None and m.judged_at(t, judge_from)) else None
                  for t, p in zip(GRID[::P_STEP], r["p_all"])]
        st = m.judge_start(judge_from)
        r["start"] = None if st is None else float(st)
    return r


_CACHE: dict = {}
_LOCK = threading.Lock()


def model_for(db_path, shift: int, today: dt.date, half_life_days: float = 7.0, adapt: str = "up"):
    """The model learned from the days before `today` (once a day per bird and process), with its
    band, or None if the database cannot be read."""
    key = (str(db_path), int(shift), today, float(half_life_days), str(adapt))
    with _LOCK:
        hit = _CACHE.get(key)
    if hit is not None:
        return hit
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
        try:
            days = days_from_db(con, shift, today)
        finally:
            con.close()
    except sqlite3.Error:
        return None
    m = fit(days, half_life_days, adapt)
    m.days_known = len(days)
    m.band_curves = m.band() if m.ready() else None
    with _LOCK:
        for k in [k for k in _CACHE if k[0] == key[0]]:
            del _CACHE[k]
        _CACHE[key] = m
    return m


def judge(m: SongModel | None, so_far: float, t_sec: float, judge_from: float = JUDGE_FROM) -> dict:
    """Today against the model: expected song by now, its 5-95% range, the p-value of the song so
    far (None while not judged), all in seconds."""
    if m is None or not m.ready():
        n = 0 if m is None else m.recent()
        return {"ready": False, "n_days": n, "p": None,
                "why": f"needs 3 recent complete days, has {n}"}
    M, L, Q = m.at(t_sec)
    out = {"ready": True, "n_days": m.n, "weight": round(m.W, 2), "expected": M, "a": m.a, "phi": m.phi,
           "expected_day": float(m.mean()["S"][-1]), "so_far": so_far}
    out["judged_from"] = m.judge_start(judge_from)
    if m.judged_at(t_sec, judge_from):
        out["p"] = compound_cdf(so_far, M, L, Q, m.a, m.phi)
        out["lo"] = compound_ppf(0.05, M, L, Q, m.a, m.phi)
        out["hi"] = compound_ppf(0.95, M, L, Q, m.a, m.phi)
    else:
        out["p"] = None
        st = out["judged_from"]
        out["why"] = ("too early in the day: judged from "
                      f"{int(st // 3600) % 24:02d}:{int(st % 3600 // 60):02d}" if st is not None else "too early in the day")
    return out


def p_words(p: float | None) -> str:
    """A p-value in words (lower tail: how unusually little)."""
    if p is None:
        return "not judged"
    if p < 0.001:
        return "far below usual"
    if p < 0.01:
        return "well below usual"
    if p < 0.05:
        return "below usual"
    if p > 0.95:
        return "above usual"
    return "within usual"


def fmt_p(p: float) -> str:
    return f"{p:.0e}".replace("e-0", "e-") if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def model_text(j: dict) -> str:
    """One short line for pings and alerts."""
    if not j.get("ready"):
        return f"model: not yet ({j.get('why', '')})"
    if j.get("p") is None:
        return f"model: expected {j['expected'] / 60:.1f} min by now, not judged yet (too early)"
    return (f"model: expected {j['expected'] / 60:.1f} min by now (90%: {j['lo'] / 60:.1f}-{j['hi'] / 60:.1f}), "
            f"p {fmt_p(j['p'])}, {p_words(j['p'])}")


def safe_p(p) -> float | None:
    return None if p is None or not math.isfinite(p) else float(p)
