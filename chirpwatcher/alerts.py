"""Alerts: a bird stops being recorded, its processing stops, it sings far less than usual...

The watcher checks every bird about once a minute (:func:`check_bird`). Every alert, when it starts
and when it is over, is printed in the watcher log, appended to ``<station output>/alerts.log``,
kept in ``alerts.json`` while it stands, and shown on the station page and in the GUI.

Off the PC, a bird's alerts go to ONE healthchecks.io check: its ``alerts.url``. A station is
often shared, so every bird may have its own (one per person); birds without one use the station's,
and birds with the same URL share a check (:func:`check_groups`). Each check has its own watchdog,
which covers only its birds (see :mod:`chirpwatcher.healthcheck`). What each rule is worth there is
one table, ``alerts.rules`` (defaults in ``config.DEFAULTS``), and every bird may override it:

``critical``  the check goes down at once (``/fail``) and healthchecks.io notifies. "Go and look."
              While any critical alert stands, no "all is well" ping goes out.
``log``       an entry in the check's timeline (``/log``), with the whole text; the check's state is
              left alone and nothing notifies. Read when you look, and in the daily digest.
``local``     alerts.log, the watcher log, the station page and the GUI; never the check.
``ignore``    never sent and never standing; still written to alerts.log (ignoring an alert decides
              who is told, never what is known).

One check means one state: while something critical stands the check is down, and the watcher dying
in that window is invisible. So ``critical`` is for what puts the recording or the analysis at risk
right now; what can be true for a whole day (no song yet, little song, unreadable files) is ``log``.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import threading
import time
from pathlib import Path

STATE = "alerts.json"
LOG = "alerts.log"

#: Every rule, with what it says. The default of each is ``config.DEFAULTS["alerts"]["rules"]``.
RULES = {
    "no_files": "no new recording for alerts.no_files_minutes",
    "processing_stopped": "the watcher cannot process the bird (it failed, or could not start)",
    "error_files": "alerts.error_files unreadable files in a day",
    "no_song": "no song yet by alerts.no_song_by",
    "low_song": "little song for the time of day (alerts.low_song_method: the model's p-value, or a percent of the usual)",
    "check_unreachable": "the bird's healthchecks.io check cannot be reached",
}
DISPOSITIONS = ("critical", "log", "local", "ignore")
#: An alert saying "the check cannot be reached" cannot be sent through the check.
FIXED = {"check_unreachable": ("local", "ignore")}
#: Settings of the old alert system, and where their job went.
OBSOLETE = {
    "webhook_url": "ChirpWatcher now reports through one healthchecks.io check (alerts.url). Add ntfy, "
                   "Slack, Teams, Discord, e-mail... as integrations of that check on healthchecks.io",
    "command": "ChirpWatcher now reports through one healthchecks.io check (alerts.url); healthchecks.io "
               "can call a webhook of yours as one of the check's integrations",
}


def default_rules() -> dict[str, str]:
    from chirpwatcher.config import DEFAULTS
    return dict(DEFAULTS["alerts"]["rules"])


def rule_problems(rules, where: str = "alerts.rules") -> list[str]:
    """What is wrong with an ``alerts.rules`` table, in words."""
    if rules in (None, {}):
        return []
    if not isinstance(rules, dict):
        return [f"{where} must be a table of rule: disposition"]
    out = []
    for k, v in rules.items():
        d = str(v).strip().lower()
        if k not in RULES:
            out.append(f"{where}.{k}: no such rule (rules: {', '.join(RULES)})")
        elif d not in DISPOSITIONS:
            out.append(f"{where}.{k}: {v!r} is not one of {', '.join(DISPOSITIONS)}")
        elif k in FIXED and d not in FIXED[k]:
            out.append(f"{where}.{k} can only be {' or '.join(FIXED[k])} (it cannot be sent through the "
                       f"check it is about)")
    return out


class Policy:
    """The rule table, resolved: ``policy(rule) -> disposition``."""

    def __init__(self, rules: dict | None = None):
        self.table = default_rules()
        for k, v in (rules or {}).items():
            if not rule_problems({k: v}):  # a bad entry keeps the default (the watcher refuses them at start)
                self.table[k] = str(v).strip().lower()

    def __call__(self, rule: str) -> str:
        return self.table.get(rule, "log")  # an unknown rule is said, not dropped

    def __repr__(self):
        return f"Policy({self.table})"


def policy(cfg) -> Policy:
    return Policy(((cfg or {}).get("alerts") or {}).get("rules"))


def config_problems(station) -> list[str]:
    """Settings the watcher refuses to start with: the old alert channels (a PC must not come up
    looking configured with its alerting silently gone) and rule tables with mistakes."""
    places = []
    if station.legacy is not None:
        places.append(("the config file", station.legacy))
    else:
        places.append(("defaults", station.defaults or {}))
        places += [(f"bird {b['name']} (overrides)", b.get("overrides") or {}) for b in station.birds]
    out = []
    for where, d in places:
        a = (d or {}).get("alerts") or {}
        if not isinstance(a, dict):
            continue
        for k, why in OBSOLETE.items():
            if a.get(k) not in (None, "", [], {}):
                out.append(f"{where}: alerts.{k} is no longer used. {why}; then remove alerts.{k}.")
        out += rule_problems(a.get("rules"), f"{where}: alerts.rules")
        for k, ok in (("low_song_method", ("model", "percent")), ("song_adapt", ("up", "both", "off"))):
            if a.get(k) is not None and a[k] not in ok:
                out.append(f"{where}: alerts.{k} is {a[k]!r}; it can be {', '.join(ok)}.")
        v = a.get("song_judge_from_percent")
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < 100):
            out.append(f"{where}: alerts.song_judge_from_percent is {v!r}; it must be a number above 0 and below 100.")
    return out


def check_groups(station) -> tuple[dict[str, list[str]], dict[str, str]]:
    """({ping URL: [bird names]}, {bird: why it has no check}). A bird's URL is its alerts.url (or
    the variable named by its alerts.url_env), else the station's; birds sharing a URL share one
    check. Birds switched off in the station keep their check (listed as not watched), so parking a
    bird does not take its owner's check down; birds with alerts off have none."""
    from chirpwatcher.healthcheck import resolve_url, url_problem
    groups: dict[str, list[str]] = {}
    none: dict[str, str] = {}
    for b in station.birds:
        a = station.config_for(b).get("alerts") or {}
        if not a.get("enabled", True):
            none[b["name"]] = "alerts are off"
            continue
        url = resolve_url(a)
        why = url_problem(url)
        if why:
            none[b["name"]] = why
        else:
            groups.setdefault(url, []).append(b["name"])
    return groups, none


def check_label(birds) -> str:
    """What logs and the GUI call a check: its birds. Never the URL."""
    birds = list(birds)
    return ", ".join(birds[:4]) + (f" +{len(birds) - 4}" if len(birds) > 4 else "") if birds else "no birds"


# ------------------------------------------------------------------ rules --
def _hhmm(v) -> dt.time | None:
    if v in (None, ""):
        return None
    if isinstance(v, dt.time):
        return v
    try:
        h, m = str(v).strip().split(":")[:2]
        return dt.time(int(h), int(m))
    except ValueError:
        return None


def _in_hours(hours, now: dt.datetime) -> bool:
    if not hours:
        return True
    h0, h1 = float(hours[0]), float(hours[1])
    h = now.hour + now.minute / 60
    return h0 <= h < h1 if h0 <= h1 else (h >= h0 or h < h1)


def awake_seconds(t0: float, t1: float, hours) -> float:
    """How much of the time from t0 to t1 (epoch seconds, local time) falls in the awake hours
    (alerts.active_hours; outside them is sleep time, when no recording is expected)."""
    if t1 <= t0:
        return 0.0
    if not hours or (float(hours[0]) == 0 and float(hours[1]) >= 24):
        return t1 - t0
    h0, h1 = float(hours[0]), float(hours[1])
    spans = [(h0, h1)] if h0 <= h1 else [(0.0, h1), (h0, 24.0)]
    d = dt.date.fromtimestamp(t0) - dt.timedelta(days=1)
    end = dt.date.fromtimestamp(t1)
    total = 0.0
    while d <= end:
        base = dt.datetime.combine(d, dt.time())
        for a, b in spans:
            s = (base + dt.timedelta(hours=a)).timestamp()
            e = (base + dt.timedelta(hours=b)).timestamp()
            total += max(0.0, min(e, t1) - max(s, t0))
        d += dt.timedelta(days=1)
    return total


def _dur(sec: float) -> str:
    return f"{sec / 60:.0f} min" if sec < 5400 else f"{sec / 3600:.1f} h" if sec < 2 * 86400 else f"{sec / 86400:.0f} days"


def check_bird(cfg, s: dict, error: str | None = None, now: dt.datetime | None = None) -> dict[str, str]:
    """The alerts of one bird now: {rule: message}. `s` is station_report.bird_summary(cfg)."""
    a = cfg.get("alerts") or {}
    if not a.get("enabled", True):
        return {}
    now = now or dt.datetime.now()
    out = {}
    if error:
        out["processing_stopped"] = f"processing stopped: {error[:200]}"
    in_hours = _in_hours(a.get("active_hours"), now)
    no_files = float(a.get("no_files_minutes") or cfg["watch"].get("stale_minutes", 60)) * 60
    if in_hours and s.get("newest_mtime"):
        # only awake time counts: with awake hours 7-21 and 60 min, the first alert comes at 8:00
        newest = float(s["newest_mtime"])
        age = awake_seconds(newest, now.timestamp(), a.get("active_hours"))
        if age > no_files:
            full = now.timestamp() - newest
            out["no_files"] = f"no new recording for {_dur(age)}" + (
                f" of awake time (newest {_dur(full)} ago)" if full - age >= 60 else "")
    sf = s.get("so_far") or {}
    so_far = float(sf.get("so_far") or 0)
    by = _hhmm(a.get("no_song_by"))
    if in_hours and by and now.time() >= by and s.get("files_today", 0) > 0 and so_far <= 0:
        out["no_song"] = f"no song yet today (checked from {by:%H:%M})"
    if in_hours and (a.get("low_song_method") or "model") == "model":
        p_max, j = a.get("low_song_p"), s.get("model") or {}
        # (with no recordings today it is "no new recording", not little song)
        if p_max and j.get("p") is not None and j["p"] < float(p_max) and s.get("files_today", 0) > 0:
            from chirpwatcher.songmodel import fmt_p
            out["low_song"] = (f"little song: {so_far / 60:.1f} min so far, expected {j['expected'] / 60:.1f} min by "
                               f"now (90%: {j['lo'] / 60:.1f}-{j['hi'] / 60:.1f}), p {fmt_p(j['p'])}")
    elif in_hours:
        low = a.get("low_song_percent")
        usual = s.get("usual")
        if low and usual and usual >= 300 and 100 * so_far / usual < float(low):
            out["low_song"] = (f"little song: {so_far / 60:.1f} min so far, {100 * so_far / usual:.0f}% of the usual "
                               f"{usual / 60:.1f} min by now")
    n_err = int(a.get("error_files") or 0)
    if n_err and s.get("errors_today", 0) >= n_err:
        out["error_files"] = f"{s['errors_today']} files could not be read today"
    return out


# ------------------------------------------------------------------ state --
def _state_path(out_dir: Path) -> Path:
    return Path(out_dir) / STATE


def load_state(out_dir: Path) -> dict:
    try:
        st = json.loads(_state_path(out_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(st, dict):
        return {}
    for a in st.values():  # alerts.json from before 0.15: "error" is "processing_stopped" now
        if isinstance(a, dict) and "error" in a:
            a["processing_stopped"] = a.pop("error")
    return st


def active(out_dir: Path) -> dict[str, list[str]]:
    """{bird: [messages]} of the alerts standing now (critical ones marked). Not the ignored ones."""
    out = {}
    for b, a in load_state(out_dir).items():
        msgs = [("CRITICAL: " if v.get("d") == "critical" else "") + v["msg"]
                for v in a.values() if v.get("d") != "ignore"]
        if msgs:
            out[b] = msgs
    return out


_LABEL = {"critical": "CRITICAL", "log": "ALERT", "local": "ALERT (local)", "ignore": "ALERT (ignored)"}


class Alerter:
    """The standing alerts per bird (alerts.json), alerts.log, and what goes to the check.

    `check` is a :class:`healthcheck.Check`, or a function bird -> Check (each bird its own check;
    None or not configured: nothing leaves the PC).
    `on_critical_change()` is called when a critical alert starts or clears, so the watchdog acts at
    once (it only sets an event). Used from the watcher's thread and read from the watchdog's.
    """

    def __init__(self, out_dir: Path, check=None, max_per_hour: int = 10, on_critical_change=None,
                 clock=time.time):
        from chirpwatcher import guard
        self.out = guard.refuse(Path(out_dir), what="write alerts in")
        self.state = load_state(self.out)
        self.check = check
        self.max_per_hour = max(1, int(max_per_hour or 10))
        self.on_critical_change = on_critical_change
        self._clock = clock
        self._lock = threading.RLock()
        self._sent: dict[int, list[float]] = {}  # per check
        self.stats = {"sent": 0, "capped": 0}

    def _log(self, line: str):
        try:
            with open(self.out / LOG, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def check_for(self, bird: str):
        c = self.check(bird) if callable(self.check) else self.check
        return c if c is not None and c.available else None

    def _send(self, bird: str, d: str, text: str):
        """To the bird's check: critical = /fail, log (and every "ok again") = /log. Capped per hour
        and per check."""
        check = self.check_for(bird)
        if check is None or d not in ("critical", "log"):
            return
        now = self._clock()
        sent = self._sent[id(check)] = [t for t in self._sent.get(id(check), []) if now - t < 3600]
        if len(sent) >= self.max_per_hour:
            # An alert storm teaches people to mute the check. A capped critical alert still takes the
            # check down: the watchdog re-fails for anything critical that started after its last /fail.
            self.stats["capped"] += 1
            print(f"[alerts] not sent (more than {self.max_per_hour} an hour): {text}")
            return
        sent.append(now)
        self.stats["sent"] += 1
        check.send_later("fail" if d == "critical" else "log", text)

    def update(self, bird: str, current: dict[str, str], pol: Policy | None = None,
               now: dt.datetime | None = None, note: str = "") -> list[str]:
        """Record this check's alerts of `bird` ({rule: message}); new and cleared ones are logged and
        sent by their disposition (with `note`, e.g. the bird's song today, under the line). Returns
        the new lines."""
        pol = pol or Policy()
        now = now or dt.datetime.now()
        stamp = f"{now:%Y-%m-%d %H:%M}"
        t = now.timestamp()
        lines, sends, crit_changed = [], [], False
        with self._lock:
            prev = self.state.get(bird, {})
            new = {}
            for k, m in current.items():
                d = pol(k)
                old = prev.get(k)
                if old is not None and (old.get("d") in (None, d)):  # still standing (state from before
                    new[k] = dict(old, msg=m, d=d)                   # 0.15 has no "d": taken over as is)
                    continue
                if old is not None:  # the rule's disposition changed while it stands
                    crit_changed |= "critical" in (old.get("d"), d)
                new[k] = {"msg": m, "since": stamp, "t": t, "d": d}
                line = f"{_LABEL[d]} {bird}: {m}"
                lines.append(line)
                sends.append((d, line))
                crit_changed |= d == "critical"
            for k, v in prev.items():
                if k not in current:
                    held = t - float(v.get("t") or t)
                    line = f"ok again {bird}: {v['msg']}" + (f" (for {_dur(held)})" if held >= 60 else "")
                    lines.append(line)
                    if v.get("d") in ("critical", "log"):
                        sends.append(("log", line))
                    crit_changed |= v.get("d") == "critical"
            if new:
                self.state[bird] = new
            else:
                self.state.pop(bird, None)
            if lines or prev != new:
                self.save()
        for line in lines:
            print(f"[alerts] {stamp} {line}")
            self._log(f"{stamp} {line}")
        for d, line in sends:
            self._send(bird, d, f"{line}\n" + (f"{bird}: {note}\n" if note else "") + f"\n(ChirpWatcher, {stamp})")
        if crit_changed and self.on_critical_change:
            try:
                self.on_critical_change()
            except Exception:
                pass
        return lines

    def keep_only(self, birds: set):
        with self._lock:
            gone = set(self.state) - set(birds)
            if gone:
                self.state = {b: v for b, v in self.state.items() if b not in gone}
                self.save()
        if gone and self.on_critical_change:
            self.on_critical_change()

    def critical(self, birds=None) -> dict[str, float | None]:
        """The critical alerts standing now (of `birds`, default all): {"bird: rule": onset (epoch)}.
        For the watchdog of the check those birds share."""
        with self._lock:
            return {f"{b}: {k}": v.get("t") for b, a in self.state.items() if birds is None or b in birds
                    for k, v in a.items() if v.get("d") == "critical"}

    def standing(self, birds=None) -> list[str]:
        """The standing alerts (of `birds`) that are not critical (and not ignored), as lines."""
        with self._lock:
            return [f"{b}: {v['msg']} (since {v.get('since', '?')[11:]})" for b, a in self.state.items()
                    if birds is None or b in birds for v in a.values() if v.get("d") in ("log", "local")]

    def save(self):
        p = _state_path(self.out)
        try:
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
            os.replace(tmp, p)
        except OSError:
            pass


def song_text(s: dict) -> str:
    """Today's song so far against the usual by this time of day, in one short line (for the pings
    and the alerts). `s`: station_report.bird_summary. The usual is the median of the recorded days
    of the week before, as on the station page, with its colour bands as words."""
    sf = (s or {}).get("so_far") or {}
    today = float(sf.get("so_far") or 0)
    usual = sf.get("usual")
    txt = f"song today {today / 60:.1f} min"
    if usual is None:
        return txt + f" (no usual yet: {sf.get('n_usual', 0)} of the 3 recorded days it needs)" + _model_part(s)
    if usual < 60:  # usually (almost) no song by this time of day
        txt += f", usually quiet by now ({usual / 60:.1f} min)"
    else:
        r = today / usual
        word = ("above usual" if r >= 1.3 else "normal" if r >= 0.7 else "low" if r >= 0.35 else "very low")
        txt += f", usual by now {usual / 60:.1f} min ({100 * r:.0f}%, {word})"
    day = sf.get("usual_day")
    if day:
        txt += f"; a whole day usually {day / 60:.0f} min"
    return txt + _model_part(s)


def _model_part(s: dict) -> str:
    if not (s or {}).get("model"):
        return ""
    from chirpwatcher.songmodel import model_text
    return "; " + model_text(s["model"])


def health_summary(version: str, up_sec: float, rows: list[tuple[str, str, dict]], critical: dict,
                   standing: list[str], now: float | None = None) -> str:
    """The body of a watchdog ping: one head line, a line per bird, the standing alerts.
    `rows`: (bird, watcher state, station_report.bird_summary). Bird names and numbers only:
    no paths, no file names, no host."""
    now = now if now is not None else time.time()
    head = (f"ChirpWatcher {version} - up {_dur(up_sec)} - {'PROBLEM' if critical else 'OK'} - "
            f"{len(rows)} bird{'s' if len(rows) != 1 else ''}")
    out = [head]
    if critical:
        out += ["CRITICAL:"] + [f"! {c}" for c in sorted(critical)]
    for name, state, s in rows:
        parts = [state or "-"]
        if not s:  # not watched (switched off in the station)
            out.append(f"- {name}: " + parts[0])
            continue
        if s.get("newest_mtime"):
            parts.append(f"newest file {_dur(max(0.0, now - float(s['newest_mtime'])))} ago")
        parts.append(f"{s.get('files_today', 0):,} files today")
        parts.append(song_text(s))
        if s.get("pending"):
            parts.append(f"{s['pending']:,} waiting")
        if s.get("errors_today"):
            parts.append(f"{s['errors_today']} unreadable today")
        out.append(f"- {name}: " + ", ".join(parts))
    if standing:
        out += ["Standing (not critical):"] + [f"- {x}" for x in standing]
    return "\n".join(out)


def log_lines(out_dir: Path, day: dt.date) -> list[str]:
    """This day's lines of alerts.log."""
    try:
        lines = (Path(out_dir) / LOG).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    return [ln for ln in lines if ln.startswith(str(day))]
