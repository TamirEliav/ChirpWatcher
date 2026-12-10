"""Alerts: a bird stops being recorded, sings far less than usual, or its processing fails.

The watcher checks every bird about once a minute. A new alert is printed in the watcher log,
appended to ``<station output>/alerts.log``, shown on the station page and in the GUI, and sent
through the optional channels in the ``alerts`` settings (``webhook_url``: an ntfy topic, a Slack or
Teams incoming webhook, a healthchecks.io URL...; ``command``: any program, given the message).
When the condition clears an "ok again" message follows.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import threading
from pathlib import Path

STATE = "alerts.json"
LOG = "alerts.log"


def _state_path(out_dir: Path) -> Path:
    return Path(out_dir) / STATE


def load_state(out_dir: Path) -> dict:
    try:
        return json.loads(_state_path(out_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def active(out_dir: Path) -> dict[str, list[str]]:
    """{bird: [messages]} of the alerts active now."""
    return {b: [v["msg"] for v in a.values()] for b, a in load_state(out_dir).items() if a}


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


def _dur(sec: float) -> str:
    return f"{sec / 60:.0f} min" if sec < 5400 else f"{sec / 3600:.1f} h" if sec < 2 * 86400 else f"{sec / 86400:.0f} days"


def check_bird(cfg, s: dict, error: str | None = None, now: dt.datetime | None = None) -> dict[str, str]:
    """The alerts of one bird now: {kind: message}. `s` is station_report.bird_summary(cfg)."""
    a = cfg.get("alerts") or {}
    if not a.get("enabled", True):
        return {}
    now = now or dt.datetime.now()
    out = {}
    if error:
        out["error"] = f"processing stopped: {error[:200]}"
    in_hours = _in_hours(a.get("active_hours"), now)
    no_files = float(a.get("no_files_minutes") or cfg["watch"].get("stale_minutes", 60)) * 60
    if in_hours and s.get("newest_mtime"):
        age = now.timestamp() - float(s["newest_mtime"])
        if age > no_files:
            out["no_files"] = f"no new recording for {_dur(age)}"
    sf = s.get("so_far") or {}
    so_far = float(sf.get("so_far") or 0)
    by = _hhmm(a.get("no_song_by"))
    if in_hours and by and now.time() >= by and s.get("files_today", 0) > 0 and so_far <= 0:
        out["no_song"] = f"no song yet today (checked from {by:%H:%M})"
    low = a.get("low_song_percent")
    usual = s.get("usual")
    if in_hours and low and usual and usual >= 300 and 100 * so_far / usual < float(low):
        out["low_song"] = (f"little song: {so_far / 60:.1f} min so far, {100 * so_far / usual:.0f}% of the usual "
                           f"{usual / 60:.1f} min by now")
    n_err = int(a.get("error_files") or 0)
    if n_err and s.get("errors_today", 0) >= n_err:
        out["error_files"] = f"{s['errors_today']} files could not be read today"
    return out


def _post(url: str, title: str, text: str):
    import urllib.request
    if "hooks.slack.com" in url or "webhook.office.com" in url or "discord.com/api/webhooks" in url:
        key = "content" if "discord.com" in url else "text"
        data, ctype = json.dumps({key: f"{title}\n{text}"}).encode(), "application/json"
    else:  # ntfy, healthchecks.io and most others take plain text
        data, ctype = text.encode("utf-8"), "text/plain; charset=utf-8"
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": ctype, "Title": title.encode("ascii", "ignore").decode(),
                                          "User-Agent": "ChirpWatcher"})
    urllib.request.urlopen(req, timeout=15).read()


def notify(a: dict, title: str, text: str, wait: bool = False) -> list[str]:
    """Send through the configured channels (in the background unless `wait`). Returns the channels."""
    url, cmd = a.get("webhook_url"), a.get("command")
    used = (["webhook"] if url else []) + (["command"] if cmd else [])
    if not used:
        return used

    def run():
        if url:
            try:
                _post(url, title, text)
            except Exception as err:  # never let a notification stop the watcher
                print(f"[alerts] webhook failed: {type(err).__name__}: {err}")
        if cmd:
            try:
                env = dict(os.environ, CHIRPWATCHER_TITLE=title, CHIRPWATCHER_MESSAGE=text)
                subprocess.run(cmd, shell=True, env=env, timeout=60)  # noqa: S602 (the user's own command)
            except Exception as err:
                print(f"[alerts] command failed: {type(err).__name__}: {err}")
    if wait:
        run()
    else:
        threading.Thread(target=run, daemon=True).start()
    return used


class Alerter:
    """Keeps the active alerts per bird (alerts.json) and reports changes."""

    def __init__(self, out_dir: Path):
        from chirpwatcher import guard
        self.out = guard.refuse(Path(out_dir), what="write alerts in")
        self.state = load_state(self.out)

    def _log(self, line: str):
        try:
            with open(self.out / LOG, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def update(self, bird: str, current: dict[str, str], channels: dict | None = None,
               now: dt.datetime | None = None) -> list[str]:
        """Record this check's alerts of `bird`; new and cleared ones are logged and sent."""
        now = now or dt.datetime.now()
        stamp = f"{now:%Y-%m-%d %H:%M}"
        prev = self.state.get(bird, {})
        msgs = []
        for k, m in current.items():
            if k not in prev:
                msgs.append(f"ALERT {bird}: {m}")
        for k, v in prev.items():
            if k not in current:
                msgs.append(f"ok again {bird}: {v['msg']}")
        self.state[bird] = {k: {"msg": m, "since": prev.get(k, {}).get("since", stamp)} for k, m in current.items()}
        if msgs:
            self.save()
        for m in msgs:
            print(f"[alerts] {stamp} {m}")
            self._log(f"{stamp} {m}")
            notify(channels or {}, f"ChirpWatcher: {bird}", m)
        return msgs

    def keep_only(self, birds: set):
        if set(self.state) - birds:
            self.state = {b: v for b, v in self.state.items() if b in birds}
            self.save()

    def save(self):
        p = _state_path(self.out)
        try:
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
            os.replace(tmp, p)
        except OSError:
            pass


def log_lines(out_dir: Path, day: dt.date) -> list[str]:
    """This day's lines of alerts.log."""
    try:
        lines = (Path(out_dir) / LOG).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    return [ln for ln in lines if ln.startswith(str(day))]
