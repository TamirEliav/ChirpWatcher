"""Daily digest: one short summary per day of every bird, written after the day ends.

``<station output>/digests/<day>.html`` and ``.txt``. Optionally e-mailed (``digest.email``) and/or
sent through the alert channels (``digest.send``). The watcher writes it once the day is over;
``chirpwatcher digest`` writes (and with ``--send`` sends) any day by hand.
"""
from __future__ import annotations

import datetime as dt
import html
import os
import sqlite3
from pathlib import Path

from chirpwatcher import alerts


def _day_bounds(day: dt.date, shift: int) -> tuple[str, str]:
    a = dt.datetime.combine(day, dt.time()) + dt.timedelta(hours=shift)
    return a.isoformat(sep=" "), (a + dt.timedelta(days=1)).isoformat(sep=" ")


def bird_day(cfg, day: dt.date) -> dict | None:
    """One bird's numbers for `day`, the day before, and the median of the 7 days before."""
    import numpy as np
    db = cfg.db_path
    if not db.exists():
        return None
    shift = int(cfg["report"]["day_start_hour"])
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
        a, b = _day_bounds(day - dt.timedelta(days=7), shift)[0], _day_bounds(day, shift)[1]
        rows = con.execute(
            "SELECT date(rec_time, ?), COUNT(*), SUM(COALESCE(duration, 0)), SUM(is_song = 1), "
            "SUM(CASE WHEN is_song = 1 THEN COALESCE(song_bout_sec, song_sec, 0) ELSE 0 END), "
            "SUM(CASE WHEN is_song = 1 THEN COALESCE(song_bouts, 0) ELSE 0 END), "
            "MIN(CASE WHEN is_song = 1 THEN rec_time END), MAX(CASE WHEN is_song = 1 THEN rec_time END), "
            "SUM(error IS NOT NULL) FROM files WHERE rec_time >= ? AND rec_time < ? GROUP BY 1",
            (f"-{shift} hours", a, b)).fetchall()
        con.close()
    except sqlite3.Error:
        return None
    per = {dt.date.fromisoformat(r[0]): r[1:] for r in rows if r[0]}
    if day not in per:
        return {"day": day, "files": 0}
    n, rec, nsong, song, bouts, fs, ls, err = per[day]
    before = [per[d][3] or 0 for d in per if d < day]
    prev = per.get(day - dt.timedelta(days=1))
    return {"day": day, "files": n, "recorded_h": (rec or 0) / 3600, "song_files": nsong or 0,
            "song_min": (song or 0) / 60, "bouts": int(bouts or 0), "first": (fs or "")[11:16], "last": (ls or "")[11:16],
            "errors": err or 0, "prev_min": None if prev is None else (prev[3] or 0) / 60,
            "usual_min": float(np.median(before)) / 60 if len(before) >= 3 else None}


def _change(now: float, ref: float | None) -> str:
    if ref is None:
        return "-"
    if ref <= 0:
        return "new" if now > 0 else "same"
    return f"{100 * (now - ref) / ref:+.0f}%"


def build(station, day: dt.date, only=None) -> tuple[str, str]:
    """(plain text, HTML) digest of `day` for every enabled bird (of `only`, when given)."""
    from chirpwatcher.report import CSS, THEME_JS
    lines = [f"ChirpWatcher digest for {day:%a %Y-%m-%d}", ""]
    rows = []
    for b in station.birds:
        if not b.get("enabled", True) or (only is not None and b["name"] not in only):
            continue
        cfg = station.config_for(b)
        r = bird_day(cfg, day)
        name = b["name"]
        if not r or not r["files"]:
            lines.append(f"{name}: no recordings")
            rows.append(f'<tr><td class="l"><b>{html.escape(name)}</b></td><td colspan="9" class="l">no recordings</td></tr>')
            continue
        lines.append(f"{name}: {r['song_min']:.1f} min song in {r['bouts']:,} bouts "
                     f"(vs day before {_change(r['song_min'], r['prev_min'])}, vs usual {_change(r['song_min'], r['usual_min'])}); "
                     f"first {r['first'] or '-'}, last {r['last'] or '-'}; {r['files']:,} files, "
                     f"{r['recorded_h']:.1f} h recorded" + (f"; {r['errors']} errors" if r["errors"] else ""))
        rows.append(f'<tr><td class="l"><b>{html.escape(name)}</b></td><td>{r["song_min"]:.1f}</td>'
                    f'<td>{r["bouts"]:,}</td><td>{_change(r["song_min"], r["prev_min"])}</td>'
                    f'<td>{_change(r["song_min"], r["usual_min"])}</td><td>{r["first"] or "-"}</td>'
                    f'<td>{r["last"] or "-"}</td><td>{r["files"]:,}</td><td>{r["recorded_h"]:.1f}</td>'
                    f'<td>{r["errors"]}</td></tr>')
    al = alerts.log_lines(station.root_dir, day)
    if only is not None:  # the alerts of these birds only ("... <bird>: <message>")
        al = [a for a in al if any(f" {n}: " in a for n in only)]
    if al:
        lines += ["", "Alerts:"] + [f"  {a[11:]}" for a in al]
    text = "\n".join(lines)
    alert_html = ("<h2>Alerts</h2><ul>" + "".join(f"<li>{html.escape(a[11:])}</li>" for a in al) + "</ul>") if al else ""
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>ChirpWatcher digest {day}</title>
<script>{THEME_JS}</script><style>{CSS}</style></head><body><main><h1>ChirpWatcher digest &middot; {day:%a %Y-%m-%d}</h1>
<div class="tbl"><table><tr><th class="l">Bird</th><th>Song (min)</th><th>Bouts</th><th>vs day before</th>
<th>vs usual (7-day median)</th><th>First song</th><th>Last song</th><th>Files</th><th>Recorded (h)</th><th>Errors</th></tr>
{''.join(rows)}</table></div>{alert_html}</main></body></html>"""
    return text, page


def write(station, day: dt.date) -> Path:
    text, page = build(station, day)
    from chirpwatcher import guard
    d = guard.refuse(station.root_dir / "digests", what="write digests in")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{day}.txt").write_text(text, encoding="utf-8")
    p = d / f"{day}.html"
    p.write_text(page, encoding="utf-8")
    return p


def send(cfg, day: dt.date, text: str, page: str, station=None) -> list[str]:
    """E-mail (digest.email) and/or the healthchecks.io checks (digest.send: a /log entry, which never
    changes a check's state; each check gets the digest of its own birds). Returns what was used."""
    g = cfg.get("digest") or {}
    used = []
    if g.get("send") and station is not None:
        from chirpwatcher import healthcheck
        from chirpwatcher.alerts import check_groups
        n = 0
        for url, birds in check_groups(station)[0].items():
            own, _ = build(station, day, only=set(birds))
            n += healthcheck.Check(url).log(f"ChirpWatcher digest {day}\n\n{own}")
        if n:
            used.append(f"healthchecks.io ({n} check{'s' if n != 1 else ''})")
    em = g.get("email") or {}
    to = em.get("to") or []
    if isinstance(to, str):
        to = [to]
    if to and em.get("smtp_host"):
        import smtplib
        from email.message import EmailMessage
        msg = EmailMessage()
        msg["Subject"] = f"ChirpWatcher digest {day}"
        msg["From"] = em.get("from") or em.get("username") or "chirpwatcher@localhost"
        msg["To"] = ", ".join(to)
        msg.set_content(text)
        msg.add_alternative(page, subtype="html")
        try:
            with smtplib.SMTP(em["smtp_host"], int(em.get("smtp_port") or 587), timeout=30) as s:
                if em.get("starttls", True):
                    s.starttls()
                if em.get("username"):
                    s.login(em["username"], os.environ.get(em.get("password_env") or "CHIRPWATCHER_SMTP_PASSWORD", ""))
                s.send_message(msg)
            used.append("email")
        except Exception as err:
            print(f"[digest] e-mail failed: {type(err).__name__}: {err}")
    return used


def due_day(cfg, now: dt.datetime | None = None) -> dt.date:
    """The last finished day (days start at report.day_start_hour)."""
    now = now or dt.datetime.now()
    return (now - dt.timedelta(hours=int(cfg["report"]["day_start_hour"]))).date() - dt.timedelta(days=1)
