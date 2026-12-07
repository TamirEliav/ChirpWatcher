"""The station page: <output_root>/index.html, one row per bird.

Cheap to rebuild (a few SQL aggregates per bird), so the watcher rewrites it
whenever a bird's reports change. It reloads itself every 5 minutes.
"""
from __future__ import annotations

import datetime as dt
import html
import os
import sqlite3
from pathlib import Path

from chirpwatcher import runtime
from chirpwatcher.report import CSS
from chirpwatcher.station import Station, species_labels

OK_C, WARN_C, BAD_C, MUTED_C = "#2e8b57", "#d08a00", "#c0392b", "#8a9097"


def _href(target: Path, page_dir: Path) -> str:
    try:
        return Path(os.path.relpath(target, page_dir)).as_posix()
    except ValueError:  # another drive
        return target.resolve().as_uri()


def _day_start(shift: int, days_back: int = 0) -> dt.datetime:
    now = dt.datetime.now() - dt.timedelta(hours=shift)
    return dt.datetime.combine(now.date() - dt.timedelta(days=days_back), dt.time()) + dt.timedelta(hours=shift)


def bird_summary(cfg, n_days: int = 7) -> dict:
    """Today's numbers and the last n_days of song for one bird (read-only)."""
    db = cfg.db_path
    shift = int(cfg["report"]["day_start_hour"])
    out = {"files_today": 0, "song_sec_today": 0.0, "first_song": None, "last_song": None, "errors_today": 0,
           "pending": 0, "newest_mtime": None, "newest_rec": None, "days": [], "day_rows": [], "total_files": 0}
    start = _day_start(shift, n_days - 1)
    today = _day_start(shift).date()
    out["days"] = [(today - dt.timedelta(days=i), 0.0) for i in range(n_days - 1, -1, -1)]
    if not db.exists():
        return out
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
        r = con.execute("SELECT COUNT(*), MAX(mtime), MAX(rec_time), "
                        "SUM(CASE WHEN error IS NULL AND (t1_done=0 OR t2_done=0) THEN 1 ELSE 0 END) "
                        "FROM files").fetchone()
        out["total_files"], out["newest_mtime"], out["newest_rec"], out["pending"] = r[0], r[1], r[2], r[3] or 0
        q = """SELECT date(rec_time, ?) AS d, COUNT(*), SUM({song}),
                      MIN(CASE WHEN is_song=1 THEN rec_time END), MAX(CASE WHEN is_song=1 THEN rec_time END),
                      SUM(error IS NOT NULL)
               FROM files WHERE rec_time >= ? GROUP BY d"""
        args = (f"-{shift} hours", start.isoformat(sep=" "))
        try:  # song time = summed song bouts, as in the reports
            rows = con.execute(q.format(song="CASE WHEN is_song=1 THEN COALESCE(song_bout_sec, song_sec, 0) "
                                             "ELSE 0 END"), args).fetchall()
        except sqlite3.OperationalError:  # database from before bouts (not opened by this version yet)
            rows = con.execute(q.format(song="COALESCE(song_sec, 0)"), args).fetchall()
        con.close()
    except sqlite3.Error:
        return out
    per = {dt.date.fromisoformat(d): (n, s, fs, ls, e) for d, n, s, fs, ls, e in rows if d}
    out["days"] = [(d, float(per.get(d, (0, 0.0))[1] or 0)) for d, _ in out["days"]]
    # (day, files, song seconds, first song, last song, errors), newest first
    out["day_rows"] = [(d,) + tuple(per.get(d, (0, 0.0, None, None, 0))) for d, _ in reversed(out["days"])]
    if today in per:
        n, s, fs, ls, e = per[today]
        out.update(files_today=n, song_sec_today=float(s or 0), first_song=fs, last_song=ls, errors_today=e or 0)
    return out


def _spark(days: list[tuple[dt.date, float]]) -> str:
    w, h, gap = 12, 28, 3
    peak = max((s for _, s in days), default=0) or 1
    bars = []
    for i, (d, s) in enumerate(days):
        bh = max(1.0, h * s / peak) if s > 0 else 1.0
        col = "var(--accent)" if s > 0 else MUTED_C
        bars.append(f'<rect x="{i * (w + gap)}" y="{h - bh:.1f}" width="{w}" height="{bh:.1f}" rx="2" '
                    f'fill="{col}"><title>{d}: {s / 60:.1f} min song</title></rect>')
    return (f'<svg width="{len(days) * (w + gap)}" height="{h}" role="img" aria-label="song per day">'
            + "".join(bars) + "</svg>")


def _age(ts: float | None) -> tuple[str, float]:
    if not ts:
        return "-", float("inf")
    a = dt.datetime.now().timestamp() - float(ts)
    if a < 90:
        t = f"{a:.0f} s"
    elif a < 5400:
        t = f"{a / 60:.0f} min"
    elif a < 2 * 86400:
        t = f"{a / 3600:.1f} h"
    else:
        t = f"{a / 86400:.0f} days"
    return t + " ago", a


def write_station_index(station: Station) -> Path:
    out_dir = station.root_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    st = runtime.read_status(out_dir)
    running = runtime.running_watcher(out_dir) is not None
    live = st.get("birds") or {}
    rows = []
    for b in station.birds:
        cfg = station.config_for(b)
        s = bird_summary(cfg)
        stale = float(cfg["watch"].get("stale_minutes", 60)) * 60
        age_txt, age = _age(s["newest_mtime"])
        enabled = b.get("enabled", True)
        state = (live.get(b["name"]) or {}).get("state", "-") if running else "watcher stopped"
        err = (live.get(b["name"]) or {}).get("error")
        if not enabled:
            dot, state = MUTED_C, "disabled"
        elif err:
            dot = BAD_C
        else:
            dot = OK_C if age < stale else WARN_C if age < 3 * stale else BAD_C
        rep = cfg.output_dir / "reports"
        today = dt.date.today() if not s["days"] else s["days"][-1][0]
        day_page = rep / f"{today}.html"
        link = _href(rep / "index.html", out_dir)
        species = b.get("species") or ", ".join(species_labels(cfg["perch"]["target_labels"]))
        if isinstance(species, list):
            species = ", ".join(species)
        tt = lambda v: v[11:16] if v else "-"  # noqa: E731
        rows.append(
            f'<tr><td class="l"><span class="dot" style="background:{dot}"></span>'
            f'<a href="{link}"><b>{html.escape(b["name"])}</b></a>'
            f'<div class="note">{html.escape(str(species))}</div></td>'
            f'<td class="l">{html.escape(state)}{"<div class=note>" + html.escape(err[:120]) + "</div>" if err else ""}</td>'
            f'<td><b>{s["song_sec_today"] / 60:.1f}</b> min</td>'
            f'<td>{tt(s["first_song"])}</td><td>{tt(s["last_song"])}</td>'
            f'<td>{s["files_today"]:,}</td>'
            f'<td style="color:{dot if enabled else MUTED_C}">{age_txt}</td>'
            f'<td>{s["pending"]:,}</td>'
            f'<td{" style=color:" + BAD_C if s["errors_today"] else ""}>{s["errors_today"]}</td>'
            f'<td>{_spark(s["days"])}</td>'
            f'<td class="l">{"<a href=" + chr(34) + _href(day_page, out_dir) + chr(34) + ">today</a>" if day_page.exists() else ""}</td>'
            "</tr>")
    when = f"{dt.datetime.now():%Y-%m-%d %H:%M}"
    watcher = (f'<span style="color:{OK_C}">&#9679; watcher running</span>' if running
               else f'<span style="color:{MUTED_C}">&#9675; watcher not running</span>')
    body = f"""<h1>ChirpWatcher &middot; {len(station.birds)} birds</h1>
<div class="sub">{watcher} &middot; updated {when} &middot; reloads every 5 min</div>
<div class="tbl"><table>
<tr><th class="l">Bird</th><th class="l">Watcher</th><th>Song today</th><th>First song</th><th>Last song</th>
<th>Files today</th><th>Newest file</th><th>Waiting</th><th>Errors today</th><th>Song, last 7 days</th><th></th></tr>
{''.join(rows)}
</table></div>
<p class="note">Song today = summed song bouts since the day start (as in the reports). Dot: green = a new file within
each bird's stale time (watch.stale_minutes), amber = within 3x, red = longer or an error, grey = disabled.
Click a bird for its reports.</p>"""
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="300">
<title>ChirpWatcher station</title>
<style>{CSS}
.dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:8px; }}
td {{ vertical-align:middle; }}
</style></head>
<body><main>{body}</main></body></html>"""
    path = station.index_path
    tmp = path.with_suffix(".tmp")
    tmp.write_text(page, encoding="utf-8")
    os.replace(tmp, path)
    return path
