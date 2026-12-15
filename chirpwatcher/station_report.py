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
from chirpwatcher.report import CSS, THEME_JS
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


def bird_summary(cfg, n_days: int = 7, curves: bool = False) -> dict:
    """Today's numbers and the last n_days of song for one bird (read-only). Also today's song so far
    against the usual by now (`curves`: with the curves for a plot)."""
    db = cfg.db_path
    shift = int(cfg["report"]["day_start_hour"])
    out = {"files_today": 0, "song_sec_today": 0.0, "first_song": None, "last_song": None, "errors_today": 0,
           "pending": 0, "newest_mtime": None, "newest_rec": None, "days": [], "day_rows": [], "total_files": 0,
           "usual": None, "usual_color": MUTED_C, "usual_text": "no usual yet", "so_far": None,
           "model": {"ready": False, "p": None, "n_days": 0, "why": "no database yet"}, "model_band": None}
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
        sf = song_so_far(con, shift)
        con.close()
        out["so_far"] = sf if curves else {k: v for k, v in sf.items() if not k.startswith(("curve", "grid"))}
        out["usual"] = sf["usual"]
        out["usual_color"], out["usual_text"] = usual_level(sf["so_far"], sf["usual"])
        try:  # the statistical way (songmodel): learned once a day, today judged now
            from chirpwatcher import songmodel
            a = cfg.get("alerts") or {}
            m = songmodel.model_for(db, shift, sf["today"], a.get("song_half_life_days") or 7,
                                    a.get("song_adapt") or "up")
            out["model"] = songmodel.judge(m, sf["so_far"], sf["now_s"], judge_from(a))
            if curves and m is not None:
                out["model_band"] = getattr(m, "band_curves", None)
        except Exception as err:  # never let the model take the summary down
            out["model"] = {"ready": False, "p": None, "n_days": 0, "why": f"failed ({type(err).__name__})"}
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


USUAL_DAYS = 7          # "usual by now" = median of this many days before today at the same time of day


def _song_times(con, shift: int, start: dt.datetime) -> dict:
    """Song bouts since `start`, per day: (seconds since the day start at each bout's end, durations)."""
    import numpy as np
    try:
        rows = con.execute("SELECT f.rec_time, b.onset, b.offset FROM bouts b JOIN files f ON f.path = b.path "
                           "WHERE f.is_song = 1 AND f.rec_time >= ?", (start.isoformat(sep=" "),)).fetchall()
    except sqlite3.Error:
        return {}
    out: dict = {}
    for rt, on, off in rows:
        try:
            t = dt.datetime.fromisoformat(str(rt)) + dt.timedelta(seconds=float(off))
        except (TypeError, ValueError):
            continue
        t0 = t - dt.timedelta(hours=shift)
        out.setdefault(t0.date(), []).append(((t0 - dt.datetime.combine(t0.date(), dt.time())).total_seconds(),
                                             float(off) - float(on)))
    return {d: (np.array([a for a, _ in v]), np.array([b for _, b in v])) for d, v in out.items()}


def judge_from(a: dict) -> float:
    """alerts.song_judge_from_percent as a fraction (the model's default if unset)."""
    from chirpwatcher import songmodel
    v = a.get("song_judge_from_percent")
    return songmodel.JUDGE_FROM if v is None else float(v) / 100


def model_level(j: dict | None) -> tuple[str, str]:
    """(colour, words) for today against the song model (songmodel.judge)."""
    from chirpwatcher import songmodel
    j = j or {}
    if not j.get("ready"):
        return MUTED_C, "model: not yet"
    p = j.get("p")
    if p is None:
        return MUTED_C, "too early to judge"
    return (BAD_C if p < 0.01 else WARN_C if p < 0.05 else OK_C), f"p {songmodel.fmt_p(p)}, {songmodel.p_words(p)}"


def usual_level(today: float, usual: float | None) -> tuple[str, str]:
    """(colour, words) for song so far today against the usual by now."""
    if usual is None:
        return MUTED_C, "no usual yet"
    if usual < 60:          # usually (almost) no song by this time of day
        return OK_C, "usually quiet by now"
    r = today / usual
    return (OK_C if r >= 0.7 else WARN_C if r >= 0.35 else BAD_C), f"{100 * r:.0f}% of usual"


def song_so_far(con, shift: int, now: dt.datetime | None = None, n_days: int = USUAL_DAYS) -> dict:
    """Today's song so far, the usual by now (median of the n_days before at the same time of day),
    and both as curves on a 5-minute grid (minutes) for the station page."""
    import numpy as np
    now = now or dt.datetime.now()
    t0 = now - dt.timedelta(hours=shift)
    today = t0.date()
    now_s = (t0 - dt.datetime.combine(today, dt.time())).total_seconds()
    start = dt.datetime.combine(today - dt.timedelta(days=n_days), dt.time()) + dt.timedelta(hours=shift)
    per = _song_times(con, shift, start)
    try:
        rec_days = {dt.date.fromisoformat(d) for (d,) in con.execute(
            "SELECT DISTINCT date(rec_time, ?) FROM files WHERE rec_time >= ?",
            (f"-{shift} hours", start.isoformat(sep=" "))).fetchall() if d}
    except sqlite3.Error:
        rec_days = set()
    grid = np.arange(0, 86400 + 1, 300.0)

    def cum(day, upto):
        if day not in per:
            return np.zeros(len(upto))
        e, w = per[day]
        o = np.argsort(e)
        c = np.concatenate([[0.0], np.cumsum(w[o])])
        return c[np.searchsorted(e[o], upto, side="right")]
    prev = [today - dt.timedelta(days=k) for k in range(1, n_days + 1)]
    prev = [d for d in prev if d in rec_days]
    so_far = float(cum(today, np.array([now_s]))[0])
    usual = float(np.median([cum(d, np.array([now_s]))[0] for d in prev])) if len(prev) >= 3 else None
    usual_day = float(np.median([cum(d, np.array([86400.0]))[0] for d in prev])) if len(prev) >= 3 else None
    g_now = grid[grid <= now_s]
    curve_usual = (np.median([cum(d, grid) for d in prev], axis=0) / 60).round(2).tolist() if len(prev) >= 3 else []
    return {"today": today, "now_s": now_s, "so_far": so_far, "usual": usual, "usual_day": usual_day, "n_usual": len(prev),
            "grid_min": (grid / 60).tolist(), "curve_today": (cum(today, g_now) / 60).round(2).tolist(),
            "curve_usual": curve_usual}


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


STATION_CSS = """
.dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:8px; }
td { vertical-align:middle; }
.bcards { display:grid; grid-template-columns:repeat(auto-fill, minmax(250px, 1fr)); gap:10px; margin:12px 0; }
.bcard { background:var(--card); border:1px solid var(--line); border-left-width:5px; border-radius:8px;
         padding:9px 12px; }
.bcard .big { font-size:24px; font-weight:700; margin:4px 0 0; }
.bcard .bar { height:6px; border-radius:3px; background:rgba(128,128,128,.2); margin:5px 0 6px; overflow:hidden; }
.bcard .bar span { display:block; height:100%; }
.bcard .al { color:#c0392b; font-size:12px; margin-top:4px; }
"""


def _rgba(color: str, alpha: float) -> str:
    c = color.lstrip("#")
    if len(c) != 6:
        return color
    return f"rgba({int(c[0:2], 16)},{int(c[2:4], 16)},{int(c[4:6], 16)},{alpha})"


def _bird_colors(n: int) -> list:
    from chirpwatcher.report import CLUSTER_COLORS
    return [CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i in range(n)]


def _card(name: str, link: str, species: str, s: dict, dot: str, age_txt: str, enabled: bool,
          alerts: list[str]) -> str:
    sf = s.get("so_far") or {}
    so_far = (sf.get("so_far") or 0) / 60
    usual = s.get("usual")
    pct = 0 if not usual else min(100.0, 100 * so_far * 60 / usual)
    col = s.get("usual_color", MUTED_C) if enabled else MUTED_C
    usual_txt = (f"{html.escape(s.get('usual_text', ''))} (usual by now {usual / 60:.1f} min)" if usual is not None
                 else "not enough days for a usual yet")
    mcol, mtxt = model_level(s.get("model"))
    j = s.get("model") or {}
    if j.get("ready") and j.get("lo") is not None:
        mtxt += f" (expected {j['expected'] / 60:.1f} min, 90%: {j['lo'] / 60:.1f}-{j['hi'] / 60:.1f})"
    elif j.get("ready"):
        mtxt += f" (expected {j['expected'] / 60:.1f} min)"
    mcol = mcol if enabled else MUTED_C
    al = "".join(f'<div class="al">&#9888; {html.escape(a)}</div>' for a in alerts)
    return (f'<div class="bcard" style="border-left-color:{dot}">'
            f'<div><span class="dot" style="background:{dot}"></span><a href="{link}"><b>{html.escape(name)}</b></a>'
            f' <span class="note">{html.escape(species)}</span></div>'
            f'<div class="big">{so_far:.1f} <span class="note">min song today</span></div>'
            f'<div style="color:{col}; font-size:13px">{usual_txt}</div>'
            f'<div style="color:{mcol}; font-size:13px">model: {html.escape(mtxt)}</div>'
            f'<div class="bar"><span style="width:{pct:.0f}%; background:{col}"></span></div>'
            f'<div class="note">newest file {age_txt} &middot; {s["files_today"]:,} files today &middot; '
            f'{s["errors_today"]} errors</div>{al}</div>')


def _station_figs(birds: list[tuple[str, dict, int]]) -> str:
    """Birds side by side: song per day (last 30 days), and song so far today with each bird's usual."""
    import pandas as pd
    import plotly.graph_objects as go
    from chirpwatcher.report import TOD0, _fig_html
    if not birds:
        return ""
    colors = _bird_colors(len(birds))
    f1 = go.Figure()
    for (name, s, _), c in zip(birds, colors):
        days = s["days"]
        f1.add_scatter(x=[str(d) for d, _ in days], y=[round(v / 60, 2) for _, v in days], mode="lines+markers",
                       name=name, line=dict(color=c, width=2), marker=dict(size=5),
                       hovertemplate=name + " · %{x|%b %d}: %{y:.1f} min<extra></extra>")
    f1.update_layout(title=dict(text="Song per day, last 30 days (minutes)", y=0.97), height=360,
                     xaxis=dict(type="date", tickformat="%b %d"), yaxis=dict(rangemode="tozero", title="min song"),
                     legend=dict(orientation="h", y=-0.15))
    f2 = go.Figure()
    for (name, s, shift), c in zip(birds, colors):
        sf = s.get("so_far") or {}
        grid = sf.get("grid_min") or []
        x = [(TOD0 + pd.Timedelta(hours=shift) + pd.Timedelta(minutes=m)).strftime("%Y-%m-%d %H:%M") for m in grid]
        band = s.get("model_band")
        if band:
            bx = [(TOD0 + pd.Timedelta(hours=shift) + pd.Timedelta(minutes=m)).strftime("%Y-%m-%d %H:%M")
                  for m in band["grid_min"]]
            f2.add_scatter(x=bx, y=band["hi"], mode="lines", line=dict(width=0, color=c), legendgroup=name,
                           showlegend=False, hoverinfo="skip")
            f2.add_scatter(x=bx, y=band["lo"], mode="lines", line=dict(width=0, color=c), fill="tonexty",
                           fillcolor=_rgba(c, 0.13), legendgroup=name, name=f"{name}: model 90% range",
                           customdata=list(zip(band["mean"], band["hi"])),
                           hovertemplate=name + " model by %{x|%H:%M}: expected %{customdata[0]:.1f} min, "
                                                "90% %{y:.1f}-%{customdata[1]:.1f}<extra></extra>")
        if sf.get("curve_usual"):
            f2.add_scatter(x=x, y=sf["curve_usual"], mode="lines", name=f"{name}: usual", legendgroup=name,
                           line=dict(color=c, width=1.2, dash="dot"),
                           hovertemplate=name + " usual by %{x|%H:%M}: %{y:.1f} min<extra></extra>")
        ct = sf.get("curve_today") or []
        if ct:
            f2.add_scatter(x=x[:len(ct)], y=ct, mode="lines", name=f"{name}: today", legendgroup=name,
                           line=dict(color=c, width=2.6),
                           hovertemplate=name + " today by %{x|%H:%M}: %{y:.1f} min<extra></extra>")
    f2.update_layout(title=dict(text="Song so far today (solid) against each bird's usual (dotted: median of the "
                                     "7 days before; shaded: the model's 90% range)", y=0.97), height=380,
                     xaxis=dict(type="date", tickformat="%H:%M", title="time of day",
                                range=[TOD0, TOD0 + pd.Timedelta(days=1)]),
                     yaxis=dict(rangemode="tozero", title="min song"), legend=dict(orientation="h", y=-0.2))
    return "<h2>Birds side by side</h2>" + _fig_html(f2, top=50) + _fig_html(f1, top=50)


def _plotly_js(out_dir: Path):
    js = out_dir / "plotly.min.js"
    if not js.exists():
        from plotly.offline import get_plotlyjs
        js.write_text(get_plotlyjs(), encoding="utf-8")


def write_station_index(station: Station) -> Path:
    out_dir = station.root_dir
    from chirpwatcher import guard
    guard.refuse(out_dir, what="write the station page in")
    out_dir.mkdir(parents=True, exist_ok=True)
    st = runtime.read_status(out_dir)
    running = runtime.running_watcher(out_dir) is not None
    live = st.get("birds") or {}
    rows, cards, side = [], [], []
    from chirpwatcher import alerts as alerts_mod
    active = alerts_mod.active(out_dir)
    for b in station.birds:
        cfg = station.config_for(b)
        s = bird_summary(cfg, n_days=30, curves=True)
        shift = int(cfg["report"]["day_start_hour"])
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
            f'<td>{_spark(s["days"][-7:])}</td>'
            f'<td class="l">{"<a href=" + chr(34) + _href(day_page, out_dir) + chr(34) + ">today</a>" if day_page.exists() else ""}</td>'
            "</tr>")
        cards.append(_card(b["name"], link, str(species), s, dot, age_txt, enabled, active.get(b["name"], [])))
        if enabled:
            side.append((b["name"], s, shift))
    when = f"{dt.datetime.now():%Y-%m-%d %H:%M}"
    watcher = (f'<span style="color:{OK_C}">&#9679; watcher running</span>' if running
               else f'<span style="color:{MUTED_C}">&#9675; watcher not running</span>')
    body = f"""<h1>ChirpWatcher &middot; {len(station.birds)} birds</h1>
<div class="sub">{watcher} &middot; updated {when} &middot; reloads every 5 min</div>
<div class="bcards">{''.join(cards)}</div>
<p class="note">Bar: song so far today against the bird's usual by this time of day (median of the 7 days before):
green = at least 70%, amber = 35-70%, red = less. &#9888; = an active alert (see Settings &gt; Alerts).</p>
<div class="tbl"><table>
<tr><th class="l">Bird</th><th class="l">Watcher</th><th>Song today</th><th>First song</th><th>Last song</th>
<th>Files today</th><th>Newest file</th><th>Waiting</th><th>Errors today</th><th>Song, last 7 days</th><th></th></tr>
{''.join(rows)}
</table></div>
<p class="note">Song today = summed song bouts since the day start (as in the reports). Dot: green = a new file within
each bird's stale time (watch.stale_minutes), amber = within 3x, red = longer or an error, grey = disabled.
Click a bird for its reports.</p>
{_station_figs(side)}"""
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="300">
<title>ChirpWatcher station</title>
<script>{THEME_JS}</script>
<script src="plotly.min.js"></script>
<style>{CSS}{STATION_CSS}</style></head>
<body><main>{body}</main></body></html>"""
    path = station.index_path
    _plotly_js(path.parent)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(page, encoding="utf-8")
    os.replace(tmp, path)
    return path
