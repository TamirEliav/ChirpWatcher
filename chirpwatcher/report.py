"""Static HTML reports: one page per day plus an overview across days.

Pages share one ``plotly.min.js`` in the reports folder, so they work offline
and stay small. Open ``<output_dir>/reports/index.html`` in any browser.
"""
from __future__ import annotations

import datetime as dt
import html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SONG_C, CALL_C, SKIP_C, PEND_C, UNSC_C = "#d1495b", "#4f8fc0", "#c0c5c9", "#e8c547", "#9b7fc4"
STATUS_ORDER = [("song", SONG_C), ("calls only", CALL_C), ("no bird sound", SKIP_C),
                ("unscored", UNSC_C), ("pending", PEND_C)]


def _threshold(cfg, df: pd.DataFrame) -> float:
    from chirpwatcher.song import DEFAULT_THRESHOLDS
    if cfg["song"].get("threshold") is not None:
        return float(cfg["song"]["threshold"])
    tags = " ".join(df["t2_model"].dropna().unique())
    method = "reference" if "+ref" in tags else ("trained" if "+head" in tags else "zero_shot")
    return DEFAULT_THRESHOLDS[method]

CSS = """
:root { --bg:#fafafa; --fg:#1d1f21; --muted:#6b7177; --card:#fff; --line:#e3e5e8; --accent:#d1495b; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#16181b; --fg:#e6e6e6; --muted:#9aa0a6; --card:#1f2226; --line:#30343a; --accent:#ff6b7d; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg);
       font:14px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width:1200px; margin:0 auto; padding:20px 16px 60px; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:17px; margin:28px 0 8px; }
.sub { color:var(--muted); margin-bottom:16px; }
.warn { border:1px solid #d9a400; background:rgba(217,164,0,.12); border-radius:8px; padding:8px 12px; margin:10px 0; }
nav a { margin-right:14px; color:var(--accent); text-decoration:none; }
.cards { display:grid; grid-template-columns:repeat(auto-fill,minmax(170px,1fr)); gap:10px; margin:14px 0; }
.card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px 12px; }
.card .v { font-size:22px; font-weight:600; } .card .k { color:var(--muted); font-size:12px; }
.fig { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:6px; margin:10px 0; }
.tbl { overflow-x:auto; }
table { border-collapse:collapse; width:100%; background:var(--card); font-size:13px; }
th, td { border-bottom:1px solid var(--line); padding:5px 8px; text-align:right; white-space:nowrap; }
th:first-child, td:first-child, td.l, th.l { text-align:left; }
th { color:var(--muted); font-weight:600; }
a { color:var(--accent); }
.note { color:var(--muted); font-size:12px; }
"""


def _page(title: str, body: str) -> str:
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<script src="plotly.min.js"></script>
<style>{CSS}</style></head>
<body><main>{body}</main></body></html>"""


def _fig_html(fig: go.Figure) -> str:
    # Transparent backgrounds + mid-grey text/grid read well in both light and dark mode.
    grid = "rgba(128,128,128,0.25)"
    fig.update_layout(template="plotly_white", margin=dict(l=50, r=20, t=50, b=40),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(size=12, color="#8a9097"))
    fig.update_xaxes(gridcolor=grid, zerolinecolor=grid, linecolor=grid)
    fig.update_yaxes(gridcolor=grid, zerolinecolor=grid, linecolor=grid)
    fig.update_annotations(font_color="#8a9097")
    return '<div class="fig">' + fig.to_html(full_html=False, include_plotlyjs=False,
                                             config={"displaylogo": False}) + "</div>"


def _cards(items: list[tuple[str, str]]) -> str:
    return '<div class="cards">' + "".join(
        f'<div class="card"><div class="v">{html.escape(v)}</div><div class="k">{html.escape(k)}</div></div>'
        for k, v in items) + "</div>"


def _fmt_min(sec: float) -> str:
    sec = float(sec or 0)
    return f"{sec / 60:.1f} min" if sec < 3600 else f"{sec / 3600:.1f} h"


def _prepare(df: pd.DataFrame, day_start_hour: int) -> pd.DataFrame:
    df = df[df["rec_time"].notna()].copy()
    shifted = df["rec_time"] - pd.Timedelta(hours=day_start_hour)
    df["day"] = shifted.dt.date
    df["hour"] = df["rec_time"].dt.hour
    df["tod"] = df["rec_time"].dt.hour + df["rec_time"].dt.minute / 60 + df["rec_time"].dt.second / 3600
    done = df["t2_done"] == 1
    df["status"] = np.select(
        [df["is_song"] == 1,
         done & (df["t2_skipped"] == 1),
         done & df["is_song"].isna(),
         done & (df["vocal_windows"].fillna(0) > 0),
         done],
        ["song", "no bird sound", "unscored", "calls only", "no bird sound"], default="pending")
    df["song_sec"] = df["song_sec"].fillna(0.0)
    df["duration"] = df["duration"].fillna(0.0)
    return df


def _summary_table(df: pd.DataFrame, link_days: bool = False) -> str:
    g = df.groupby(["day", "source"] if link_days else ["source"])
    rows = []
    for key, d in g:
        song = d[d["status"] == "song"]
        day, src = (key if link_days else (None, key[0] if isinstance(key, tuple) else key))
        first = song["rec_time"].min()
        last = song["rec_time"].max()
        rows.append({
            "day": day, "source": src, "files": len(d), "recorded": _fmt_min(d["duration"].sum()),
            "analysed": int((d["t2_done"] == 1).sum()), "song files": len(song),
            "% song": f"{100 * len(song) / max(1, (d['t2_done'] == 1).sum()):.0f}%",
            "song time": _fmt_min(song["song_sec"].sum()),
            "first song": first.strftime("%H:%M") if pd.notna(first) else "-",
            "last song": last.strftime("%H:%M") if pd.notna(last) else "-",
            "clipped": int(d["clipped"].fillna(0).sum()),
            "errors": int(d["error"].notna().sum()),
        })
    cols = (["day"] if link_days else []) + ["source", "files", "recorded", "analysed", "song files",
                                             "% song", "song time", "first song", "last song", "clipped", "errors"]
    head = "".join(f'<th class="{"l" if c in ("day", "source") else ""}">{c}</th>' for c in cols)
    body = ""
    for r in sorted(rows, key=lambda r: (str(r["day"]), str(r["source"])), reverse=link_days):
        cells = []
        for c in cols:
            v = r[c]
            if c == "day":
                v = f'<a href="{v}.html">{v}</a>'
            else:
                v = html.escape(str(v))
            cells.append(f'<td class="{"l" if c in ("day", "source") else ""}">{v}</td>')
        body += "<tr>" + "".join(cells) + "</tr>"
    return f'<div class="tbl"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


# ------------------------------------------------------------------ daily --
def _station_link(cfg) -> str:
    """'All birds' link back to the station page, when this bird belongs to one."""
    idx = getattr(cfg, "station_index", None)
    if not idx:
        return ""
    import os
    reports = cfg.output_dir / "reports"
    try:
        href = Path(os.path.relpath(idx, reports)).as_posix()
    except ValueError:
        href = Path(idx).resolve().as_uri()
    return f'<a href="{html.escape(href)}">All birds</a>'


def _title_name(cfg) -> str:
    return html.escape(cfg.bird) + " &middot; " if getattr(cfg, "bird", None) else ""


def _zero_shot_note(model_tags: str) -> str:
    if "+zs" not in model_tags:
        return ""
    return ('<div class="warn"><b>"Song" here is Perch&#39;s zero-shot species score:</b> it counts any '
            "vocalisation of the species, calls included (for finches it scores calls higher than song). "
            "For real song detection make starter reference clips for each bird (GUI: Tools &gt; "
            '"Make starter reference clips", or <code>chirpwatcher starter-reference</code>).</div>')


def daily_page(df_day: pd.DataFrame, day: dt.date, days: list, cfg, model_tags: str) -> str:
    sources = sorted(df_day["source"].astype(str).unique())
    song = df_day[df_day["status"] == "song"]

    i = days.index(day)
    prev_l = f'<a href="{days[i - 1]}.html">&larr; {days[i - 1]}</a>' if i > 0 else ""
    next_l = f'<a href="{days[i + 1]}.html">{days[i + 1]} &rarr;</a>' if i + 1 < len(days) else ""
    parts = [f'<nav>{_station_link(cfg)}<a href="index.html">Overview</a>{prev_l}{next_l}</nav>',
             f"<h1>{_title_name(cfg)}{day} &middot; {html.escape(', '.join(sources))}</h1>",
             f'<div class="sub">Generated {dt.datetime.now():%Y-%m-%d %H:%M} &middot; model: {html.escape(model_tags)}</div>',
             _zero_shot_note(model_tags)]

    analysed = int((df_day["t2_done"] == 1).sum())
    calls = int((df_day["status"] == "calls only").sum())
    pending = int((df_day["status"] == "pending").sum())
    latest = df_day.loc[df_day["t2_done"] == 1, "rec_time"].max()
    parts.append(_cards([
        ("song files", f"{len(song):,} ({100 * len(song) / max(1, analysed):.0f}%)"),
        ("song time (vocal)", _fmt_min(song["song_sec"].sum())),
        ("first / last song", (f"{song['rec_time'].min():%H:%M} / {song['rec_time'].max():%H:%M}"
                               if len(song) else "-")),
        ("calls-only files", f"{calls:,} ({100 * calls / max(1, analysed):.0f}%)"),
        ("files / recorded", f"{len(df_day):,} / {_fmt_min(df_day['duration'].sum())}"),
        ("analysed up to / pending", f"{latest:%H:%M} / {pending:,}" if pd.notna(latest) else f"- / {pending:,}"),
    ]))
    parts.append("<h2>Per source</h2>" + _summary_table(df_day))

    # Files per hour, stacked by status; one row per source.
    n = len(sources)
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, subplot_titles=sources, vertical_spacing=0.08)
    order = STATUS_ORDER
    for r, src in enumerate(sources, 1):
        d = df_day[df_day["source"].astype(str) == src]
        counts = d.groupby(["hour", "status"]).size().unstack(fill_value=0).reindex(range(24), fill_value=0)
        for st, c in order:
            if st in counts:
                fig.add_bar(x=list(range(24)), y=counts[st], name=st, marker_color=c,
                            legendgroup=st, showlegend=(r == 1), row=r, col=1)
    fig.update_layout(barmode="stack", height=220 * n + 60, title="Files per hour",
                      legend=dict(orientation="h", y=1.08 + 0.02 * n))
    fig.update_xaxes(title_text="hour of day", dtick=2, row=n, col=1)
    parts.append(_fig_html(fig))

    # Song minutes per hour.
    fig = go.Figure()
    for src in sources:
        d = song[song["source"].astype(str) == src]
        m = d.groupby("hour")["song_sec"].sum().reindex(range(24), fill_value=0) / 60
        fig.add_bar(x=list(range(24)), y=m, name=src)
    fig.update_layout(title="Song time per hour (minutes of vocal sound inside song windows)",
                      barmode="group", height=320, xaxis=dict(title="hour of day", dtick=2),
                      yaxis_title="minutes")
    parts.append(_fig_html(fig))

    # Every analysed file: time of day vs. max song score.
    a = df_day[df_day["t2_done"] == 1]
    fig = go.Figure()
    for src in sources:
        d = a[a["source"].astype(str) == src]
        fig.add_scattergl(x=d["rec_time"], y=d["song_score_max"], mode="markers", name=src,
                          marker=dict(size=5, opacity=0.6),
                          text=[Path(p).name for p in d["path"]],
                          hovertemplate="%{text}<br>%{x|%H:%M:%S}<br>score %{y:.2f}<extra></extra>")
    thr = _threshold(cfg, df_day)
    fig.add_hline(y=thr, line_dash="dot", annotation_text=f"threshold {thr}")
    fig.update_layout(title="Max song score per file", height=340, yaxis=dict(range=[-0.02, 1.02], title="score"))
    parts.append(_fig_html(fig))

    # Top song files.
    top = song.sort_values(["song_sec", "song_score_max"], ascending=False).head(int(cfg["report"]["top_n_files"]))
    if len(top):
        rows = "".join(
            f'<tr><td class="l"><a href="{Path(p).as_uri()}">{html.escape(Path(p).name)}</a></td>'
            f'<td class="l">{html.escape(str(s))}</td><td>{t:%H:%M:%S}</td><td>{dur:.1f}</td>'
            f"<td>{ss:.1f}</td><td>{sc:.2f}</td><td>{nw}/{nt}</td></tr>"
            for p, s, t, dur, ss, sc, nw, nt in zip(top["path"], top["source"], top["rec_time"], top["duration"],
                                                    top["song_sec"], top["song_score_max"],
                                                    top["song_windows"].fillna(0).astype(int),
                                                    top["n_windows"].fillna(0).astype(int)))
        parts.append(
            f"<h2>Top {len(top)} song files</h2>"
            '<div class="tbl"><table><thead><tr><th class="l">file</th><th class="l">source</th><th>time</th>'
            "<th>dur (s)</th><th>song (s)</th><th>max score</th><th>song windows</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>"
            '<p class="note">File links open the WAV with your default player (works when the page is opened on '
            "a machine that can see the same path).</p>")
    return _page(f"ChirpWatcher {day}", "".join(parts))


# --------------------------------------------------------------- overview --
def overview_page(df: pd.DataFrame, cfg, model_tags: str) -> str:
    sources = sorted(df["source"].astype(str).unique())
    song = df[df["status"] == "song"]
    days = sorted(df["day"].unique())
    nav = _station_link(cfg)
    parts = [f"<nav>{nav}</nav>" if nav else "", f"<h1>{_title_name(cfg)}ChirpWatcher overview</h1>",
             f'<div class="sub">{days[0]} &ndash; {days[-1]} &middot; {len(days)} days &middot; '
             f"{html.escape(', '.join(sources))} &middot; generated {dt.datetime.now():%Y-%m-%d %H:%M} "
             f"&middot; model: {html.escape(model_tags)}</div>", _zero_shot_note(model_tags)]
    parts.append(_cards([
        ("files", f"{len(df):,}"), ("recorded", _fmt_min(df["duration"].sum())),
        ("song files", f"{len(song):,}"), ("song time (vocal)", _fmt_min(song["song_sec"].sum())),
        ("pending", f"{int((df['status'] == 'pending').sum()):,}"),
        ("errors", f"{int(df['error'].notna().sum()):,}"),
    ]))

    # Daily totals.
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        subplot_titles=("Recorded per day (hours of audio)", "Song per day (minutes of vocal sound)"))
    for src in sources:
        d = df[df["source"].astype(str) == src]
        rec = d.groupby("day")["duration"].sum() / 3600
        sng = d[d["status"] == "song"].groupby("day")["song_sec"].sum().reindex(rec.index, fill_value=0) / 60
        fig.add_scatter(x=rec.index, y=rec.values, mode="lines+markers", name=f"{src} recorded",
                        legendgroup=src, row=1, col=1)
        fig.add_scatter(x=sng.index, y=sng.values, mode="lines+markers", name=f"{src} song",
                        legendgroup=src, row=2, col=1)
    fig.update_layout(height=520)
    parts.append(_fig_html(fig))

    # Heatmaps day x hour, per source.
    for src in sources:
        d = df[df["source"].astype(str) == src]
        cnt = d.groupby(["day", "hour"]).size().unstack(fill_value=0).reindex(columns=range(24), fill_value=0)
        sm = (d[d["status"] == "song"].groupby(["day", "hour"])["song_sec"].sum().unstack(fill_value=0)
              .reindex(index=cnt.index, columns=range(24), fill_value=0) / 60)
        fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.14,
                            subplot_titles=(f"{src}: files per hour", f"{src}: song minutes per hour"))
        ylab = [str(x) for x in cnt.index]
        fig.add_heatmap(z=cnt.values, x=list(range(24)), y=ylab, colorscale="Blues", row=1, col=1,
                        colorbar=dict(x=0.44, len=0.9, thickness=12), hovertemplate="%{y} %{x}:00<br>%{z} files<extra></extra>")
        fig.add_heatmap(z=sm.values, x=list(range(24)), y=ylab, colorscale="Reds", row=1, col=2,
                        colorbar=dict(thickness=12),
                        hovertemplate="%{y} %{x}:00<br>%{z:.1f} min song<extra></extra>")
        fig.update_xaxes(title_text="hour of day", dtick=2)
        fig.update_yaxes(autorange="reversed", type="category", row=1, col=1)
        fig.update_layout(height=max(300, 16 * len(ylab) + 120))
        parts.append(_fig_html(fig))

    # Raster: each song file as a dot (date vs time of day).
    fig = go.Figure()
    for src in sources:
        d = song[song["source"].astype(str) == src]
        fig.add_scattergl(x=pd.to_datetime(d["day"]), y=d["tod"], mode="markers", name=src,
                          marker=dict(size=4, opacity=0.5),
                          text=[Path(p).name for p in d["path"]],
                          hovertemplate="%{text}<extra></extra>")
    fig.update_layout(title="Song raster (one dot per song file)", height=420,
                      yaxis=dict(title="time of day (h)", range=[24, 0], dtick=2),
                      xaxis=dict(title="day", type="date", tickformat="%Y-%m-%d", dtick=86400000,
                                 range=[pd.Timestamp(days[0]) - pd.Timedelta(days=1),
                                        pd.Timestamp(days[-1]) + pd.Timedelta(days=1)]))
    parts.append(_fig_html(fig))

    parts.append("<h2>Days</h2>" + _summary_table(df, link_days=True))
    return _page("ChirpWatcher overview", "".join(parts))


# ------------------------------------------------------------------ write --
def write_reports(cfg, store, only_days: set | None = None, overview: bool = True) -> Path:
    out = cfg.output_dir / "reports"
    out.mkdir(parents=True, exist_ok=True)
    js = out / "plotly.min.js"
    if not js.exists():
        from plotly.offline import get_plotlyjs
        js.write_text(get_plotlyjs(), encoding="utf-8")

    df = store.files_df()
    if df.empty:
        print("[report] no files in the database yet")
        return out
    df = _prepare(df, int(cfg["report"]["day_start_hour"]))
    tags = ", ".join(sorted(t for t in df["t2_model"].dropna().unique())) or "none"
    days = sorted(df["day"].unique())
    for day in days:
        if only_days is not None and day not in only_days:
            continue
        (out / f"{day}.html").write_text(daily_page(df[df["day"] == day], day, days, cfg, tags), encoding="utf-8")
    if overview or not (out / "index.html").exists():
        (out / "index.html").write_text(overview_page(df, cfg, tags), encoding="utf-8")
    return out
