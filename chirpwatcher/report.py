"""Static HTML reports: one page per day plus an overview across days.

Song is reported three ways: song files (files with any song window), song
bouts (renditions: runs of song sound, see features.song_bouts) and song time
(summed bout durations). Bout-based numbers do not depend on how long the
recorder's files are.

Pages share one ``plotly.min.js`` in the reports folder, so they work offline
and stay small. Open ``<output_dir>/reports/index.html`` in any browser.
"""
from __future__ import annotations

import datetime as dt
import html
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chirpwatcher.examples import GALLERY_CSS, GALLERY_JS, best_per_day, gallery, pick_examples

SONG_C, CALL_C, SKIP_C, PEND_C, UNSC_C = "#d1495b", "#4f8fc0", "#c0c5c9", "#e8c547", "#9b7fc4"
STATUS_ORDER = [("song", SONG_C), ("calls only", CALL_C), ("no bird sound", SKIP_C),
                ("unscored", UNSC_C), ("pending", PEND_C)]


def _threshold(cfg, df: pd.DataFrame) -> float:
    from chirpwatcher.song import default_threshold
    if cfg["song"].get("threshold") is not None:
        return float(cfg["song"]["threshold"])
    tags = " ".join(df["t2_model"].dropna().unique())
    return default_threshold(tags)

# Light or dark: THEME_JS (in each page's <head>) sets <html data-theme> to "light" or "dark" before the
# page is drawn: the reader's choice (the switch in the corner, remembered in the browser) or, on
# "auto", the system's (prefers-color-scheme), followed live.
CSS = """
:root { --bg:#fafafa; --fg:#1d1f21; --muted:#6b7177; --card:#fff; --line:#e3e5e8; --accent:#d1495b;
        --spec-bg:#fff; color-scheme:light; }
:root[data-theme=dark] { --bg:#16181b; --fg:#e6e6e6; --muted:#9aa0a6; --card:#1f2226; --line:#30343a;
        --accent:#ff6b7d; --spec-bg:#1a1a1a; color-scheme:dark; }
/* greyscale spectrograms (white paper, dark ink) become dark paper, light ink */
:root[data-theme=dark] img[src^="examples/"], :root[data-theme=dark] img[src^="data:image/png"] { filter:invert(.9); }
#cwtheme { position:fixed; top:8px; right:10px; z-index:50; font:13px/1 system-ui, sans-serif; cursor:pointer;
           background:var(--card); color:var(--muted); border:1px solid var(--line); border-radius:14px; padding:5px 9px; }
#cwtheme:hover { color:var(--fg); border-color:var(--muted); }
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
.refbar { display:flex; flex-wrap:wrap; gap:6px 14px; align-items:center; background:var(--card);
          border:1px solid var(--line); border-radius:8px; padding:6px 10px; margin:8px 0 4px; font-size:13px; }
.refbar input[type=date], .refbar input[type=text] { font:inherit; background:var(--bg); color:var(--fg);
          border:1px solid var(--line); border-radius:4px; padding:1px 4px; }
.refbar button { font:inherit; font-size:12px; }
.dn { color:var(--muted); font-weight:normal; }
"""

THEME_JS = """
(() => {
  const K = 'cw-theme', root = document.documentElement, mq = matchMedia('(prefers-color-scheme: dark)');
  const mode = () => { try { return localStorage.getItem(K) || 'auto'; } catch (e) { return 'auto'; } };
  const apply = () => { const m = mode(); root.dataset.theme = m === 'auto' ? (mq.matches ? 'dark' : 'light') : m;
                        root.dataset.themeMode = m; label(); plots(); };
  // Heatmaps: their colour scales run from pale (little) to strong (much); on a dark page nothing is
  // the page's own colour and the colours are turned around, so more is lighter. Also after a
  // chart's own buttons change the scale.
  const flip = cs => {
    const c = cs.map(s => s[1]).reverse(), n = c.length;
    const bg = getComputedStyle(root).getPropertyValue('--card').trim() || '#1f2226';
    return [[0, bg]].concat(c.map((x, i) => [0.3 + 0.7 * i / Math.max(1, n - 1), x]));
  };
  const one = gd => {
    const dk = root.dataset.theme === 'dark', idx = [], val = [];
    (gd.data || []).forEach((t, i) => {
      if (!['heatmap', 'histogram2d', 'contour'].includes(t.type) || !Array.isArray(t.colorscale)) return;
      const now = JSON.stringify(t.colorscale);
      if (now !== t._cwOut) t._cwLight = t.colorscale;  // set by the page (or a button): the light scale
      const want = dk ? flip(t._cwLight) : t._cwLight, w = JSON.stringify(want);
      t._cwOut = w;
      if (w !== now) { idx.push(i); val.push(want); }
    });
    if (idx.length) { gd._cwBusy = true; Plotly.restyle(gd, {colorscale: val}, idx).then(() => { gd._cwBusy = false; }); }
  };
  const plots = () => {
    if (!window.Plotly) return;
    document.querySelectorAll('.js-plotly-plot').forEach(gd => {
      if (!gd._cwHooked && gd.on) {
        gd._cwHooked = true;
        gd.on('plotly_restyle', () => { if (!gd._cwBusy) setTimeout(() => one(gd), 0); });
      }
      one(gd);
    });
  };
  addEventListener('load', plots);
  const NAMES = {auto: '&#9680; auto', light: '&#9788; light', dark: '&#9790; dark'};
  const label = () => { const b = document.getElementById('cwtheme');
    if (b) { b.innerHTML = NAMES[mode()]; b.title = 'Light or dark page (auto: as the system). Click to change; remembered in this browser.'; } };
  apply();
  (mq.addEventListener ? mq.addEventListener('change', apply) : mq.addListener(apply));
  addEventListener('storage', e => { if (e.key === K) apply(); });  // other tabs
  addEventListener('DOMContentLoaded', () => {
    const b = document.createElement('button'); b.id = 'cwtheme'; b.type = 'button';
    b.onclick = () => { const order = ['auto', 'light', 'dark'], m = order[(order.indexOf(mode()) + 1) % 3];
                        try { localStorage.setItem(K, m); } catch (e) {} apply(); };
    document.body.appendChild(b); label();
  });
})();
"""


# Contents of a long page (the overview): built in the page from its <section class="cwsec">
# (heading = the section) and the [data-toc] marks inside (panels; data-lv 2 = under a sub-heading).
# Wide screens: a sidebar on the left; narrow ones: a "Contents" button. The current place is
# highlighted while scrolling; each section folds away (remembered in the browser).
TOC_CSS = """
.cwsec, [data-toc] { scroll-margin-top:52px; }
.cwa { display:block; height:0; }
.cwsec > h2 { display:flex; align-items:baseline; gap:10px; border-bottom:1px solid var(--line); padding-bottom:4px; }
.cwfold { margin-left:auto; font:inherit; font-size:12px; font-weight:normal; color:var(--muted); background:none;
          border:1px solid var(--line); border-radius:12px; padding:0 9px; cursor:pointer; }
.cwfold:hover { color:var(--fg); border-color:var(--muted); }
.cwfold::before { content:"▾ hide"; }
.cwsec.folded > h2 .cwfold::before { content:"▸ show"; }
.cwsec.folded > h2 { color:var(--muted); }
.cwsec.folded > :not(h2) { display:none !important; }
#cwtoc { position:fixed; top:0; left:0; bottom:0; width:236px; overflow-y:auto; z-index:15; padding:12px 8px 40px 12px;
         background:var(--card); border-right:1px solid var(--line); font-size:13px; line-height:1.3; }
#cwtoc .th { display:flex; align-items:baseline; justify-content:space-between; margin:0 4px 6px 6px; }
#cwtoc .th button { font:inherit; font-size:11px; color:var(--muted); background:none; border:0; cursor:pointer; padding:0 3px; }
#cwtoc .th button:hover { color:var(--fg); text-decoration:underline; }
#cwtoc ol { list-style:none; margin:0; padding:0; }
#cwtoc a { display:block; color:var(--fg); text-decoration:none; padding:3px 6px; border-radius:4px;
           border-left:2px solid transparent; }
#cwtoc a:hover { background:rgba(128,128,128,.13); }
#cwtoc li.l0 { margin-top:7px; } #cwtoc li.l0 > a { font-weight:600; }
#cwtoc li.l1 > a { padding-left:16px; color:var(--muted); }
#cwtoc li.l2 > a { padding-left:28px; color:var(--muted); font-size:12px; }
#cwtoc a.in { color:var(--fg); }
#cwtoc a.on { color:var(--accent); border-left-color:var(--accent); background:rgba(209,73,91,.09); }
#cwtoc li.folded > a { color:var(--muted); font-weight:normal; }
#cwtoc li.folded > a::after { content:"  (hidden)"; font-size:11px; }
#cwtoc li.folded > ol { display:none; }
#cwtoc a.top { color:var(--muted); font-size:12px; }
#cwtocbtn { display:none; }
@media (min-width:1360px) { body.hastoc { padding-left:236px; } }
@media (max-width:1359px) {
  #cwtoc { display:none; top:auto; left:auto; right:14px; bottom:62px; width:min(300px, 88vw); max-height:72vh;
           border:1px solid var(--line); border-radius:10px; box-shadow:0 10px 30px rgba(0,0,0,.3); }
  body.tocopen #cwtoc { display:block; }
  #cwtocbtn { display:block; position:fixed; right:14px; bottom:14px; z-index:16; font:inherit; font-size:13px;
              font-weight:600; color:var(--fg); background:var(--card); border:1px solid var(--line); border-radius:18px;
              padding:6px 14px; box-shadow:0 4px 14px rgba(0,0,0,.25); cursor:pointer; }
}
@media print { #cwtoc, #cwtocbtn, .cwfold { display:none !important; } body.hastoc { padding-left:0; } }
"""

TOC_JS = r"""
(function () {
  const secs = Array.from(document.querySelectorAll('section.cwsec'));
  if (!secs.length) return;
  const KEY = 'chirpwatcher.fold';
  let folded = {};
  try { folded = JSON.parse(localStorage.getItem(KEY) || '{}') || {}; } catch (e) { folded = {}; }
  const nav = document.createElement('nav'); nav.id = 'cwtoc'; nav.setAttribute('aria-label', 'Contents');
  nav.innerHTML = '<div class="th"><b>Contents</b><span><button type="button" data-a="1" title="Fold every section">' +
    'fold all</button><button type="button" data-a="0" title="Show every section">show all</button></span></div>' +
    '<a class="top" href="#">&uarr; top of the page</a><ol></ol>';
  const ol = nav.querySelector('ol'), items = [];  // {el, a, sec}
  const resize = s => s.querySelectorAll('.js-plotly-plot').forEach(gd => { try { Plotly.Plots.resize(gd); } catch (e) {} });
  const setFold = (s, f, li) => {
    s.classList.toggle('folded', f); li.classList.toggle('folded', f);
    if (f) folded[s.id] = 1; else delete folded[s.id];
    try { localStorage.setItem(KEY, JSON.stringify(folded)); } catch (e) {}
    if (!f) requestAnimationFrame(() => resize(s));
    spy();
  };
  secs.forEach(s => {
    const h = s.querySelector(':scope > h2');
    if (!h) return;
    const li = document.createElement('li'); li.className = 'l0';
    const a = document.createElement('a'); a.href = '#' + s.id; a.textContent = h.textContent.trim();
    li.appendChild(a); ol.appendChild(li); items.push({el: s, a, sec: s, li});
    const marks = s.querySelectorAll('[data-toc]');
    if (marks.length) {
      const sub = document.createElement('ol');
      marks.forEach(m => {
        const l2 = document.createElement('li'); l2.className = 'l' + (m.dataset.lv || 1);
        const a2 = document.createElement('a'); a2.href = '#' + m.id; a2.textContent = m.dataset.toc;
        l2.appendChild(a2); sub.appendChild(l2); items.push({el: m, a: a2, sec: s, li});
      });
      li.appendChild(sub);
    }
    const b = document.createElement('button'); b.type = 'button'; b.className = 'cwfold';
    b.title = 'Hide or show this section (remembered in this browser)';
    b.addEventListener('click', () => setFold(s, !s.classList.contains('folded'), li));
    h.appendChild(b);
    s._li = li;
    if (folded[s.id]) { s.classList.add('folded'); li.classList.add('folded'); }
  });
  nav.querySelectorAll('.th button').forEach(b => b.addEventListener('click', () =>
    secs.forEach(s => s._li && setFold(s, b.dataset.a === '1', s._li))));
  // A link into a hidden section shows it first.
  items.forEach(it => it.a.addEventListener('click', () => {
    if (it.sec.classList.contains('folded')) setFold(it.sec, false, it.li);
    document.body.classList.remove('tocopen');
  }));
  nav.querySelector('.top').addEventListener('click', () => document.body.classList.remove('tocopen'));
  const btn = document.createElement('button'); btn.id = 'cwtocbtn'; btn.type = 'button';
  btn.innerHTML = '&#9776; Contents';
  btn.addEventListener('click', () => document.body.classList.toggle('tocopen'));
  document.addEventListener('keydown', e => { if (e.key === 'Escape') document.body.classList.remove('tocopen'); });
  document.addEventListener('click', e => {
    if (document.body.classList.contains('tocopen') && !nav.contains(e.target) && e.target !== btn)
      document.body.classList.remove('tocopen');
  });
  document.body.appendChild(nav); document.body.appendChild(btn); document.body.classList.add('hastoc');
  // Where are we: the last heading or panel whose top has passed under the bars at the top.
  let cur = null, raf = 0;
  function spy() {
    raf = 0;
    let on = null;
    for (const it of items) {
      if (!it.el.getClientRects().length && it.el !== it.sec) continue;  // inside a hidden section
      if (it.el.getBoundingClientRect().top <= 90) on = it; else break;
    }
    if (on === cur) return;
    if (cur) { cur.a.classList.remove('on'); cur.li.firstChild.classList.remove('in'); }
    cur = on;
    if (!cur) return;
    cur.a.classList.add('on'); cur.li.firstChild.classList.add('in');
    const r = cur.a.getBoundingClientRect(), n = nav.getBoundingClientRect();
    if (r.top < n.top + 40 || r.bottom > n.bottom - 20) nav.scrollTop += r.top - n.top - n.height / 3;
  }
  window.addEventListener('scroll', () => { if (!raf) raf = requestAnimationFrame(spy); }, {passive: true});
  window.addEventListener('load', spy);
  spy();
})();
"""


def _page(title: str, body: str, ref: dict | None = None, bird: str | None = None) -> str:
    script = f"<script>const CW_REF = {json.dumps(ref)};{DAYS_JS}</script>" if ref is not None else ""
    if 'class="ex"' in body or 'id="cwspec"' in body:
        script += f"<script>{GALLERY_JS}</script>"
    if 'id="cwspec"' in body:
        script += f"<script>const CW_BIRD = {json.dumps(bird or '_')};{SPEC_JS}</script>"
    if 'class="cwsec"' in body:
        script += f"<script>{TOC_JS}</script>"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<script>{THEME_JS}</script>
<script src="plotly.min.js"></script>
<style>{CSS}{GALLERY_CSS}{SPEC_CSS}{TOC_CSS}</style></head>
<body><main>{body}</main>{script}</body></html>"""


# ------------------------------------------------- days since a reference --
# Chirp (with a reference date set) saves into <prefix>_<days since ref_date> folders: day_0, dph46, rec_day_12.
DAY_DIR_RE = re.compile(r"^(?P<prefix>[A-Za-z][A-Za-z_\-]*?)[_\-]?(?P<n>\d{1,4})$")


def infer_ref_date(paths, times) -> tuple[dt.date, str] | None:
    """Day 0 and its label from Chirp's day folders: date of each file minus the folder's day number,
    taken when most files agree. None when the recordings are not in such folders."""
    days, prefixes = [], []
    for p, t in zip(paths, times):
        if pd.isna(t):
            continue
        m = DAY_DIR_RE.match(Path(p).parent.name)
        if m:
            days.append(t.date() - dt.timedelta(days=int(m["n"])))
            prefixes.append(m["prefix"].lower())
    if len(days) < max(1, 0.5 * len(paths)):
        return None
    ref, n = pd.Series(days).value_counts().index[0], pd.Series(days).value_counts().iloc[0]
    if n < 0.6 * len(days):
        return None  # folder numbers are not days since one date
    prefix = pd.Series(prefixes).value_counts().index[0]
    return ref, ("dph" if "dph" in prefix else "day")


def day_ref(cfg, df: pd.DataFrame) -> dict:
    """What the pages use for 'days since': the bird's ref_date setting, else Chirp's day folders."""
    rep = cfg["report"]
    label = rep.get("day_label")
    if rep.get("ref_date"):
        from chirpwatcher.station import parse_ref_date
        return {"date": str(parse_ref_date(rep["ref_date"], getattr(cfg, "bird", "") or "")),
                "label": label or "day", "source": "settings", "key": _ref_key(cfg)}
    found = infer_ref_date(df["path"], df["rec_time"])
    if found:
        return {"date": str(found[0]), "label": label or found[1], "source": "folders", "key": _ref_key(cfg)}
    return {"date": None, "label": label or "day", "source": None, "key": _ref_key(cfg)}


def _ref_key(cfg) -> str:
    return str(getattr(cfg, "bird", None) or cfg.output_dir.name)


def _dn(day) -> str:
    """Placeholder the page script fills with 'dph 46' (days since the reference)."""
    return f'<span class="dn" data-d="{day}"></span>'


REF_BAR = """<div class="refbar"><b>Days</b>
<label><input type="radio" name="cwmode" value="date"> dates</label>
<label><input type="radio" name="cwmode" value="days"> days since day 0</label>
<label><input type="radio" name="cwmode" value="both"> both</label>
<span>&middot; day 0 <input type="date" id="cwref"> label <input type="text" id="cwlabel" size="5"></span>
<button id="cwreset" type="button">reset</button><span class="note" id="cwsrc"></span></div>"""

# Fills .dn spans and relabels date axes (layout.meta.dayaxes) by days since day 0. Day 0 and the
# mode can be changed in the page; they are kept in this browser (localStorage), per bird.
# Axes in layout.meta.timeaxes are real date-times: zoomed in to less than ~3 days they get
# time-of-day labels (with the day under the first label and at every midnight).
DAYS_JS = r"""
(function () {
  const K = 'chirpwatcher.ref.' + CW_REF.key, MK = 'chirpwatcher.daymode';
  let st = {}; try { st = JSON.parse(localStorage.getItem(K) || '{}'); } catch (e) {}
  const get = () => ({date: st.date || CW_REF.date, label: st.label || CW_REF.label,
                      mode: localStorage.getItem(MK) || (CW_REF.date ? 'both' : 'date')});
  const ms = s => Date.UTC(+s.slice(0, 4), +s.slice(5, 7) - 1, +s.slice(8, 10));
  const dnum = (d, ref) => Math.round((ms(d) - ms(ref)) / 864e5);
  const mon = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
  const dateTxt = d => mon[+d.slice(5, 7) - 1] + ' ' + d.slice(8, 10);
  const dayTxt = (d, r) => {
    const useDays = r.date && r.mode !== 'date', n = r.label + ' ' + (r.date ? dnum(d, r.date) : '');
    return !useDays ? dateTxt(d) : (r.mode === 'days' ? n : dateTxt(d) + '<br>' + n);
  };
  // plotly date values are wall-clock times written as if UTC
  const toMs = v => typeof v === 'number' ? v : Date.parse(String(v).replace(' ', 'T').slice(0, 23) + 'Z');
  const pad = n => String(n).padStart(2, '0');
  const iso = t => { const d = new Date(t); return d.getUTCFullYear() + '-' + pad(d.getUTCMonth() + 1) + '-' +
    pad(d.getUTCDate()) + ' ' + pad(d.getUTCHours()) + ':' + pad(d.getUTCMinutes()) + ':' + pad(d.getUTCSeconds()); };
  const STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200].map(s => s * 1e3);
  const ZOOM = 3.01 * 864e5;
  function timeTicks(a, b, r) {
    const step = STEPS.find(s => (b - a) / s <= 9) || STEPS[STEPS.length - 1], vals = [], txt = [];
    let prev = null;
    for (let t = Math.ceil(a / step) * step; t <= b; t += step) {
      const s = iso(t), d = s.slice(0, 10), hm = step < 6e4 ? s.slice(11, 19) : s.slice(11, 16);
      vals.push(s); txt.push(d !== prev ? hm + '<br>' + dayTxt(d, r) : hm); prev = d;
    }
    return [vals, txt];
  }
  function relabel(gd, r) {
    const L = gd.layout;
    if (L && L.meta && L.meta.daytraces) {
      const idx = [], names = [];
      gd.data.forEach((t, i) => { if (/^\d{4}-\d\d-\d\d$/.test(t.meta || '')) {
        idx.push(i); names.push(dayTxt(t.meta, r).replace('<br>', ' \u00b7 ')); } });
      if (idx.length) Plotly.restyle(gd, {name: names}, idx);
    }
    const axes = L && L.meta && L.meta.dayaxes;
    if (!axes) return;
    const timeAx = L.meta.timeaxes || [], upd = {};
    gd._cwDays = gd._cwDays || {};
    axes.forEach(ax => {
      const A = L[ax] || {};
      if (!gd._cwDays[ax]) { if (!A.tickvals) return; gd._cwDays[ax] = A.tickvals.slice(); }
      const rg = A.range && A.range.map(toMs);
      if (timeAx.includes(ax) && rg && rg[1] - rg[0] < ZOOM) {
        const [v, t] = timeTicks(rg[0], rg[1], r);
        upd[ax + '.tickvals'] = v; upd[ax + '.ticktext'] = t;
      } else {
        const v = gd._cwDays[ax];
        upd[ax + '.tickvals'] = v; upd[ax + '.ticktext'] = v.map(x => dayTxt(String(x).slice(0, 10), r));
      }
    });
    gd._cwBusy = true;
    Plotly.relayout(gd, upd).finally(() => { gd._cwBusy = false; });
  }
  function apply() {
    const r = get();
    document.querySelectorAll('.dn').forEach(e => {
      e.textContent = r.date ? ' (' + r.label + ' ' + dnum(e.dataset.d, r.date) + ')' : '';
    });
    document.querySelectorAll('.js-plotly-plot').forEach(gd => {
      relabel(gd, r);
      if (!gd._cwZoom && gd.on && gd.layout && gd.layout.meta && gd.layout.meta.timeaxes) {
        gd._cwZoom = true;
        gd.on('plotly_relayout', ev => {
          if (!gd._cwBusy && Object.keys(ev || {}).some(k => /range/.test(k))) relabel(gd, get());
        });
      }
    });
    document.querySelectorAll('input[name=cwmode]').forEach(i => { i.checked = i.value === r.mode; });
    const ri = document.getElementById('cwref'), li = document.getElementById('cwlabel');
    if (ri) {
      ri.value = r.date || ''; li.value = r.label;
      document.getElementById('cwsrc').textContent = st.date
        ? "set in this browser; to keep it, set the bird's reference date in ChirpWatcher"
        : (CW_REF.source === 'settings' ? "from the bird's settings"
           : CW_REF.source === 'folders' ? "from Chirp's day folders" : 'not set: pick a date');
    }
  }
  const save = () => { localStorage.setItem(K, JSON.stringify(st)); apply(); };
  document.querySelectorAll('input[name=cwmode]').forEach(i => i.addEventListener('change', () => {
    localStorage.setItem(MK, i.value); apply(); }));
  const ri = document.getElementById('cwref');
  if (ri) {
    ri.addEventListener('change', () => { st.date = ri.value || undefined; save(); });
    document.getElementById('cwlabel').addEventListener('change', e => { st.label = e.target.value.trim() || undefined; save(); });
    document.getElementById('cwreset').addEventListener('click', () => { st = {}; localStorage.removeItem(MK); save(); });
  }
  if (document.readyState === 'complete') apply(); else window.addEventListener('load', apply);
})();
"""


# ------------------------------------------------ spectrograms in the page --
# The page reads the recordings itself (from where they were analysed, through ChirpWatcher's
# recordings server or when the browser allows it, else from a folder the user allowed once for this
# bird), draws spectrograms and plays them. Nothing is
# stored next to the reports except the list of plotted recordings.
SPEC_CSS = """
#cwpop { position:fixed; z-index:20; display:none; pointer-events:none; background:var(--card);
         border:1px solid var(--line); border-radius:6px; padding:4px 6px; box-shadow:0 4px 14px rgba(0,0,0,.25); }
#cwpop .pt { font-size:11px; color:var(--muted); margin-bottom:3px; max-width:720px; }
#cwpop canvas, .ex canvas { display:block; background:var(--spec-bg); }
/* the player: docked at the bottom, the page above it stays in view and usable */
#cwmodal { position:fixed; left:0; right:0; bottom:0; z-index:30; display:none; justify-content:center;
           pointer-events:none; }
#cwmodal .box { background:var(--bg); border:1px solid var(--line); border-bottom:0; border-radius:10px 10px 0 0;
                padding:6px 12px 8px; width:min(1200px, 100vw); max-height:62vh; overflow:auto; position:relative;
                pointer-events:auto; box-shadow:0 -6px 24px rgba(0,0,0,.35); }
#cwmodal .ex { margin-top:4px; }
#cwmodal .x { position:absolute; right:8px; top:4px; font-size:20px; background:none; border:0; color:var(--fg);
              cursor:pointer; }
#cwmodal .exc { margin:4px 0 6px; font-size:12px; }
#cwmodal .exc button { font-size:12px; margin-right:4px; cursor:pointer; }
#cwmodal .exrow { display:flex; gap:8px; align-items:flex-start; }
#cwmodal .exrow .exs { flex:1; min-width:0; }
#cwmodal .exm { flex:none; border-radius:4px; border:1px solid var(--line); }
#cwmodal .exnow { position:absolute; top:0; height:13px; border:2px solid #1e88e5; border-radius:4px; pointer-events:none;
                  display:none; z-index:3; box-sizing:border-box; }
#cwmodal .exl { position:absolute; top:0; cursor:pointer; border-radius:3px; z-index:2; }
#cwmodal .exl:hover { background:rgba(30,136,229,.18); outline:1px solid rgba(30,136,229,.6); }
#cwmodal .exc kbd, #cwmodal .note kbd { font-size:10px; border:1px solid var(--line); border-radius:3px; padding:0 3px; color:var(--muted); }
#cwmodal .selrow { display:flex; gap:16px; align-items:flex-start; flex-wrap:wrap; margin-top:2px; }
#cwmodal .selnow { flex:1; min-width:320px; }
#cwmodal .selnow .seli { font-size:12px; color:var(--muted); margin-bottom:3px; }
#cwmodal .selnow .seli button { font-size:11px; margin-left:6px; cursor:pointer; }
#cwmodal .selnow canvas { max-width:100%; cursor:pointer; }
#cwmodal .sels { flex:none; width:300px; font-size:12px; color:var(--muted); line-height:1.5; }
#cwmodal .selt { display:inline-block; margin-right:10px; white-space:nowrap; }
#cwmodal .selt span { font-size:11px; }
#cwmodal .seld { display:block; margin-top:3px; }
#cwmodal .selg { display:flex; flex-wrap:wrap; gap:5px; margin-top:8px; max-height:30vh; overflow:auto; padding:3px; }
#cwmodal .selk { position:relative; height:64px; border:1px solid var(--line); border-top:3px solid var(--c);
                 border-radius:3px; background:var(--spec-bg); cursor:pointer; line-height:0; }
#cwmodal .selk canvas { display:block; }
#cwmodal .selk span { position:absolute; left:1px; top:1px; font:bold 10px/1 system-ui, sans-serif; color:#fff;
                      background:var(--c); border-radius:2px; padding:1px 3px; }
#cwmodal .selk.wait { background:repeating-linear-gradient(45deg, rgba(128,128,128,.08) 0 6px, transparent 6px 12px); }
#cwmodal .selk.bad { background:rgba(209,73,91,.12); }
#cwmodal .selk.on { outline:2px solid #1e88e5; outline-offset:1px; }
#cwspec .msg { color:#d1495b; }
.cwplay { font-size:10px; line-height:1; padding:1px 4px; cursor:pointer; border:1px solid var(--line);
          border-radius:3px; background:var(--card); color:var(--fg); }
.cwplay:hover { border-color:#1e88e5; color:#1e88e5; }
#cwspec { position:sticky; top:0; z-index:10; }
#cwspec .cwchip { display:inline-flex; align-items:center; border:1px solid var(--line); border-radius:10px;
                  padding:0 1px 0 8px; margin-right:4px; font-weight:600; }
#cwspec .cwchip button { border:0; background:none; color:var(--muted); cursor:pointer; font-size:15px;
                         line-height:1; padding:0 4px; }
#cwspec .cwchip button:hover { color:#d1495b; }
"""

SPEC_JS = r"""
(function () {
  const bar = document.getElementById('cwspec');
  if (!bar) return;
  const cb = bar.querySelector('input'), msg = bar.querySelector('.msg'), dirBox = bar.querySelector('.cwdir'),
        dirName = bar.querySelector('.cwname'), pickBtn = bar.querySelector('.cwpick'),
        arcBtn = bar.querySelector('.cwarc');
  const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  let on = false;
  cb.checked = true;  // on by default; switched on below, once everything is set up

  // ---- the page's recordings list (reports/recordings.js, loaded when first needed)
  let files = null, hasArc = false;
  const loadList = () => files || (files = new Promise((ok, bad) => {
    const inline = !!window.CW_FILES;  // a day page carries its own list
    const s = document.createElement('script');
    s.src = 'recordings.js';
    s.onload = () => {
      const d = window.CW_FILES, out = [];
      let prev = '';
      for (const line of d.data.split('\n')) {
        const c = line.indexOf(',');
        prev = prev.slice(0, +line.slice(0, c)) + line.slice(c + 1);
        const k = prev.indexOf(':');
        out.push({root: +prev.slice(0, k), rel: prev.slice(k + 1)});
      }
      hasArc = d.roots.some(r => /\.(7z|zip)$/i.test(r)) || /\.(7z|zip)\//i.test(d.data);
      ok({list: out, rootPaths: d.roots, relRoots: d.rel_roots || [], serve: d.serve || null,
          roots: d.roots.map(r => r.split('/').filter(x => x && !/:$/.test(x)))});
    };
    s.onerror = () => bad(new Error('recordings.js is missing; rebuild the report'));
    if (inline) s.onload(); else document.head.appendChild(s);
  }));
  const enc = p => p.split('/').map(encodeURIComponent).join('/');
  // Where the recording was when it was analysed, as a URL this page can use.
  function originalURL(L, e) {
    if (location.protocol === 'file:') {
      const root = L.rootPaths[e.root];
      if (!root) return null;
      const full = e.rel ? root + '/' + e.rel : root;
      return 'file://' + (full.startsWith('/') ? '' : '/') + enc(full).replace(/^([A-Za-z])%3A/, '$1:');
    }
    const rr = L.relRoots[e.root];
    return rr ? enc(rr) + (e.rel ? '/' + enc(e.rel) : '') : null;
  }

  // ---- reading recordings. First from where they were analysed: through ChirpWatcher's
  // recordings server on this computer (recserve.py; it runs while the control panel is open and a
  // day after), else by their path (a page served over http). A page opened from disk may not read
  // files by their path (only play them): then from folders the user allowed once (Chrome, Edge:
  // remembered for this bird and this data) or picked for this visit (other browsers).
  let direct = null;                 // null: not tried yet; false: this page may not read by path
  let viaServer = false, missing = false;  // read through the server; a recording found nowhere
  let folders = [];                  // [{name, h}] (folder handles) or [{name, map}] (picked files)
  // Remembered folders: per bird and where its recordings were analysed (another bird's folder is
  // used only when it holds this bird's recordings), and all of them together (POOL) for that check.
  const POOL = 'folders';
  let mine = null;
  const myKey = async () => mine || (mine = 'bird:' + (typeof CW_BIRD === 'string' ? CW_BIRD : '_') + '|' +
    (await loadList()).rootPaths.join('|'));
  const idb = (mode, fn) => new Promise((ok, bad) => {
    const r = indexedDB.open('chirpwatcher', 1);
    r.onupgradeneeded = () => r.result.createObjectStore('folders');
    r.onerror = () => bad(r.error);
    r.onsuccess = () => {
      const t = r.result.transaction('folders', mode), q = fn(t.objectStore('folders'));
      t.oncomplete = () => ok(q && q.result); t.onerror = () => bad(t.error);
    };
  });
  const showFolder = () => {
    dirBox.hidden = false;
    dirName.textContent = viaServer && !folders.length ? 'where they were analysed (read through ChirpWatcher)'
      : direct ? 'where they were analysed' : folders.length ? '' : 'not readable yet';
    for (const f of folders) {  // each allowed folder/archive, with a button to stop using it
      const c = document.createElement('span'), x = document.createElement('button');
      c.className = 'cwchip'; c.textContent = f.name;
      x.type = 'button'; x.textContent = String.fromCharCode(215); x.title = 'Stop using ' + f.name;
      x.addEventListener('click', () => forget(f));
      c.appendChild(x); dirName.appendChild(c);
    }
    pickBtn.textContent = folders.length ? 'add folder\u2026' : 'allow folder\u2026';
    pickBtn.hidden = viaServer && !missing && !folders.length;  // nothing to allow
    arcBtn.hidden = !hasArc || pickBtn.hidden;
    arcBtn.textContent = folders.length ? 'add archive\u2026' : 'allow archive\u2026';
  };
  const granted = async (h, ask) => {
    let p = await h.queryPermission({mode: 'read'}).catch(() => 'denied');
    if (p === 'prompt' && ask) { try { p = await h.requestPermission({mode: 'read'}); } catch (e) { /* needs a click */ } }
    return p === 'granted';
  };
  // Does this folder/archive hold this bird's recordings? (a few of the list looked up)
  async function holds(L, f) {
    const n = L.list.length;
    for (const i of [...new Set([0, n >> 1, n - 1])]) {
      const e = L.list[i], sa = e && splitArc(L, e);
      if (e && e.root >= 0 && await fromFolders(L, sa ? sa.arc : e, [f])) return true;
    }
    return false;
  }
  async function restore() {
    if (folders.length || !window.showDirectoryPicker) return;
    const L = await loadList(), key = await myKey();
    let hs, pool = [];
    try {
      hs = await idb('readonly', st => st.get(key));
      pool = (await idb('readonly', st => st.get(POOL))) || [];
    } catch (e) { return; }
    for (const h of hs || []) if (await granted(h, true)) folders.push({name: h.name, h});
    if (hs !== undefined || !L.list.length) return;  // this bird's list (even emptied by the user) is its own
    // nothing kept for this bird yet: a folder allowed for another bird, if it holds this bird's recordings
    for (const h of pool) {
      const f = {name: h.name, h};
      if (await granted(h, false) && await holds(L, f)) folders.push(f);
    }
    if (folders.length) try { await idb('readwrite', st => st.put(folders.map(f => f.h), key)); } catch (e) { /* not kept */ }
  }
  // Add a folder/archive first in the list; the same one picked again replaces the old entry.
  async function addSource(f) {
    const keep = [];
    for (const o of folders) {
      const same = f.h && o.h ? await o.h.isSameEntry(f.h).catch(() => false) : !f.h && !o.h && o.name === f.name;
      if (!same) keep.push(o);
    }
    folders = [f].concat(keep);
    arcs.clear(); decoded.clear();
  }
  async function forget(f) {
    folders = folders.filter(o => o !== f);
    arcs.clear(); decoded.clear();
    showFolder();
    msg.textContent = '';
    if (!f.h) return;
    try {  // for this bird only (it stays usable by the other birds it was allowed for)
      const key = await myKey(), hs = (await idb('readonly', st => st.get(key))) || [], keep = [];
      for (const o of hs) if (!(await o.isSameEntry(f.h))) keep.push(o);
      await idb('readwrite', st => st.put(keep, key));
    } catch (e) { /* not stored */ }
  }
  async function remember(h) {
    try {
      for (const [key, n] of [[await myKey(), 8], [POOL, 24]]) {
        const hs = (await idb('readonly', st => st.get(key))) || [];
        const keep = [h];
        for (const o of hs) if (!(await o.isSameEntry(h))) keep.push(o);
        await idb('readwrite', st => st.put(keep.slice(0, n), key));
      }
    } catch (e) { /* not remembered */ }
  }
  async function pick() {
    let h = null;
    if (window.showDirectoryPicker) {
      try { h = await showDirectoryPicker({id: 'chirpwatcher', mode: 'read'}); }
      catch (e) { if (e.name === 'AbortError') throw e; }  // refused here: use the file input below
    }
    if (h) {
      await addSource({name: h.name, h});
      await remember(h);
    } else {  // Firefox, Safari: pick the folder for this visit (all its files are listed once)
      const inp = document.createElement('input');
      inp.type = 'file'; inp.webkitdirectory = true;
      await new Promise(ok => { inp.onchange = ok; inp.click(); });
      const map = new Map();
      let name = '';
      for (const f of inp.files) {
        const parts = f.webkitRelativePath.split('/');
        name = parts[0];
        map.set(parts.slice(1).join('/').toLowerCase(), f);
      }
      await addSource({name, map});
    }
    showFolder();
    msg.textContent = '';
  }
  // A .7z/.zip archive itself (a folder picker cannot choose a file)
  async function pickArchive() {
    let h = null;
    if (window.showOpenFilePicker) {
      try {
        [h] = await showOpenFilePicker({id: 'chirpwatcher-archive', types: [{description: '7z or zip archive',
          accept: {'application/x-7z-compressed': ['.7z'], 'application/zip': ['.zip']}}]});
      } catch (e) { if (e.name === 'AbortError') throw e; }
    }
    if (h) {
      await addSource({name: h.name, h});
      await remember(h);
    } else {
      const inp = document.createElement('input');
      inp.type = 'file'; inp.accept = '.7z,.zip';
      await new Promise(ok => { inp.onchange = ok; inp.click(); });
      if (!inp.files.length) return;
      await addSource({name: inp.files[0].name, file: inp.files[0]});
    }
    showFolder();
    msg.textContent = '';
  }
  arcBtn.addEventListener('click', () => pickArchive().catch(e => { if (e.name !== 'AbortError') msg.textContent = e.message; }));
  window.cwUseFolder = async f => { await addSource(f.map || f.file ? f : {name: f.name, h: f}); showFolder(); msg.textContent = ''; };
  pickBtn.addEventListener('click', () => pick().catch(e => { if (e.name !== 'AbortError') msg.textContent = e.message; }));

  // ChirpWatcher's recordings server (recserve.py), if it answers: asked again now and then
  let served = null;
  const server = L => served || (served = (async () => {
    const s = L.serve;
    if (!s || !s.port || !s.token) return null;
    const base = 'http://127.0.0.1:' + s.port, ctl = new AbortController(), t = setTimeout(() => ctl.abort(), 1500);
    try {
      const r = await fetch(base + '/ping', {signal: ctl.signal, cache: 'no-store'});
      const j = r.ok ? await r.json() : null;
      return j && j.app === 'chirpwatcher' ? base : null;
    } catch (e) { return null; } finally { clearTimeout(t); }
  })().then(v => { if (!v) setTimeout(() => { served = null; }, 8000); return v; }));
  const fullPath = (L, e) => { const r = L.rootPaths[e.root]; return r ? (e.rel ? r + '/' + e.rel : r) : null; };
  async function serverURL(L, e) {
    const b = e.root >= 0 ? await server(L) : null, p = b && fullPath(L, e);
    return p ? b + '/f?t=' + encodeURIComponent(L.serve.token) + '&p=' + encodeURIComponent(p) : null;
  }
  async function fromServer(L, e) {
    const url = await serverURL(L, e);
    if (!url) return null;
    try {
      const r = await fetch(url, {cache: 'no-store'});
      if (!r.ok) return null;
      viaServer = true;
      return new File([await r.blob()], fullPath(L, e).split('/').pop());
    } catch (err) { return null; }
  }
  async function fromOriginal(L, e) {
    if (direct === false) return null;
    const url = originalURL(L, e);
    if (!url) return null;
    try {
      const r = await fetch(url);
      if (!r.ok) { if (direct === null && r.status !== 404) direct = false; return null; }
      direct = true;
      return new File([await r.blob()], e.rel.split('/').pop());
    } catch (err) {
      direct = false;  // the browser does not let this page read files by path
      return null;
    }
  }
  // In a folder the user allowed: the path below the folder it was analysed in; the allowed
  // folder may be that folder itself, one above it (e.g. the whole data folder), or one below.
  async function fromFolders(L, e, list = folders) {
    const rel = e.rel ? e.rel.split('/') : [], root = L.roots[e.root] || [];
    const last = (rel.length ? rel : root).slice(-1)[0] || '';
    for (const f of list) {
      if (f.file || (f.h && f.h.kind === 'file')) {  // a picked archive: the one with the same name
        if (ARC.test(last) && f.name.toLowerCase() === last.toLowerCase()) return f.file || await f.h.getFile();
        continue;
      }
      const tries = [rel];
      for (let k = root.length - 1; k >= 0; k--) tries.push(root.slice(k).concat(rel));
      for (let k = 1; k < rel.length; k++) tries.push(rel.slice(k));
      if (f.learned) tries.unshift(f.learned(rel, root));
      for (const t of tries) {
        const file = await lookup(f, t);
        if (file) {
          const n = t.length - rel.length;  // >0: folders above, <0: folders dropped
          f.learned = (r, ro) => n >= 0 ? ro.slice(ro.length - n).concat(r) : r.slice(-n);
          return file;
        }
      }
    }
    return null;
  }
  async function lookup(f, parts) {
    if (!parts.length) return null;
    if (f.map) return f.map.get(parts.join('/').toLowerCase()) || null;
    try {
      let d = f.h;
      for (const p of parts.slice(0, -1)) d = await d.getDirectoryHandle(p);
      return await (await d.getFileHandle(parts[parts.length - 1])).getFile();
    } catch (err) { return null; }
  }

  // ---- recordings inside .7z / .zip archives: read in place, only the wanted file is fetched
  // and decompressed (a non-solid 7z keeps each file in its own block).
  const ARC = /\.(7z|zip)$/i;
  function splitArc(L, e) {
    const rel = e.rel ? e.rel.split('/') : [], k = rel.findIndex(p => ARC.test(p));
    if (k >= 0) return {arc: {root: e.root, rel: rel.slice(0, k + 1).join('/')}, member: rel.slice(k + 1).join('/')};
    if (ARC.test(L.rootPaths[e.root] || '')) return {arc: {root: e.root, rel: ''}, member: e.rel};
    return null;
  }
  const fileSource = f => ({size: f.size, read: async (o, n) => new Uint8Array(await f.slice(o, o + n).arrayBuffer())});
  async function urlSource(url, srv) {  // a web server that answers range requests reads just the parts needed
    const ok = v => { if (!srv) direct = v; };  // (ChirpWatcher's server says nothing about reading by path)
    try {
      const r = await fetch(url, {headers: {Range: 'bytes=0-31'}, cache: 'no-store'});
      if (r.status === 206) {
        ok(true);
        return {size: +(r.headers.get('Content-Range') || '').split('/')[1], read: async (o, n) => {
          const q = await fetch(url, {headers: {Range: 'bytes=' + o + '-' + (o + n - 1)}});
          if (q.status !== 206) throw new Error('the server stopped answering range requests');
          return new Uint8Array(await q.arrayBuffer());
        }};
      }
      if (r.ok) {  // no range support: only a small archive is worth downloading whole
        const len = +r.headers.get('Content-Length') || Infinity;
        if (len <= 200e6) { ok(true); return fileSource(await r.blob()); }
        if (r.body) r.body.cancel();
        return null;
      }
      if (direct === null && r.status !== 404) ok(false);
      return null;
    } catch (err) { ok(false); return null; }
  }
  const arcs = new Map();
  function openArchive(L, a) {
    const key = a.root + '|' + a.rel;
    if (!arcs.has(key)) {
      const p = (async () => {
        let src = null;
        const su = await serverURL(L, a);
        if (su && (src = await urlSource(su, true))) viaServer = true;
        if (!src && direct !== false) { const url = originalURL(L, a); if (url) src = await urlSource(url); }
        if (!src) { const f = await fromFolders(L, a); if (f) src = fileSource(f); }
        if (!src) return null;
        const name = a.rel || L.rootPaths[a.root];
        return {src, ix: /\.zip$/i.test(name) ? await zipIndex(src) : await index7(src)};
      })();
      p.then(v => { if (!v) arcs.delete(key); }, () => arcs.delete(key));
      arcs.set(key, p);
    }
    return arcs.get(key);
  }
  function member(ix, name) {
    let m = ix.members.get(name);
    if (!m) {
      if (!ix.lower) { ix.lower = new Map(); for (const [k, v] of ix.members) ix.lower.set(k.toLowerCase(), v); }
      m = ix.lower.get(name.toLowerCase());
    }
    return m;
  }
  const u16 = (b, o) => b[o] | b[o + 1] << 8, u32 = (b, o) => (b[o] | b[o + 1] << 8 | b[o + 2] << 16 | b[o + 3] << 24) >>> 0,
        u64 = (b, o) => u32(b, o) + u32(b, o + 4) * 4294967296;
  async function inflate(b) {
    const s = new Blob([b]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
    return new Uint8Array(await new Response(s).arrayBuffer());
  }
  // zip: central directory at the end, then each member's local header and data
  async function zipIndex(src) {
    const n = Math.min(src.size, 65557), tail = await src.read(src.size - n, n);
    let e = -1;
    for (let i = tail.length - 22; i >= 0; i--) if (u32(tail, i) === 0x06054b50) { e = i; break; }
    if (e < 0) throw new Error('not a zip archive');
    let cnt = u16(tail, e + 10), cdSize = u32(tail, e + 12), cdOff = u32(tail, e + 16);
    if (e >= 20 && u32(tail, e - 20) === 0x07064b50) {  // zip64
      const z = await src.read(u64(tail, e - 12), 56);
      cnt = u64(z, 32); cdSize = u64(z, 40); cdOff = u64(z, 48);
    }
    const cd = await src.read(cdOff, cdSize), td = new TextDecoder(), members = new Map();
    for (let p = 0, k = 0; k < cnt && p + 46 <= cd.length && u32(cd, p) === 0x02014b50; k++) {
      let cs = u32(cd, p + 20), us = u32(cd, p + 24), off = u32(cd, p + 42);
      const nl = u16(cd, p + 28), xl = u16(cd, p + 30), cl = u16(cd, p + 32);
      const name = td.decode(cd.subarray(p + 46, p + 46 + nl)).replace(/\\/g, '/');
      for (let x = p + 46 + nl; x + 4 <= p + 46 + nl + xl; x += 4 + u16(cd, x + 2)) {
        if (u16(cd, x) !== 1) continue;
        let q = x + 4;
        if (us === 0xFFFFFFFF) { us = u64(cd, q); q += 8; }
        if (cs === 0xFFFFFFFF) { cs = u64(cd, q); q += 8; }
        if (off === 0xFFFFFFFF) off = u64(cd, q);
      }
      if (!name.endsWith('/')) members.set(name, {method: u16(cd, p + 10), flags: u16(cd, p + 8), cs, us, off});
      p += 46 + nl + xl + cl;
    }
    return {kind: 'zip', members};
  }
  async function zipRead(src, m) {
    if (m.flags & 1) throw new Error('encrypted zip members are not supported');
    const h = await src.read(m.off, 30);
    if (u32(h, 0) !== 0x04034b50) throw new Error('damaged zip archive');
    const data = await src.read(m.off + 30 + u16(h, 26) + u16(h, 28), m.cs);
    if (m.method === 0) return data;
    if (m.method === 8) return inflate(data);
    throw new Error('zip compression method ' + m.method + ' is not supported here (use deflate or store)');
  }
  // 7z: header (usually itself LZMA-compressed) at the end, listing blocks ("folders") and files
  class Rd {
    constructor(b) { this.b = b; this.p = 0; }
    byte() { return this.b[this.p++]; }
    take(n) { const v = this.b.subarray(this.p, this.p + n); this.p += n; return v; }
    num() {
      const f = this.byte();
      let m = 0x80, v = 0;
      for (let i = 0; i < 8; i++) {
        if (!(f & m)) return v + (f & (m - 1)) * 2 ** (8 * i);
        v += this.byte() * 2 ** (8 * i);
        m >>= 1;
      }
      return v;
    }
    bits(n) {
      const o = [];
      let m = 0, c = 0;
      for (let i = 0; i < n; i++) { if (!m) { c = this.byte(); m = 0x80; } o.push(!!(c & m)); m >>= 1; }
      return o;
    }
    defined(n) { return this.byte() ? new Array(n).fill(true) : this.bits(n); }
  }
  const bad7 = () => new Error('unexpected 7z header');
  const skipCrc = (r, n) => r.defined(n).forEach(x => { if (x) r.p += 4; });
  function folder7(r) {
    const coders = [], n = r.num();
    let nIn = 0, nOut = 0;
    for (let i = 0; i < n; i++) {
      const fl = r.byte(), id = Array.from(r.take(fl & 15), x => x.toString(16).padStart(2, '0')).join('');
      let ni = 1, no = 1;
      if (fl & 0x10) { ni = r.num(); no = r.num(); }
      const props = fl & 0x20 ? r.take(r.num()) : new Uint8Array(0);
      coders.push({id, in: nIn, nin: ni, out: nOut, nout: no, props});
      nIn += ni; nOut += no;
    }
    const binds = [], packed = [];
    for (let i = 0; i < nOut - 1; i++) binds.push([r.num(), r.num()]);
    if (nIn - binds.length === 1) { for (let i = 0; i < nIn; i++) if (!binds.some(b => b[0] === i)) { packed.push(i); break; } }
    else for (let i = 0; i < nIn - binds.length; i++) packed.push(r.num());
    return {coders, binds, packed, nOut};
  }
  const mainOut = f => { for (let i = 0; i < f.nOut; i++) if (!f.binds.some(b => b[1] === i)) return i; };
  function chain7(f, unpack) {
    const no = new Error('this 7z compression method is not supported here (LZMA, LZMA2, Delta, Deflate are)');
    if (f.packed.length !== 1) throw no;
    const ch = [];
    let out = mainOut(f);
    for (;;) {
      const c = f.coders.find(c => c.out === out);
      if (c.nin !== 1 || c.nout !== 1) throw no;
      ch.push({id: c.id, props: c.props, size: unpack[c.out]});
      const b = f.binds.find(b => b[0] === c.in);
      if (!b) return ch;
      out = b[1];
    }
  }
  function streams7(r) {
    const s = {packPos: 0, packSizes: [], folders: [], unpack: [], nSub: null, subSizes: null, crc: []};
    for (;;) {
      const t = r.byte();
      if (t === 0) return s;
      if (t === 6) {
        s.packPos = r.num();
        const n = r.num();
        for (let u; (u = r.byte()) !== 0;) {
          if (u === 9) for (let i = 0; i < n; i++) s.packSizes.push(r.num());
          else if (u === 10) skipCrc(r, n);
          else throw bad7();
        }
      } else if (t === 7) {
        if (r.byte() !== 0x0B) throw bad7();
        const nf = r.num();
        if (r.byte()) throw bad7();
        for (let i = 0; i < nf; i++) s.folders.push(folder7(r));
        if (r.byte() !== 0x0C) throw bad7();
        for (const f of s.folders) { const u = []; for (let i = 0; i < f.nOut; i++) u.push(r.num()); s.unpack.push(u); }
        for (let u; (u = r.byte()) !== 0;) {
          if (u !== 10) throw bad7();
          s.crc = r.defined(nf);
          s.crc.forEach(x => { if (x) r.p += 4; });
        }
      } else if (t === 8) {
        let nSub = s.folders.map(() => 1), u = r.byte();
        if (u === 0x0D) { nSub = s.folders.map(() => r.num()); u = r.byte(); }
        const sizes = [];
        s.folders.forEach((f, i) => {
          if (!nSub[i]) return;
          const part = [];
          if (u === 9) for (let k = 1; k < nSub[i]; k++) part.push(r.num());
          part.push(s.unpack[i][mainOut(f)] - part.reduce((x, y) => x + y, 0));
          sizes.push(part);
        });
        if (u === 9) u = r.byte();
        for (; u !== 0; u = r.byte()) {
          if (u !== 10) throw bad7();
          let n = 0;
          nSub.forEach((k, i) => { if (!(k === 1 && s.crc[i])) n += k; });
          skipCrc(r, n);
        }
        s.nSub = nSub; s.subSizes = sizes;
      } else throw bad7();
    }
  }
  async function index7(src) {
    const st = await src.read(0, 32);
    if (st[0] !== 0x37 || st[1] !== 0x7A || st[2] !== 0xBC || st[3] !== 0xAF || st[4] !== 0x27 || st[5] !== 0x1C)
      throw new Error('not a 7z archive');
    let r = new Rd(await src.read(32 + u64(st, 12), u64(st, 20))), t = r.byte();
    while (t === 0x17) {  // the header is itself compressed
      const s = streams7(r);
      r = new Rd(await decode7(await src.read(32 + s.packPos, s.packSizes[0]), chain7(s.folders[0], s.unpack[0])));
      t = r.byte();
    }
    if (t !== 1) throw bad7();
    let main = null, names = [], empty = [], nFiles = 0;
    for (let t; (t = r.byte()) !== 0;) {
      if (t === 2) { while (r.byte()) r.take(r.num()); }
      else if (t === 3) streams7(r);
      else if (t === 4) main = streams7(r);
      else if (t === 5) {
        nFiles = r.num();
        for (let pt; (pt = r.byte()) !== 0;) {
          const size = r.num(), end = r.p + size;
          if (pt === 0x0E) empty = r.bits(nFiles);
          else if (pt === 0x11) { r.byte(); names = new TextDecoder('utf-16le').decode(r.b.subarray(r.p, end)).split('\0'); }
          r.p = end;
        }
      } else throw bad7();
    }
    const folders = [], members = new Map();
    if (!main) return {kind: '7z', folders, members};
    let off = 32 + main.packPos, psi = 0;
    main.folders.forEach((f, i) => {
      const sizes = main.packSizes.slice(psi, psi + f.packed.length);
      folders.push({off, pack: sizes[0], chain: chain7(f, main.unpack[i]), total: main.unpack[i][mainOut(f)]});
      off += sizes.reduce((x, y) => x + y, 0); psi += f.packed.length;
    });
    const nSub = main.nSub || main.folders.map(() => 1), subSizes = main.subSizes || folders.map(f => [f.total]);
    const strm = [];
    let si = 0;
    nSub.forEach((k, fi) => {
      if (!k) return;
      let o = 0;
      for (const sz of subSizes[si]) { strm.push([fi, o, sz]); o += sz; }
      si++;
    });
    for (let i = 0, k = 0; i < nFiles; i++) {
      if (empty[i]) continue;
      members.set((names[i] || 'file' + i).replace(/\\/g, '/'), strm[k++]);
    }
    return {kind: '7z', folders, members};
  }
  let block = null;  // the last whole block decoded (solid archives)
  async function read7(A, m) {
    const [fi, o, size] = m, f = A.ix.folders[fi];
    if (o === 0 && size === f.total) return decode7(await A.src.read(f.off, f.pack), f.chain);
    if (!block || block.A !== A || block.fi !== fi) block = {A, fi, data: await decode7(await A.src.read(f.off, f.pack), f.chain)};
    return block.data.subarray(o, o + size);
  }
  async function decode7(data, ch) {
    for (let i = ch.length - 1; i >= 0; i--) {
      const c = ch[i];
      if (c.id === '00') continue;
      if (c.id === '21') data = lzma2(data, c.size);
      else if (c.id === '030101') data = lzma1(data, c.size, c.props[0]);
      else if (c.id === '03') { const d = (c.props[0] || 0) + 1; for (let k = d; k < data.length; k++) data[k] += data[k - d]; }
      else if (c.id === '040108') data = await inflate(data);
      else throw new Error('this 7z compression method is not supported here (LZMA, LZMA2, Delta, Deflate are)');
    }
    return data;
  }
  // LZMA / LZMA2 decoder (after Igor Pavlov's public-domain LzmaSpec), into one output buffer
  function lzmaDec(out) {
    const IS_REP = 192, G0 = 204, G1 = 216, G2 = 228, REP0L = 240, SLOT = 432, SPEC = 688, ALIGN = 803,
          LEN = 819, RLEN = 1333, LIT = 1847;
    let lc = 0, lp = 0, pb = 0, probs = null, state = 0, r0 = 0, r1 = 0, r2 = 0, r3 = 0;
    let buf = null, bp = 0, range = 0, code = 0, op = 0, d0 = 0;
    const bit = i => {
      const v = probs[i], bound = (range >>> 11) * v;
      let b;
      if (code < bound) { probs[i] = v + ((2048 - v) >> 5); range = bound; b = 0; }
      else { probs[i] = v - (v >> 5); code -= bound; range -= bound; b = 1; }
      if (range < 16777216) { range *= 256; code = code * 256 + (buf[bp++] | 0); }
      return b;
    };
    const tree = (base, n) => { let m = 1; for (let i = 0; i < n; i++) m = (m << 1) | bit(base + m); return m - (1 << n); };
    const rtree = (base, n) => {
      let m = 1, s = 0;
      for (let i = 0; i < n; i++) { const b = bit(base + m); m = (m << 1) | b; s |= b << i; }
      return s;
    };
    const direct = n => {
      let s = 0;
      for (let i = 0; i < n; i++) {
        range = range >>> 1;
        let b = 0;
        if (code >= range) { code -= range; b = 1; }
        s = s * 2 + b;
        if (range < 16777216) { range *= 256; code = code * 256 + (buf[bp++] | 0); }
      }
      return s;
    };
    const len = (base, ps) => !bit(base) ? tree(base + 2 + ps * 8, 3)
      : !bit(base + 1) ? 8 + tree(base + 130 + ps * 8, 3) : 16 + tree(base + 258, 8);
    return {
      op: () => op,
      props(d) { lc = d % 9; d = (d / 9) | 0; lp = d % 5; pb = (d / 5) | 0; probs = new Uint16Array(LIT + (0x300 << (lc + lp))); },
      reset() { probs.fill(1024); state = 0; r0 = r1 = r2 = r3 = 0; },
      dictReset() { d0 = op; },
      copy(b) { out.set(b.subarray(0, out.length - op), op); op = Math.min(out.length, op + b.length); },
      chunk(inp, p, n) {
        buf = inp; bp = p + 1; range = 0xFFFFFFFF; code = 0;
        for (let i = 0; i < 4; i++) code = code * 256 + buf[bp++];
        const end = Math.min(out.length, op + n), pbm = (1 << pb) - 1, lpm = (1 << lp) - 1;
        while (op < end) {
          const pos = op - d0, ps = pos & pbm;
          if (!bit((state << 4) + ps)) {
            const prev = op > d0 ? out[op - 1] : 0, base = LIT + 0x300 * (((pos & lpm) << lc) + (prev >> (8 - lc)));
            let s = 1;
            if (state >= 7) {
              let mb = out[op - r0 - 1];
              do {
                const m = (mb >> 7) & 1;
                mb <<= 1;
                const b = bit(base + ((1 + m) << 8) + s);
                s = (s << 1) | b;
                if (m !== b) break;
              } while (s < 0x100);
            }
            while (s < 0x100) s = (s << 1) | bit(base + s);
            out[op++] = s - 0x100;
            state = state < 4 ? 0 : state < 10 ? state - 3 : state - 6;
            continue;
          }
          let L;
          if (bit(IS_REP + state)) {
            if (!bit(G0 + state)) {
              if (!bit(REP0L + (state << 4) + ps)) { state = state < 7 ? 9 : 11; out[op] = out[op - r0 - 1]; op++; continue; }
            } else {
              let d;
              if (!bit(G1 + state)) d = r1;
              else { if (!bit(G2 + state)) d = r2; else { d = r3; r3 = r2; } r2 = r1; }
              r1 = r0; r0 = d;
            }
            L = len(RLEN, ps); state = state < 7 ? 8 : 11;
          } else {
            r3 = r2; r2 = r1; r1 = r0;
            L = len(LEN, ps); state = state < 7 ? 7 : 10;
            const slot = tree(SLOT + (L < 3 ? L : 3) * 64, 6);
            if (slot < 4) r0 = slot;
            else {
              const nd = (slot >> 1) - 1;
              let d = ((2 | (slot & 1)) << nd) >>> 0;
              if (slot < 14) d += rtree(SPEC + d - slot, nd);
              else d += direct(nd - 4) * 16 + rtree(ALIGN, 4);
              r0 = d;
              if (r0 === 0xFFFFFFFF) return;  // end marker
            }
          }
          if (r0 >= op - d0) throw new Error('damaged LZMA data');
          L += 2;
          for (let k = 0; k < L && op < end; k++) { out[op] = out[op - r0 - 1]; op++; }
        }
      },
    };
  }
  function lzma1(inp, size, prop) {
    const out = new Uint8Array(size), D = lzmaDec(out);
    D.props(prop); D.reset(); D.chunk(inp, 0, size);
    return out.subarray(0, D.op());
  }
  function lzma2(inp, size) {
    const out = new Uint8Array(size), D = lzmaDec(out);
    let p = 0;
    while (p < inp.length && D.op() < size) {
      const c = inp[p++];
      if (c === 0) break;
      if (c === 1 || c === 2) {  // stored chunk
        const n = (inp[p] << 8 | inp[p + 1]) + 1;
        p += 2;
        if (c === 1) D.dictReset();
        D.copy(inp.subarray(p, p + n));
        p += n;
        continue;
      }
      if (c < 0x80) throw new Error('damaged LZMA2 data');
      const n = (c & 0x1F) * 65536 + (inp[p] << 8 | inp[p + 1]) + 1, pk = (inp[p + 2] << 8 | inp[p + 3]) + 1, mode = (c >> 5) & 3;
      p += 4;
      if (mode === 3) D.dictReset();
      if (mode >= 2) D.props(inp[p++]);
      if (mode >= 1) D.reset();
      D.chunk(inp, p, n);
      p += pk;
    }
    return out.subarray(0, D.op());
  }
  async function fromArchive(L, s) {
    const A = await openArchive(L, s.arc);
    if (!A) return null;
    const m = member(A.ix, s.member);
    if (!m) throw new Error('not in the archive: ' + s.member);
    const data = A.ix.kind === 'zip' ? await zipRead(A.src, m) : await read7(A, m);
    return new File([data], s.member.split('/').pop());
  }
  class NoAccess extends Error {}
  async function openFile(i) {
    const L = await loadList(), e = L.list[i];
    if (!e) throw new Error('not in this page\'s list (rebuild the report)');
    const sa = splitArc(L, e);
    const f = sa ? await fromArchive(L, sa) : (await fromServer(L, e)) || (await fromOriginal(L, e)) || (await fromFolders(L, e));
    if (f) return f;
    const root = L.rootPaths[e.root] || '', where = root ? root + '/' + e.rel : e.rel;
    missing = true;
    if (viaServer && !folders.length) {
      const err = new NoAccess('Not found where it was analysed: ' + where + '. If the data moved, click "allow ' +
        (sa ? 'archive' : 'folder') + '\u2026" and choose where it is now.');
      err.url = sa ? null : originalURL(L, e);
      throw err;
    }
    if (!folders.length) {
      const err = new NoAccess((sa
        ? 'To draw spectrograms this page needs to read the recordings once: click "allow archive\u2026" above ' +
          'the plot and choose "' + (sa.arc.rel || root).split('/').pop() + '" (or "allow folder\u2026" and choose ' +
          'the folder that holds it). Browsers do not let a page opened from disk read files by their path.'
        : 'To draw spectrograms this page needs to read the recordings once: click "allow ' +
        'folder\u2026" above the raster and choose ' + (root ? '"' + root + '"' : 'the recordings folder') +
        ' (or a folder above it, e.g. the whole data folder). Browsers do not let a page opened from disk read ' +
        'files by their path.') + (L.serve ? ' Or open ChirpWatcher\u2019s control panel: while it runs (and a day ' +
        'after), the pages read the recordings where they were analysed, with nothing to allow (then switch ' +
        '"Show spectrograms" off and on).' : ''));
      err.url = sa ? null : originalURL(L, e);
      throw err;
    }
    const err = new NoAccess('Not found: ' + where + ' (not there, nor in ' + folders.map(x => '"' + x.name + '"').join(', ') +
      '). If the data moved, click "add ' + (sa ? 'archive' : 'folder') + '\u2026" and choose where it is now.');
    err.url = sa ? null : originalURL(L, e);
    throw err;
  }
  window.cwOpenFile = openFile;  // for scripts and tests: recording number -> File

  // ---- audio: WAV read directly (no resampling), anything else through the browser's decoder
  const decoded = new Map();  // file number -> promise {x, sr, dur, file}; the last few only
  function audio(i) {
    if (decoded.has(i)) { const v = decoded.get(i); decoded.delete(i); decoded.set(i, v); return v; }
    const v = openFile(i).then(async f => {
      const buf = await f.arrayBuffer();
      let r = readWav(buf);
      if (!r) {
        const ac = new (window.AudioContext || window.webkitAudioContext)();
        const ab = await ac.decodeAudioData(buf.slice(0));
        const x = new Float32Array(ab.length);
        for (let c = 0; c < ab.numberOfChannels; c++) ab.getChannelData(c).forEach((v, k) => { x[k] += v / ab.numberOfChannels; });
        r = {x, sr: ab.sampleRate}; ac.close();
      }
      return {x: r.x, sr: r.sr, dur: r.x.length / r.sr, file: f};
    });
    v.catch(() => decoded.delete(i));
    decoded.set(i, v);
    while (decoded.size > 6) decoded.delete(decoded.keys().next().value);
    return v;
  }
  // A bout that runs into the next recording(s) (back to back, see joins.py): window.CW_JOIN maps a
  // file number to [next file number, seconds from this file's start to the next one's]. audioSpan
  // reads on into the next recordings until `until` (seconds from file i's start) and returns them as
  // one recording: x and a WAV of it (file) on one timeline from file i's start, parts = [{i, name, at}].
  const joinOf = i => (window.CW_JOIN || {})[i];
  async function audioSpan(i, until) {
    const au = await audio(i), nx = joinOf(i);
    if (!nx || !(until > au.dur + 0.01)) return au;
    let bu;
    try { bu = await audioSpan(nx[0], until - nx[1]); } catch (e) { return au; }  // not readable: this one only
    if (bu.sr !== au.sr) return au;
    const k = Math.max(0, Math.round(nx[1] * au.sr)), x = new Float32Array(k + bu.x.length);
    x.set(au.x.subarray(0, Math.min(au.x.length, k)));  // a little overlap: the next file wins
    x.set(bu.x, k);
    const parts = [{i, name: au.file.name, at: 0},
                   ...(bu.parts || [{i: nx[0], name: bu.file.name, at: 0}]).map(p => ({...p, at: p.at + nx[1]}))];
    const file = new File([wavBlob(x, au.sr)], parts.map(p => p.name.replace(/\.[^.]*$/, '')).join('+') + '.wav',
                          {type: 'audio/wav'});
    return {x, sr: au.sr, dur: x.length / au.sr, file, parts};
  }
  function wavBlob(x, sr) {  // 16-bit mono WAV
    const b = new ArrayBuffer(44 + 2 * x.length), v = new DataView(b), str = (o, t) => [...t].forEach((c, k) => v.setUint8(o + k, c.charCodeAt(0)));
    str(0, 'RIFF'); v.setUint32(4, 36 + 2 * x.length, true); str(8, 'WAVEfmt '); v.setUint32(16, 16, true);
    v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true); v.setUint32(28, 2 * sr, true);
    v.setUint16(32, 2, true); v.setUint16(34, 16, true); str(36, 'data'); v.setUint32(40, 2 * x.length, true);
    for (let k = 0; k < x.length; k++) v.setInt16(44 + 2 * k, Math.max(-1, Math.min(1, x[k])) * 32767, true);
    return new Blob([b], {type: 'audio/wav'});
  }
  function readWav(buf) {
    const dv = new DataView(buf);
    if (buf.byteLength < 44 || dv.getUint32(0) !== 0x52494646 || dv.getUint32(8) !== 0x57415645) return null;
    let p = 12, fmt = null, data = null;
    while (p + 8 <= buf.byteLength) {
      const id = dv.getUint32(p), n = dv.getUint32(p + 4, true);
      if (id === 0x666d7420) fmt = {tag: dv.getUint16(p + 8, true), ch: dv.getUint16(p + 10, true),
                                    sr: dv.getUint32(p + 12, true), bits: dv.getUint16(p + 22, true),
                                    sub: n >= 26 ? dv.getUint16(p + 32, true) : 1};
      if (id === 0x64617461) { data = [p + 8, Math.min(n, buf.byteLength - p - 8)]; break; }
      p += 8 + n + (n & 1);
    }
    if (!fmt || !data) return null;
    if (fmt.tag === 0xfffe) fmt.tag = fmt.sub;  // extensible: the sub-format says PCM (1) or float (3)
    if (fmt.tag !== 1 && fmt.tag !== 3) return null;
    const bps = fmt.bits / 8, nfr = Math.floor(data[1] / (bps * fmt.ch)), x = new Float32Array(nfr);
    const rd = fmt.tag === 3 && bps === 4 ? o => dv.getFloat32(o, true)
      : bps === 2 ? o => dv.getInt16(o, true) / 32768
      : bps === 3 ? o => ((dv.getUint8(o) | dv.getUint8(o + 1) << 8 | dv.getInt8(o + 2) << 16)) / 8388608
      : bps === 4 ? o => dv.getInt32(o, true) / 2147483648
      : bps === 1 ? o => (dv.getUint8(o) - 128) / 128 : null;
    if (!rd) return null;
    for (let k = 0, o = data[0]; k < nfr; k++) {
      let s = 0;
      for (let c = 0; c < fmt.ch; c++, o += bps) s += rd(o);
      x[k] = s / fmt.ch;
    }
    return {x, sr: fmt.sr};
  }

  // ---- spectrogram, drawn like the report's example images (0-12 kHz, black = loud)
  function fft(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < len / 2; k++) {
          const a = i + k, b = a + len / 2, tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
          re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
          const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
        }
      }
    }
  }
  function spectrogram(au, a, b, pps, H) {
    const sr = au.sr, n = sr <= 50000 ? 512 : 1024, hop = Math.max(32, Math.floor(sr / pps / 2));
    const seg = au.x.subarray(Math.max(0, Math.floor(a * sr)), Math.min(au.x.length, Math.floor(b * sr)));
    const nb = Math.floor(Math.min(12000, sr / 2) * n / sr) + 1, nf = Math.max(1, Math.floor((seg.length - n) / hop) + 1);
    const S = new Float32Array(nf * nb), win = new Float32Array(n), re = new Float32Array(n), im = new Float32Array(n);
    for (let k = 0; k < n; k++) win[k] = 0.5 - 0.5 * Math.cos(2 * Math.PI * k / n);
    for (let f = 0; f < nf; f++) {
      let m = 0;
      for (let k = 0; k < n; k++) m += seg[f * hop + k] || 0;
      m /= n;
      for (let k = 0; k < n; k++) { re[k] = ((seg[f * hop + k] || 0) - m) * win[k]; im[k] = 0; }
      fft(re, im);
      for (let k = 0; k < nb; k++) S[f * nb + k] = 10 * Math.log10(re[k] * re[k] + im[k] * im[k] + 1e-20);
    }
    const smp = [];
    for (let k = 0; k < S.length; k += Math.max(1, Math.floor(S.length / 200000))) smp.push(S[k]);
    smp.sort((u, v) => u - v);
    const q = p => smp[Math.min(smp.length - 1, Math.floor(p * smp.length))];
    const hi = q(0.997), lo = Math.min(q(0.65) + 3, hi - 20);
    const c0 = document.createElement('canvas'); c0.width = nf; c0.height = nb;
    const g = c0.getContext('2d'), img = g.createImageData(nf, nb);
    const dk = document.documentElement.dataset.theme === 'dark', p0 = dk ? 26 : 255, p1 = dk ? 230 : 0;  // paper, ink
    for (let f = 0; f < nf; f++) for (let k = 0; k < nb; k++) {
      const v = Math.pow(Math.min(1, Math.max(0, (S[f * nb + k] - lo) / (hi - lo))), 0.8), o = ((nb - 1 - k) * nf + f) * 4;
      img.data[o] = img.data[o + 1] = img.data[o + 2] = p0 + (p1 - p0) * v; img.data[o + 3] = 255;
    }
    g.putImageData(img, 0, 0);
    const c = document.createElement('canvas');
    c.width = Math.max(40, Math.round((b - a) * pps)); c.height = H;
    const g2 = c.getContext('2d'); g2.imageSmoothingEnabled = true; g2.drawImage(c0, 0, 0, c.width, c.height);
    return c;
  }

  // ---- bouts of each file (from the score plot) and the dots' data
  let boutsOf = null;
  const fileBouts = i => {
    if (!boutsOf) {
      boutsOf = new Map();
      document.querySelectorAll('.js-plotly-plot').forEach(gd => (gd._fullData || []).forEach(t => {
        if (t.name !== 'song bouts' || !t.customdata || !(t.customdata[0] && t.customdata[0].length === 3)) return;
        for (const r of t.customdata) {
          const k = Math.round(r[0]), l = boutsOf.get(k) || [];
          if (!l.some(x => Math.abs(x[0] - r[1]) < 1e-3)) l.push([+r[1], +r[2]]);
          boutsOf.set(k, l);
        }
      }));
      boutsOf.forEach(l => l.sort((u, v) => u[0] - v[0]));
    }
    return boutsOf.get(i) || [];
  };
  // [file, on, off, kind (0 bout, 1 window, 2 syllable), and for syllables: bout on, bout off, type]
  const norm = cd => typeof cd === 'number' ? [cd, -1, -1, 0]
    : (cd && cd.length >= 3 ? [Math.round(cd[0]), +cd[1], +cd[2], +(cd[3] || 0), ...Array.from(cd).slice(4).map(Number)]
       : null);
  const SYL = 2, sylInfo = cd => (window.CW_SYL || {})[cd[6]] || {name: '?', color: '#d1495b'};
  // Strips above and below a spectrogram (nothing drawn over it): the syllable in its type's
  // colour, its bout as a thin grey line.
  // Every syllable of each bout, from the syllable map's dots: "file|bout onset" -> [[on, off, type], ...]
  let sylOf = null;
  const rowsOf = t => {
    const raw = t.customdata && (t.customdata._inputArray || t.customdata);
    if (!raw || !raw.length) return [];
    if (typeof raw[0] === 'object') return raw;
    const m = +String(t.customdata.shape || '').split(',')[1] || 0;
    return m ? Array.from({length: raw.length / m}, (_, i) => raw.slice(i * m, i * m + m)) : [];
  };
  const boutKey = (f, on) => Math.round(f) + '|' + (+on).toFixed(3);
  const boutSyllables = cd => {
    if (!sylOf) {
      sylOf = new Map();
      const seen = new Set();
      document.querySelectorAll('.js-plotly-plot').forEach(gd => (gd.data || []).forEach((t, ti) => {
        rowsOf(t).forEach((r, pi) => {
          if (!r || r.length < 7 || +r[3] !== SYL) return;  // (a plot may leave points without data: null)
          const id = boutKey(r[0], r[1]);
          if (seen.has(id)) return;
          seen.add(id);
          const k = boutKey(r[0], r[4]), l = sylOf.get(k) || [];
          // [on, off, type, the dot's customdata, plot, trace, point]
          l.push([+r[1], +r[2], +r[6], Array.from(r), gd, ti, pi]); sylOf.set(k, l);
        });
      }));
      sylOf.forEach(l => l.sort((p, q) => p[0] - q[0]));
    }
    return sylOf.get(boutKey(cd[0], cd[4])) || [];
  };
  // The syllables of the bout starting at `on` in file f (a bout's dot: the bout map, the raster)
  const boutSylsAt = (f, on) => { boutSyllables([f, 0, 0, 0, on]);
    return sylOf.get(boutKey(f, on)) || sylOf.get(boutKey(f, on + 1e-3)) || sylOf.get(boutKey(f, on - 1e-3)) || []; };
  const sylName = ty => { const n = ((window.CW_SYL || {})[ty] || {}).name; return !n || n === 'unsorted' ? '?' : n; };
  const sylColor = ty => ((window.CW_SYL || {})[ty] || {}).color || '#8a9097';
  // A ring around a syllable's dot on the syllable map (a layout shape: traces stay as they are)
  let ringed = null;
  const arrOf = q => q ? (q._inputArray || q) : [];
  const dotXY = e => { if (!e || !e[4]) return null; const t = e[4].data[e[5]], x = +arrOf(t.x)[e[6]], y = +arrOf(t.y)[e[6]];
    return isFinite(x) && isFinite(y) ? [x, y] : null; };
  // every dot of the syllable map, for the player's small map
  let mapAll = null;
  const mapDots = gd => {
    if (mapAll && mapAll.gd === gd) return mapAll;
    const x = [], y = [];
    gd.data.forEach(t => { const X = arrOf(t.x), Y = arrOf(t.y); for (let i = 0; i < X.length; i++) { x.push(+X[i]); y.push(+Y[i]); } });
    const lo = a => a.reduce((m, v) => v < m ? v : m, Infinity), hi = a => a.reduce((m, v) => v > m ? v : m, -Infinity);
    return (mapAll = {gd, x, y, x0: lo(x), x1: hi(x), y0: lo(y), y1: hi(y)});
  };
  function ring(cd) {
    const all = boutSyllables(cd), e = all.find(r => Math.abs(r[0] - cd[1]) < 1e-4);
    if (ringed && ringed !== (e && e[4])) Plotly.relayout(ringed, {shapes: (ringed.layout.shapes || []).filter(z => z.name !== 'cwsel' && z.name !== 'cwnow')});
    ringed = null;
    if (!e || !window.Plotly) return null;
    const [, , ty, , gd, ti, pi] = e, t = gd.data[ti], v = q => { const a = q && (q._inputArray || q); return a ? +a[pi] : NaN; };
    const x = v(t.x), y = v(t.y);
    if (!isFinite(x) || !isFinite(y)) return null;
    const c = (r, col, w) => ({type: 'circle', name: 'cwsel', xref: t.xaxis || 'x', yref: t.yaxis || 'y', xsizemode: 'pixel',
      ysizemode: 'pixel', xanchor: x, yanchor: y, x0: -r, x1: r, y0: -r, y1: r, line: {color: col, width: w}, layer: 'above'});
    // the bout's way through the map, syllable by syllable
    const way = all.filter(r => r[4] === gd).map(dotXY).filter(Boolean);
    const path = way.length > 1 ? [{type: 'path', name: 'cwsel', xref: t.xaxis || 'x', yref: t.yaxis || 'y', layer: 'above',
      path: 'M' + way.map(p => p.join(',')).join('L'), line: {color: 'rgba(128,128,128,.6)', width: 1}}] : [];
    Plotly.relayout(gd, {shapes: (gd.layout.shapes || []).filter(z => z.name !== 'cwsel' && z.name !== 'cwnow')
      .concat(path, [c(10, '#fff', 5), c(10, sylColor(ty), 3), c(16, sylColor(ty), 1)])});
    ringed = gd;
    return gd;
  }
  // Strips above and below a spectrogram (nothing drawn over it): every syllable of the bout as a
  // thin bar in its type's colour, this one as a thick bar; the bout as a faint line at the edge.
  // Above the bars, each syllable's type as a letter (this one white on its colour); the canvas keeps
  // where each letter is (o.cwLabels: [x0, x1, syllable entry]) and how far down the spectrogram starts.
  const LH = 14;
  // cd: a syllable's dot; or for a whole bout [file, -1, -1, 2, bout on, bout off, NaN] with its syllables in `list`
  function marked(c, a, pps, cd, list) {
    const S = 7, L = LH, o = document.createElement('canvas');
    o.width = c.width; o.height = c.height + 2 * S + L; o.style.background = 'transparent';
    const g = o.getContext('2d'), x = t => (t - a) * pps, B = o.height;
    g.fillStyle = document.documentElement.dataset.theme === 'dark' ? '#1a1a1a' : '#fff';
    g.fillRect(0, L + S, c.width, c.height); g.drawImage(c, 0, L + S);
    g.fillStyle = 'rgba(128,128,128,.6)';
    g.fillRect(x(cd[4]), L, (cd[5] - cd[4]) * pps, 1); g.fillRect(x(cd[4]), B - 1, (cd[5] - cd[4]) * pps, 1);
    const all = (list || boutSyllables(cd)).slice(), labels = [];
    if (cd[1] >= 0 && !all.some(r => Math.abs(r[0] - cd[1]) < 1e-4)) all.push([cd[1], cd[2], cd[6], cd]);
    g.textAlign = 'center'; g.textBaseline = 'middle';
    let right = -Infinity;  // where the last letter ends: a letter that would run into it is left out
    for (const r of all) {
      const [on, off, ty] = r, me = Math.abs(on - cd[1]) < 1e-4, col = me ? sylInfo(cd).color : sylColor(ty);
      const w = Math.max(me ? 3 : 1, (off - on) * pps), xm = x(on) + w / 2, txt = me ? (sylInfo(cd).name === 'unsorted' ? '?' : sylInfo(cd).name) : sylName(ty);
      g.fillStyle = col;
      if (me) { g.fillRect(x(on), L + 1, w, S - 1); g.fillRect(x(on), B - S, w, S - 1); }
      else { g.fillRect(x(on), L + S - 3, w, 2); g.fillRect(x(on), B - S + 1, w, 2); }
      g.font = (me ? 'bold 11px' : 'bold 10px') + ' system-ui, sans-serif';
      const tw = g.measureText(txt).width + 6;
      if (!me && xm - tw / 2 < right - 2) continue;
      if (me) {
        g.fillRect(xm - tw / 2, 0, tw, L - 1); g.fillStyle = '#fff';
      }
      g.fillText(txt, xm, L / 2); right = xm + tw / 2;
      labels.push([Math.min(x(on), xm - tw / 2), Math.max(x(on) + w, xm + tw / 2), r, me]);
    }
    o.cwLabels = labels; o.cwTop = L + S;
    return o;
  }
  const span = (cd, bouts, au) => cd[1] >= 0 ? [cd[1], cd[2]] : (bouts.length ? bouts[0] : [0, Math.min(au.dur, 5)]);
  // The bouts to draw for file i's view: its own, those of the recordings stitched after it (au.parts),
  // and a bout that began in the previous recording (from before 0 s).
  function boutsIn(i, au) {
    const out = fileBouts(i).slice();
    for (const p of (au.parts || []).slice(1)) for (const b of fileBouts(p.i)) out.push([b[0] + p.at, b[1] + p.at]);
    for (const [k, v] of Object.entries(window.CW_JOIN || {}))
      if (v[0] === i) for (const b of fileBouts(+k)) if (b[1] > v[1]) out.push([b[0] - v[1], b[1] - v[1]]);
    return out.sort((u, v) => u[0] - v[0]);
  }
  // how far a view reads: a bout's end (into the next recording when it runs on), else the file
  const reach = cd => cd[3] === SYL || cd[3] === 1 ? 0 : cd[1] >= 0 ? cd[2] : (fileBouts(cd[0])[0] || [0, 0])[1];
  const audioFor = cd => audioSpan(cd[0], reach(cd));
  const aname = au => esc(au.parts ? au.parts.map(p => p.name).join(' + ') : au.file.name);
  function head(cd, bouts, au) {
    if (cd[3] === SYL) {
      const n = bouts.length, k = bouts.findIndex(b => Math.abs(b[0] - cd[4]) < 1e-3), s = sylInfo(cd);
      return `syllable <b style="color:${s.color}">${esc(s.name)}</b> (${Math.round((cd[2] - cd[1]) * 1000)} ms at ` +
        `${cd[1].toFixed(2)} s) in ${n > 1 && k >= 0 ? `bout ${k + 1} of ${n}` : 'its bout'} ` +
        `(${(cd[5] - cd[4]).toFixed(1)} s) &middot; ${aname(au)} (${au.dur.toFixed(0)} s)`;
    }
    const n = bouts.length, [a] = span(cd, bouts, au), k = bouts.findIndex(b => Math.abs(b[0] - a) < 1e-3);
    const inw = bouts.filter(x => x[1] > cd[1] && x[0] < cd[2]), j = inw.length === 1 ? bouts.indexOf(inw[0]) : -1;
    const what = cd[3] === 1 ? `Perch window ${cd[1].toFixed(1)}&ndash;${cd[2].toFixed(1)} s &middot; ` +
      (j >= 0 ? `in ${n > 1 ? `bout ${j + 1} of ${n}` : 'the only bout'} (${(inw[0][1] - inw[0][0]).toFixed(1)} s at ${inw[0][0].toFixed(1)} s)`
       : inw.length ? `in ${inw.length} bouts` : 'no song bout in it')
      : cd[1] >= 0 ? (n > 1 ? `bout ${k + 1} of ${n}` : 'the only bout') +
      ` (${(cd[2] - cd[1]).toFixed(1)} s at ${cd[1].toFixed(1)} s)` : `${n} song bout${n === 1 ? '' : 's'}`;
    return `${what} &middot; ${aname(au)} (${au.dur.toFixed(0)} s)` +
      (au.parts ? ` &middot; <span title="the song runs on from one recording into the next: shown and played as one">` +
                  `${au.parts.length} recordings, back to back</span>` : '');
  }

  // ---- the switch
  const problem = e => { msg.textContent = ' ' + (e && e.message || e); };
  cb.addEventListener('change', async () => {
    on = false; msg.textContent = ''; hide(); missing = false;
    if (!cb.checked) return;
    try {
      await loadList();
      await restore();
      on = cb.checked;
      try { await audio(0); } catch (e) { if (!(e instanceof NoAccess)) throw e; }
      showFolder();
    } catch (e) { problem(e); }
  });

  // ---- pop-up under the pointer
  const pop = document.createElement('div'); pop.id = 'cwpop'; document.body.appendChild(pop);
  let tok = 0, timer = 0, mx = 0, my = 0;
  document.addEventListener('mousemove', e => { mx = e.clientX; my = e.clientY; if (pop.style.display === 'block') place(); });
  function place() {
    const w = pop.offsetWidth, h = pop.offsetHeight;
    pop.style.left = (mx + 18 + w > innerWidth ? Math.max(4, mx - w - 18) : mx + 18) + 'px';
    pop.style.top = Math.min(Math.max(4, my - h / 2), innerHeight - h - 4) + 'px';
  }
  function hide() { tok++; clearTimeout(timer); pop.style.display = 'none'; }
  function say(html) { pop.innerHTML = '<div class="pt">' + html + '</div>'; pop.style.display = 'block'; place(); }
  function show(cd) {
    const t = ++tok; clearTimeout(timer);
    timer = setTimeout(() => audioFor(cd).then(au => {
      if (t !== tok) return;
      const bouts = boutsIn(cd[0], au), [on, off] = span(cd, bouts, au);
      pop.innerHTML = '<div class="pt">' + head(cd, bouts, au) + '</div>';
      if (cd[3] === SYL) {  // zoomed in: half a second either side, at 300 px/s
        const a = Math.max(0, on - 0.5), b = Math.min(au.dur, off + 0.5);
        pop.appendChild(marked(spectrogram(au, a, b, 300, 110), a, 300, cd));
      } else {
        // a bout whose syllables were cut (the syllable map): their letters above it, zoomed in to fit them
        const syls = cd[3] === 0 && cd[1] >= 0 ? boutSylsAt(cd[0], cd[1]) : [];
        const a = Math.max(0, on - (syls.length ? 0.3 : 1)),
              b = Math.min(au.dur, Math.max(off + (syls.length ? 0.3 : 1), a + 4), a + 12);
        const pps = syls.length ? Math.max(60, Math.min(200, 900 / (b - a))) : 60;
        const sp = spectrogram(au, a, b, pps, 110);
        pop.appendChild(syls.length ? marked(sp, a, pps, [cd[0], -1, -1, SYL, on, off, NaN], syls) : sp);
      }
      pop.style.display = 'block'; place();
    }).catch(e => { if (t === tok) say(esc(e.message)); }), 100);
  }

  // ---- player (the gallery's: moving line, click to play from a point)
  const modal = document.createElement('div'); modal.id = 'cwmodal';
  modal.innerHTML = '<div class="box"><button class="x" title="Close (Esc)">&times;</button><div class="body"></div></div>';
  document.body.appendChild(modal);
  const body = modal.querySelector('.body');
  let url = null, keys = null, rate = 1;
  let backTo = null, onClose = null;  // back to a selected region from a syllable opened from it; what closing it stops
  document.addEventListener('keydown', e => { if (keys && modal.style.display === 'flex') keys(e); });
  function close() {
    keys = null;
    if (onClose) { const f = onClose; onClose = null; f(); }
    body.querySelectorAll('audio').forEach(a => a.pause());
    body.innerHTML = ''; modal.style.display = 'none';
    document.body.style.paddingBottom = '';
    if (url) { URL.revokeObjectURL(url); url = null; }
  }
  // room under the page for the docked player, so the end of the page can still be scrolled to
  const dock = () => { const h = modal.querySelector('.box').offsetHeight; document.body.style.paddingBottom = h + 'px'; return h; };
  // scroll so that a point of a plot (px from the plot's corner) is in the free part of the window
  function reveal(gd, px, py) {
    const h = dock(), r = gd.getBoundingClientRect(), y = r.top + py, free = innerHeight - h;
    if (y < 50 || y > free - 30) window.scrollBy({top: y - free / 2, behavior: 'smooth'});
  }
  const closeAll = () => { backTo = null; close(); };
  modal.addEventListener('click', e => { if (e.target === modal) closeAll(); });
  modal.querySelector('.x').addEventListener('click', closeAll);
  document.addEventListener('keydown', e => { if (e.key === 'Escape') closeAll(); });
  // The audio is the whole recording, the spectrogram shows only a..b: play stops at b (on time:
  // a timer aimed at it, and every frame while visible), and play from there starts again at a.
  // Played on from past b (the audio bar), it is not stopped.
  function viewStop(au2, a, b) {
    let timer = 0, raf = 0, atEnd = false;  // stopped at b (and not moved since)
    const tick = () => {
      clearTimeout(timer); cancelAnimationFrame(raf);
      if (au2.paused) return;
      const left = b - au2.currentTime;
      if (left < -0.05) return;
      if (left <= 0.004) { au2.pause(); atEnd = true; return; }
      timer = setTimeout(tick, Math.max(4, Math.min(250, 1000 * left / (au2.playbackRate || 1) - 8)));
      raf = requestAnimationFrame(tick);
    };
    // (on play, the position reported can be some 60 ms past where it stopped: a flag, not the time)
    au2.addEventListener('seeking', () => { atEnd = false; });
    au2.addEventListener('play', () => { if (atEnd) { atEnd = false; au2.currentTime = a; } });
    ['playing', 'seeked', 'timeupdate', 'ratechange'].forEach(n => au2.addEventListener(n, tick));
  }
  async function open(cd) {
    hide();
    close();
    modal.style.display = 'flex';
    body.innerHTML = '<p class="note">reading the recording&hellip;</p>';
    let au;
    try { au = await audioFor(cd); } catch (e) {
      body.innerHTML = '<p class="note">' + esc(e.message) + '</p>';
      if (e.url) {  // playing is allowed even where reading is not
        const el = document.createElement('audio');
        el.controls = true; el.preload = 'auto'; el.src = e.url;
        el.addEventListener('loadedmetadata', () => { if (cd[1] >= 0) el.currentTime = Math.max(0, cd[1] - 0.3); }, {once: true});
        body.appendChild(el);
        el.play().catch(() => {});
      }
      showFolder();
      return;
    }
    const syl = cd[3] === SYL, bouts = syl ? fileBouts(cd[0]) : boutsIn(cd[0], au), [on, off] = span(cd, bouts, au), d = au.dur;
    const pps = syl ? 300 : 90, H = 140, M = syl ? 30 : 60;
    let a = 0, b = d;
    if (syl) { a = Math.max(0, cd[4] - 0.5); b = Math.min(d, cd[5] + 0.5); }
    if (b - a > M) { a = Math.floor(Math.min(Math.max(0, (on + off) / 2 - M / 2), d - M)); b = Math.min(d, a + M); }
    const px = t => ((t - a) * pps).toFixed(0), w = Math.max(40, Math.round((b - a) * pps));
    // Over the spectrogram: each bout's edges as lines (solid: the
    // bout of what was clicked; dashed: the file's other bouts). Under it, the same as a lane of
    // labelled bars, and for a Perch window (a dot of the sound map) a lane of its own with the window.
    let over = '', lanes = '';
    if (!syl) {
      const mine = cd[3] === 1 ? x => x[1] > cd[1] && x[0] < cd[2] : cd[1] >= 0 ? x => Math.abs(x[0] - on) < 1e-3 : () => true;
      let bars = '';
      bouts.forEach((x, j) => {
        if (x[1] <= a || x[0] >= b) return;
        const cls = mine(x) ? '' : ' o', lo = Math.max(a, x[0]), hi = Math.min(b, x[1]);
        for (const e of x) if (e >= a && e <= b) over += `<div class="exe${cls}" style="left:${px(e)}px"></div>`;
        const name = (bouts.length > 1 ? `bout ${j + 1} of ${bouts.length}` : 'song bout') + ` &middot; ${(x[1] - x[0]).toFixed(1)} s`;
        bars += `<div class="exbar${cls}" style="left:${px(lo)}px;width:${Math.max(3, (hi - lo) * pps).toFixed(0)}px" ` +
          `title="song ${name}: ${x[0].toFixed(2)}&ndash;${x[1].toFixed(2)} s"><span>${name}</span></div>`;
      });
      over += (au.parts || []).slice(1).filter(p => p.at > a && p.at < b)  // where one recording ends and the next starts
        .map(p => `<div class="exj" style="left:${px(p.at)}px"><span>${esc(p.name)} &rarr;</span></div>`).join('');
      lanes = `<div class="exlane">${bars}</div>`;
      if (cd[3] === 1) {
        const wa = Math.max(a, cd[1]), wz = Math.min(b, cd[2]);
        lanes += `<div class="exlane"><div class="exwin" style="left:${px(wa)}px;width:${Math.max(3, (wz - wa) * pps).toFixed(0)}px" ` +
          `title="the 5 s window Perch scored: the dot you clicked on the sound map"><span>Perch window ` +
          `${cd[1].toFixed(1)}&ndash;${cd[2].toFixed(1)} s (the dot you clicked)</span></div></div>`;
      }
    }
    const step = syl ? 0.5 : 5, tick = syl ? pps / 10 : pps;  // ruler: labels every step s, ticks every 0.1 / 1 s
    let ticks = '';
    for (let t = Math.ceil(a / step) * step; t <= b + 1e-9; t += step)
      ticks += `<span style="left:${px(t)}px">${syl ? t.toFixed(1) : t}s</span>`;
    url = URL.createObjectURL(au.file);
    const ctl = syl ? '<div class="exc">' + (backTo ? '<button type="button" data-k="back" title="back to the selected region">' +
      '&#9664; back to the region</button> ' : '') + '<button type="button" data-k="s">&#9654; syllable <kbd>S</kbd></button> ' +
      '<button type="button" data-k="b">&#9654; whole bout <kbd>B</kbd></button> <label>speed <select>' +
      [1, 0.5, 0.25].map(v => `<option value="${v}"${v === rate ? ' selected' : ''}>${v === 1 ? '1&times;' : v === 0.5 ?
        '&frac12;&times; (an octave lower)' : '&frac14;&times; (two octaves lower)'}</option>`).join('') +
      '</select></label> <button type="button" data-k="m" title="Scroll the page to this syllable on the syllable map">' +
      '&#9678; show on the map</button> <span class="note">the syllable plays first; &#9654; below plays on from there; click the ' +
      'spectrogram to play from any point, drag over it to play just that part (<kbd>space</kbd>: again). Letters and bars: this syllable (white letter, thick bar) and the others of ' +
      'the bout; click a letter (or press <kbd>&larr;</kbd> <kbd>&rarr;</kbd>) to go to that syllable</span></div>' : '';
    body.innerHTML = `<div class="ex" data-a="${a}" data-on="${on}" data-pps="${pps}"${syl ? ' data-pre="0.02"' : ''}>` +
      `<div class="exh">${head(cd, bouts, au)}</div>${ctl}<div class="exrow"><div class="exs"><div class="exw" style="width:${w}px">` +
      `${over}<div class="exp" style="left:${px(on)}px"></div>${lanes}` +
      `<div class="exr" style="background-position:${(-(a % (tick / pps)) * pps).toFixed(0)}px 0;` +
      `background-size:${tick}px 4px">${ticks}</div></div></div>` +
      `${syl ? '<canvas class="exm" title="the syllable map: this bout\'s syllables in order (dark: played so far)"></canvas>' : ''}</div>` +
      `<audio controls preload="auto" src="${url}"></audio></div>`;
    const ex = body.querySelector('.ex'), wr = ex.querySelector('.exw'), au2 = ex.querySelector('audio');
    const c = syl ? marked(spectrogram(au, a, b, pps, H - 12), a, pps, cd) : spectrogram(au, a, b, pps, H);
    c.title = '0-12 kHz; click to play from here, drag to play a part (space: again)';
    wr.insertBefore(c, wr.firstChild);
    window.cwInitEx(ex);
    viewStop(au2, a, b);
    if (!syl) { dock(); au2.play().catch(() => {}); return; }
    ex.querySelector('.exp').style.height = c.height + 'px';
    // the letters: click one to go to that syllable (its player, and its dot on the map)
    const go = r => open(norm(r[3]));
    const sib = (c.cwLabels || []).map(l => l[2]).sort((p, q) => p[0] - q[0]);
    const me = sib.findIndex(r => Math.abs(r[0] - cd[1]) < 1e-4);
    // (this syllable's own letter plays just it again, as S does, not the bout on from there)
    for (const [x0, x1, r, self] of c.cwLabels || []) {
      if (!self && (r.length < 4 || !r[3])) continue;
      const el = document.createElement('div'); el.className = 'exl';
      el.style.cssText = `left:${x0.toFixed(0)}px;width:${Math.max(8, x1 - x0).toFixed(0)}px;height:${LH}px`;
      el.title = self ? `this syllable (${sylName(cd[6])} at ${cd[1].toFixed(2)} s): click to play it again`
        : `syllable ${sylName(r[2])} at ${r[0].toFixed(2)} s: click to go to it`;
      el.addEventListener('click', e => { e.stopPropagation(); if (self) sylPlay(); else go(r); });
      wr.appendChild(el);
    }
    const gd = ring(cd);
    // Where the playback is: a box around the letter of the syllable playing, and on the small map
    // the bout's way through the syllable map, dark up to that syllable.
    const now = document.createElement('div'); now.className = 'exnow'; wr.appendChild(now);
    const mm = ex.querySelector('.exm'), dots = gd ? mapDots(gd) : null, way = sib.map(dotXY);
    const MW = 200, MH = c.height + 16, dpr = window.devicePixelRatio || 1, PAD = 8;
    mm.width = MW * dpr; mm.height = MH * dpr; mm.style.width = MW + 'px'; mm.style.height = MH + 'px';
    const mg = mm.getContext('2d');
    const sx = v => PAD + (v - dots.x0) / ((dots.x1 - dots.x0) || 1) * (MW - 2 * PAD);
    const sy = v => MH - PAD - (v - dots.y0) / ((dots.y1 - dots.y0) || 1) * (MH - 2 * PAD);
    let cur = -2;
    const drawMap = k => {
      mg.setTransform(dpr, 0, 0, dpr, 0, 0); mg.clearRect(0, 0, MW, MH);
      if (!dots) { mg.fillStyle = '#8a9097'; mg.font = '11px system-ui'; mg.fillText('no syllable map', 10, 20); return; }
      mg.fillStyle = 'rgba(0,0,0,.13)';
      for (let i = 0; i < dots.x.length; i++) mg.fillRect(sx(dots.x[i]) - .8, sy(dots.y[i]) - .8, 1.6, 1.6);
      let prev = null;
      way.forEach((p, i) => {
        if (!p) return;
        if (prev) {
          mg.strokeStyle = i <= k ? 'rgba(20,20,20,.85)' : 'rgba(0,0,0,.16)'; mg.lineWidth = i <= k ? 1.6 : 1;
          mg.beginPath(); mg.moveTo(sx(prev[0]), sy(prev[1])); mg.lineTo(sx(p[0]), sy(p[1])); mg.stroke();
        }
        prev = p;
      });
      way.forEach((p, i) => {
        if (!p) return;
        const r = i === me ? 5 : 3.2;
        mg.globalAlpha = k < 0 || i <= k || i === me ? 1 : .45;
        mg.fillStyle = sylColor(sib[i][2]); mg.strokeStyle = '#fff'; mg.lineWidth = 1;
        mg.beginPath(); mg.arc(sx(p[0]), sy(p[1]), r, 0, 7); mg.fill(); mg.stroke();
      });
      mg.globalAlpha = 1;
      if (k >= 0 && way[k]) {
        mg.strokeStyle = '#1e88e5'; mg.lineWidth = 2.2;
        mg.beginPath(); mg.arc(sx(way[k][0]), sy(way[k][1]), 8, 0, 7); mg.stroke();
      }
    };
    const lab = c.cwLabels || [];
    const follow = () => {
      const tt = au2.currentTime;
      let k = -1;
      // (S and this syllable's letter start 20 ms early and after S the playhead waits there: that is
      // this syllable's time, not the one before's)
      for (let i = 0; i < sib.length; i++) if (sib[i][0] <= tt + 0.03) k = i;
      if (k >= 0 && tt > sib[k][1] + 0.15 && k === sib.length - 1 && tt > cd[5] + 0.1) k = sib.length;  // after the bout
      if (k !== cur) {
        cur = k; drawMap(k);
        if (gd && gd === ringed) {  // on the big map too: a blue ring on the syllable playing
          const p = k >= 0 && k < sib.length ? way[k] : null, t = gd.data[sib[me][5]];
          Plotly.relayout(gd, {shapes: (gd.layout.shapes || []).filter(z => z.name !== 'cwnow').concat(p ? [{type: 'circle',
            name: 'cwnow', xref: t.xaxis || 'x', yref: t.yaxis || 'y', xsizemode: 'pixel', ysizemode: 'pixel', xanchor: p[0],
            yanchor: p[1], x0: -7, x1: 7, y0: -7, y1: 7, line: {color: '#1e88e5', width: 2.5}, layer: 'above'}] : [])});
        }
        const L = k >= 0 && k < sib.length ? lab.find(l => l[2] === sib[k]) : null;
        now.style.display = L ? 'block' : 'none';
        if (L) { now.style.left = (L[0] - 2).toFixed(0) + 'px'; now.style.width = (L[1] - L[0] + 4).toFixed(0) + 'px'; }
      }
    };
    let fr = 0;
    const loop = () => { cancelAnimationFrame(fr); follow(); if (!au2.paused) fr = requestAnimationFrame(loop); };
    ['playing', 'seeked', 'timeupdate', 'pause'].forEach(n => au2.addEventListener(n, loop));
    drawMap(-1);
    const near = ev => {
      const r = mm.getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top;
      let best = -1, bd = 81;
      way.forEach((p, i) => { if (!p) return; const d = (sx(p[0]) - x) ** 2 + (sy(p[1]) - y) ** 2; if (d < bd) { bd = d; best = i; } });
      return best;
    };
    mm.addEventListener('mousemove', ev => {
      const i = near(ev);
      mm.style.cursor = i >= 0 && i !== me ? 'pointer' : 'default';
      mm.title = i >= 0 ? `syllable ${sylName(sib[i][2])} at ${sib[i][0].toFixed(2)} s (${i + 1} of ${sib.length} in the bout)` +
        (i !== me ? ': click to go to it' : '') : 'the syllable map: this bout\'s syllables in order (dark: played so far)';
    });
    mm.addEventListener('click', ev => { const i = near(ev); if (i >= 0 && i !== me && sib[i][3]) go(sib[i]); });
    // the syllable's dot on the map in view above the player
    const showDot = () => {
      const p = gd && way[me], fl = gd && gd._fullLayout;
      if (!p || !fl) { dock(); return; }
      const t = gd.data[sib[me][5]], xa = fl[(t.xaxis || 'x').replace('x', 'xaxis')], ya = fl[(t.yaxis || 'y').replace('y', 'yaxis')];
      reveal(gd, xa._offset + xa.l2p(p[0]), ya._offset + ya.l2p(p[1]));
    };
    ex.querySelector('[data-k=m]').addEventListener('click', showDot);
    const bk = ex.querySelector('[data-k=back]');
    if (bk) bk.addEventListener('click', () => backTo && backTo());
    setTimeout(showDot, 30);
    // Syllable: S plays just it (also on opening), B the whole bout; the player's own play button and
    // a click on the spectrogram play on from there, without stopping. After S the playhead goes back
    // to the syllable's start, so play continues from the syllable.
    const setRate = v => { rate = v; au2.playbackRate = v; au2.preservesPitch = au2.mozPreservesPitch = au2.webkitPreservesPitch = false; };
    setRate(rate);
    let stopAt = null, back = null, timer = 0, raf = 0, since = 0;
    const s0 = Math.max(0, cd[1] - 0.02);
    // Stop at stopAt: checked on every frame while visible, by a timer aimed at it (also in a background
    // tab, where frames stop) and on timeupdate.
    const check = () => {
      clearTimeout(timer); cancelAnimationFrame(raf);
      if (stopAt === null || au2.paused) return;
      const left = stopAt - au2.currentTime;
      if (left <= 0.004) {
        au2.pause(); stopAt = null;
        if (back !== null) { au2.currentTime = back; ex.cwSeek(back); back = null; }  // (cwSeek alone skips small moves)
        return;
      }
      timer = setTimeout(check, Math.max(4, Math.min(250, 1000 * left / (au2.playbackRate || 1) - 8)));
      raf = requestAnimationFrame(check);
    };
    const part = (s, e, ret) => {
      since = performance.now(); stopAt = e; back = ret; au2.currentTime = Math.max(0, s); ex.cwPlay(Math.max(0, s)); check();
    };
    const sylPlay = () => part(s0, cd[2] + 0.02, s0);
    const boutPlay = () => part(cd[4] - 0.05, cd[5] + 0.05, null);
    const free = () => { stopAt = null; back = null; clearTimeout(timer); cancelAnimationFrame(raf); };
    wr.addEventListener('click', free);  // from a point: play on
    ex.addEventListener('cwsel', free);  // an interval dragged on the spectrogram: it has its own stop
    ['playing', 'seeked', 'timeupdate', 'ratechange'].forEach(n => au2.addEventListener(n, check));
    // paused by the user in the middle of S / B: play then goes on freely (a pause from before S / B is not that)
    au2.addEventListener('pause', e => {
      if (stopAt !== null && e.timeStamp > since && au2.currentTime < stopAt - 0.004) free();
    });
    ex.querySelector('[data-k=s]').addEventListener('click', sylPlay);
    ex.querySelector('[data-k=b]').addEventListener('click', boutPlay);
    ex.querySelector('select').addEventListener('change', e => setRate(+e.target.value));
    keys = e => {
      if (e.defaultPrevented) return;  // space taken by an interval dragged on the spectrogram
      if (e.target && /^(SELECT|INPUT|TEXTAREA)$/.test(e.target.tagName)) return;
      if (e.key === 's' || e.key === 'S') { e.preventDefault(); sylPlay(); }
      else if (e.key === 'b' || e.key === 'B') { e.preventDefault(); boutPlay(); }
      else if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight') && me >= 0) {
        const r = sib[me + (e.key === 'ArrowLeft' ? -1 : 1)];
        if (r && r[3]) { e.preventDefault(); go(r); }
      }
      else if (e.key === ' ' && !(e.target && e.target.tagName === 'BUTTON')) {  // space: play on / pause
        e.preventDefault(); if (au2.paused) { free(); au2.play(); } else au2.pause();
      }
    };
    sylPlay();
  }

  // ---- a region of the syllable map (box or lasso select): what it holds (types, days), a random
  // pick of its syllables side by side, played one after another
  const PICK = 40;
  let gap = 0.5, actx = null, selState = null, selTok = 0;
  const shuffle = a => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
  const notOurs = z => !/^cw(sel|now|las)$/.test(z.name || '');
  function lasShapes(S) {
    const gd = S.gd, pick = S.order.slice(0, S.n);
    if (!window.Plotly || !gd.layout || !pick.length) return;
    const t0 = gd.data[pick[0].ti] || {}, xr = t0.xaxis || 'x', yr = t0.yaxis || 'y', now = pick[S.cur];
    const c = (p, r, col, w, name) => ({type: 'circle', name, xref: xr, yref: yr, xsizemode: 'pixel', ysizemode: 'pixel',
      xanchor: p.x, yanchor: p.y, x0: -r, x1: r, y0: -r, y1: r, line: {color: col, width: w}, layer: 'above'});
    Plotly.relayout(gd, {shapes: (gd.layout.shapes || []).filter(notOurs).concat(
      pick.map(p => c(p, 4.5, 'rgba(255,255,255,.9)', 2.5, 'cwlas')), pick.map(p => c(p, 4.5, '#222', 1, 'cwlas')),  // light and dark pages
      now ? [c(now, 10, '#fff', 4, 'cwnow'), c(now, 10, '#1e88e5', 2.5, 'cwnow')] : [])});
  }
  // a syllable of the pick: half a second either side kept, for its spectrograms and its sound
  async function selLoad(it) {
    if (it.ctx) return it;
    const au = await audio(it.cd[0]), a0 = Math.max(0, it.cd[1] - 0.5), b0 = Math.min(au.dur, it.cd[2] + 0.5);
    it.ctx = au.x.slice(Math.floor(a0 * au.sr), Math.ceil(b0 * au.sr));
    it.sr = au.sr; it.a0 = a0; it.b0 = b0; it.file = au.file.name;
    return it;
  }
  function selTile(it, H) {  // just the syllable (40 ms either side), 300 px a second like the player
    const pps = 300, c = spectrogram({x: it.ctx, sr: it.sr}, 0, it.b0 - it.a0, pps, H);
    const x0 = Math.max(0, (it.cd[1] - 0.04 - it.a0) * pps), w = Math.round(Math.max(16, Math.min(c.width - x0, (it.cd[2] - it.cd[1] + 0.08) * pps)));
    const t = document.createElement('canvas'); t.width = w; t.height = H;
    t.getContext('2d').drawImage(c, x0, 0, w, H, 0, 0, w, H);
    return t;
  }
  const textOf = it => { const t = it.gd.data[it.ti], a = t && t.text; return a && a[it.pi] ? String(a[it.pi]) : sylName(it.cd[6]); };
  function onSelected(gd, ev) {
    const pts = ((ev && ev.points) || []).map(p => ({cd: norm(p.customdata), gd, ti: p.curveNumber,
      pi: p.pointNumber !== undefined ? p.pointNumber : p.pointIndex, x: +p.x, y: +p.y}))
      .filter(p => p.cd && p.cd[3] === SYL && isFinite(p.x) && isFinite(p.y));
    if (!pts.length) return;
    showSel({gd, pts, order: shuffle(pts.slice()), n: Math.min(PICK, pts.length), cur: -1});
  }
  function selSummary(S) {
    const tot = S.pts.length, by = new Map();
    S.pts.forEach(p => by.set(p.cd[6], (by.get(p.cd[6]) || 0) + 1));
    const chips = [...by].sort((u, v) => v[1] - u[1]).map(([ty, n]) =>
      `<span class="selt" title="${ty < 0 ? 'not sorted into a type' : 'type ' + esc(sylName(ty))}"><b style="color:${sylColor(ty)}">&#9632; ` +
      `${esc(sylName(ty))}</b> ${n.toLocaleString()} <span>(${Math.round(100 * n / tot)}%)</span></span>`).join('');
    const D = window.CW_SYLDAYS || {days: [], n: []}, nd = D.days.length, per = new Array(nd).fill(0);
    S.pts.forEach(p => { const d = Math.round(p.cd[7]); if (d >= 0 && d < nd) per[d]++; });
    let days = '';
    if (nd) {
      const got = per.map((n, d) => n ? d : -1).filter(d => d >= 0);
      let acc = 0, half = got[0];
      for (const d of got) { acc += per[d]; if (acc >= tot / 2) { half = d; break; } }
      days = got.length ? `<div>days: ${esc(D.days[got[0]])} &ndash; ${esc(D.days[got[got.length - 1]])}` +
        (got.length > 2 ? `, half of them by ${esc(D.days[half])}` : '') + '</div><canvas class="seld"></canvas>' : '';
    }
    return {html: `<div>types:</div><div>${chips}</div>${days}`, per, D};
  }
  function drawDays(cv, per, D) {
    const nd = per.length, W = 300, H = 44, B = 32, dpr = window.devicePixelRatio || 1, bw = W / Math.max(1, nd);
    cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + 'px'; cv.style.height = H + 'px';
    const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const mx = Math.max(1, ...per);
    g.fillStyle = 'rgba(128,128,128,.25)'; g.fillRect(0, B, W, 1);
    g.fillStyle = '#1e88e5';
    per.forEach((n, d) => { if (n) { const h = Math.max(1.5, (B - 2) * n / mx); g.fillRect(d * bw + .5, B - h, Math.max(1, bw - 1), h); } });
    g.fillStyle = '#8a9097'; g.font = '10px system-ui, sans-serif'; g.textBaseline = 'top';
    g.textAlign = 'left'; g.fillText(D.days[0] || '', 0, B + 3);
    g.textAlign = 'right'; g.fillText(D.days[nd - 1] || '', W, B + 3);
    cv.addEventListener('mousemove', ev => {
      const d = Math.min(nd - 1, Math.max(0, Math.floor((ev.clientX - cv.getBoundingClientRect().left) / bw)));
      cv.title = `${D.days[d]}: ${per[d]} of the region` + (D.n[d] ? ` (${(100 * per[d] / D.n[d]).toFixed(1)}% of that day's ${D.n[d]} syllables)` : '');
    });
  }
  function showSel(S) {
    hide(); close();
    const my = ++selTok;
    selState = S; backTo = () => showSel(S);
    modal.style.display = 'flex';
    const tot = S.pts.length, pick = S.order.slice(0, S.n), sum = selSummary(S);
    const rates = [1, 0.5, 0.25].map(v => `<option value="${v}"${v === rate ? ' selected' : ''}>${v === 1 ? '1&times;' :
      v === 0.5 ? '&frac12;&times;' : '&frac14;&times;'}</option>`).join('');
    const gaps = [0.1, 0.25, 0.5, 1, 2].map(v => `<option value="${v}"${v === gap ? ' selected' : ''}>${v} s</option>`).join('');
    body.innerHTML = `<div class="cwsel"><div class="exh"><b>${tot.toLocaleString()}</b> syllable${tot === 1 ? '' : 's'} in the region` +
      (tot > pick.length ? ` &middot; ${pick.length} of them, picked at random` : ' &middot; in random order') + '</div>' +
      (on ? '<div class="exc"><button type="button" data-k="p"></button><button type="button" data-k="prev" title="previous (&larr;)">&#9664;</button>' +
        '<button type="button" data-k="next" title="next (&rarr;)">&#9654;&#9654;</button> ' +
        `<label>gap <select data-k="gap">${gaps}</select></label> <label>speed <select data-k="rate">${rates}</select></label> ` +
        '<button type="button" data-k="new" title="another random pick from the region">&#8635; new pick</button>' +
        (tot > pick.length ? `<button type="button" data-k="more">+ ${Math.min(PICK, tot - pick.length)} more</button>` : '') +
        '<button type="button" data-k="m" title="Scroll the page to the region on the syllable map">&#9678; show on the map</button>' +
        ' <span class="note">click a spectrogram to hear it (double-click: open it in its bout); <kbd>space</kbd> play / pause, ' +
        '<kbd>&larr;</kbd> <kbd>&rarr;</kbd> previous / next; the pick is ringed on the map, the one playing in blue</span></div>'
        : '<p class="note">Tick &ldquo;Show spectrograms&rdquo; at the top of the page to see and hear these syllables.</p>') +
      `<div class="selrow">${on ? '<div class="selnow"><div class="seli"></div><div class="selc"></div></div>' : ''}` +
      `<div class="sels">${sum.html}</div></div>${on ? '<div class="selg"></div>' : ''}</div>`;
    const root = body.querySelector('.cwsel'), dcv = root.querySelector('.seld');
    if (dcv) drawDays(dcv, sum.per, sum.D);
    lasShapes(S);
    const centre = () => {
      const fl = S.gd._fullLayout, t = S.gd.data[S.pts[0].ti] || {};
      const xa = fl && fl[(t.xaxis || 'x').replace('x', 'xaxis')], ya = fl && fl[(t.yaxis || 'y').replace('y', 'yaxis')];
      if (!xa || !ya) { dock(); return; }
      const p = pick[S.cur] || {x: S.pts.reduce((m, q) => m + q.x, 0) / tot, y: S.pts.reduce((m, q) => m + q.y, 0) / tot};
      reveal(S.gd, xa._offset + xa.l2p(p.x), ya._offset + ya.l2p(p.y));
    };
    let stopped = false, playing = false, src = null, timer = 0, ptok = 0, pb = null;
    onClose = () => {
      stopped = true; stop(); selState = null;
      if (window.Plotly && S.gd.layout) Plotly.relayout(S.gd, {shapes: (S.gd.layout.shapes || []).filter(notOurs)});
    };
    setTimeout(centre, 30);
    if (!on) { keys = null; return; }
    pb = root.querySelector('[data-k=p]');
    const now = root.querySelector('.selc'), info = root.querySelector('.seli'), gal = root.querySelector('.selg'), tiles = [];
    const label = () => { pb.innerHTML = playing ? '&#10074;&#10074; pause <kbd>space</kbd>' : '&#9654; play all <kbd>space</kbd>'; };
    label();
    function stop() {
      playing = false; clearTimeout(timer); ptok++;
      if (src) { src.onended = null; try { src.stop(); } catch (e) {} src = null; }
      if (pb) label();
    }
    const openIt = it => { backTo = () => showSel(S); open(it.cd); };
    // the one chosen: its tile outlined, its spectrogram (and its bout's letters) above, blue on the map
    async function choose(i) {
      const it = pick[i];
      if (!it) return null;
      S.cur = i;
      tiles.forEach((t, k) => t.classList.toggle('on', k === i));
      if (tiles[i]) tiles[i].scrollIntoView({block: 'nearest', inline: 'nearest'});
      lasShapes(S);
      info.innerHTML = `<b>${i + 1}</b> of ${pick.length} &middot; ${esc(textOf(it))} ` +
        '<button type="button" class="selo" title="its player, with its bout (back here from there)">open in its bout &#8599;</button>';
      info.querySelector('.selo').addEventListener('click', () => openIt(it));
      try { await selLoad(it); } catch (e) { now.innerHTML = '<p class="note">' + esc(e.message) + '</p>'; return null; }
      if (stopped || S.cur !== i) return it;
      info.firstChild && (info.querySelector('b').title = it.file);
      const c = marked(spectrogram({x: it.ctx, sr: it.sr}, 0, it.b0 - it.a0, 300, 98), it.a0, 300, it.cd);
      c.title = '0-12 kHz; click to hear it again';
      c.addEventListener('click', () => play(i, playing));
      now.innerHTML = ''; now.appendChild(c);
      return it;
    }
    // play the i-th (and, while "play all" is on, the next ones after a gap)
    async function play(i, chain) {
      const t = ++ptok;
      clearTimeout(timer);
      if (src) { src.onended = null; try { src.stop(); } catch (e) {} src = null; }
      if (i >= pick.length) { stop(); return; }
      const it = await choose(i);
      if (t !== ptok || stopped) return;
      if (!it || !it.ctx) { if (chain && playing) timer = setTimeout(() => play(i + 1, true), 200); return; }
      actx = actx || new (window.AudioContext || window.webkitAudioContext)();
      if (actx.state === 'suspended') await actx.resume();
      if (t !== ptok || stopped) return;
      const s0 = Math.max(0, Math.floor((it.cd[1] - 0.02 - it.a0) * it.sr)), s1 = Math.min(it.ctx.length, Math.ceil((it.cd[2] + 0.02 - it.a0) * it.sr));
      const y = it.ctx.slice(s0, Math.max(s0 + 1, s1)), r = Math.min(y.length >> 1, Math.round(0.004 * it.sr));
      for (let k = 0; k < r; k++) { const g = k / r; y[k] *= g; y[y.length - 1 - k] *= g; }  // no clicks at the ends
      const buf = actx.createBuffer(1, y.length, it.sr); buf.copyToChannel(y, 0);
      const s = actx.createBufferSource(); s.buffer = buf; s.playbackRate.value = rate; s.connect(actx.destination);
      src = s;
      s.onended = () => {
        if (src !== s) return;
        src = null;
        if (chain && playing) timer = setTimeout(() => { if (playing && t === ptok) { if (i + 1 < pick.length) play(i + 1, true); else stop(); } }, gap * 1000);
      };
      s.start();
    }
    const playAll = () => {
      if (playing) { stop(); return; }
      playing = true; label();
      play(S.cur < 0 || S.cur >= pick.length - 1 ? 0 : S.cur, true);
    };
    const step = d => { const j = S.cur + d; if (j >= 0 && j < pick.length) play(j, playing); };
    pb.addEventListener('click', playAll);
    root.querySelector('[data-k=prev]').addEventListener('click', () => step(-1));
    root.querySelector('[data-k=next]').addEventListener('click', () => step(1));
    root.querySelector('[data-k=gap]').addEventListener('change', e => { gap = +e.target.value; });
    root.querySelector('[data-k=rate]').addEventListener('change', e => { rate = +e.target.value; });
    root.querySelector('[data-k=new]').addEventListener('click', () => { S.order = shuffle(S.pts.slice()); S.cur = -1; showSel(S); });
    const more = root.querySelector('[data-k=more]');
    if (more) more.addEventListener('click', () => { S.n = Math.min(tot, S.n + PICK); showSel(S); });
    root.querySelector('[data-k=m]').addEventListener('click', centre);
    keys = e => {
      if (e.target && /^(SELECT|INPUT|TEXTAREA)$/.test(e.target.tagName)) return;
      if (e.key === ' ' && !(e.target && e.target.tagName === 'BUTTON')) { e.preventDefault(); playAll(); }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); step(-1); }
      else if (e.key === 'ArrowRight') { e.preventDefault(); step(1); }
    };
    // the gallery: a tile for each of the pick, filled in as the recordings are read (a file at a time)
    pick.forEach((it, i) => {
      const k = document.createElement('div'); k.className = 'selk wait';
      k.style.setProperty('--c', sylColor(it.cd[6]));
      k.style.width = Math.max(16, (it.cd[2] - it.cd[1] + 0.08) * 300).toFixed(0) + 'px';
      k.title = textOf(it) + ': click to hear it, double-click to open it in its bout';
      k.innerHTML = `<span>${esc(sylName(it.cd[6]))}</span>`;
      k.addEventListener('click', () => play(i, playing));
      k.addEventListener('dblclick', () => openIt(it));
      tiles.push(k); gal.appendChild(k);
    });
    if (S.cur >= 0) choose(S.cur);
    else info.innerHTML = 'click a spectrogram below, or &#9654; play all';
    (async () => {
      const todo = pick.map((it, i) => i).sort((p, q) => pick[p].cd[0] - pick[q].cd[0]);
      for (const i of todo) {
        if (stopped || my !== selTok) return;
        const it = pick[i], k = tiles[i];
        try {
          await selLoad(it);
          if (stopped || my !== selTok) return;
          k.classList.remove('wait'); k.style.width = '';
          k.insertBefore(it.tile || (it.tile = selTile(it, 64)), k.firstChild);
        } catch (e) { k.classList.remove('wait'); k.classList.add('bad'); k.title = e.message; }
        dock();
        await new Promise(r => setTimeout(r, 0));
      }
    })();
  }

  // ---- gallery examples whose relative link does not reach the recording: play from the folder
  document.querySelectorAll('.gallery .ex[data-fi]').forEach(ex => {
    const au = ex.querySelector('audio');
    au.addEventListener('error', () => {
      if (au.dataset.cw) return;
      au.dataset.cw = '1';
      openFile(+ex.dataset.fi).then(f => { au.src = URL.createObjectURL(f); au.play().catch(() => {}); }).catch(err => {
        const n = document.createElement('div');
        n.className = 'note'; n.textContent = err.message;
        ex.appendChild(n);
      });
    });
  });

  // for the syntax graph: a syllable's pop-up, its player, and its sound (just the syllable)
  window.cwSpec = {
    on: () => on,
    show: cd => { const c = norm(cd); if (on && c) show(c); },
    hide,
    open: cd => { const c = norm(cd); if (on && c) { backTo = null; open(c); } },
    clip: async cd => {
      const c = norm(cd), au = await audio(c[0]);
      const s0 = Math.max(0, Math.floor((c[1] - 0.01) * au.sr)), s1 = Math.min(au.x.length, Math.ceil((c[2] + 0.01) * au.sr));
      const y = au.x.slice(s0, Math.max(s0 + 1, s1)), r = Math.min(y.length >> 1, Math.round(0.004 * au.sr));
      for (let k = 0; k < r; k++) { const g = k / r; y[k] *= g; y[y.length - 1 - k] *= g; }
      return {x: y, sr: au.sr};
    },
    ctx: () => actx || (actx = new (window.AudioContext || window.webkitAudioContext)()),
    rate: () => rate,
  };

  // [data-cwopen]: a button that opens that recording in the player (spectrograms switched on first)
  document.addEventListener('click', async e => {
    const b = e.target.closest && e.target.closest('[data-cwopen]');
    if (!b) return;
    e.preventDefault();
    if (!on) {
      if (!cb.checked) { cb.checked = true; cb.dispatchEvent(new Event('change')); }
      for (let k = 0; k < 100 && !on && cb.checked; k++) await new Promise(r => setTimeout(r, 100));
      if (!on) return;
    }
    backTo = null; open(norm(+b.dataset.cwopen));
  });
  function hook() {
    document.querySelectorAll('.js-plotly-plot').forEach(gd => {
      if (gd._cw || !gd.on) return;
      gd._cw = true;
      const pt = ev => { const p = ev && ev.points && ev.points[0]; return p ? norm(p.customdata) : null; };
      gd.on('plotly_hover', ev => { const cd = on && pt(ev); if (cd) show(cd); });
      gd.on('plotly_unhover', () => { if (on) hide(); });
      gd.on('plotly_click', ev => { const cd = on && pt(ev); if (cd) { backTo = null; open(cd); } });
      gd.on('plotly_selected', ev => onSelected(gd, ev));
      gd.on('plotly_deselect', () => { if (selState && selState.gd === gd) closeAll(); });
    });
  }
  hook();
  window.addEventListener('load', hook);
  if (cb.checked) cb.dispatchEvent(new Event('change'));
})();
"""



def _anchor(aid: str, label: str, level: int = 1) -> str:
    """A place in the page's contents (a panel): `level` 2 = under a sub-heading."""
    return f'<span class="cwa" id="{aid}" data-toc="{html.escape(label)}" data-lv="{level}"></span>'


def _section(sid: str, title: str, body: str) -> str:
    """A part of the page: listed in the contents, can be folded away."""
    return f'<section class="cwsec" id="{sid}"><h2>{html.escape(title)}</h2>{body}</section>' if body else ""


def _fig_html(fig: go.Figure, top: int = 50) -> str:
    # Transparent backgrounds + mid-grey text/grid read well in both light and dark mode.
    grid = "rgba(128,128,128,0.25)"
    days_axis = isinstance(fig.layout.meta, dict) and "dayaxes" in fig.layout.meta  # 2-line labels
    fig.update_layout(template="plotly_white", margin=dict(l=50, r=20, t=top, b=70 if days_axis else 40),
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


# --------------------------------------------------------------- helpers --
TOD0 = pd.Timestamp("2000-01-01")      # time-of-day axes use this dummy date
BIN_MINUTES = [5, 10, 15, 30, 60]       # bin-size menu; base aggregation is 5 min
DEFAULT_BIN = 10


def _tod(ts: pd.Series, shift: int) -> pd.Series:
    """Time of day on a dummy date (so plotly shows HH:MM); a day runs from `shift` h to `shift` h."""
    sec = (ts - ts.dt.normalize()).dt.total_seconds().to_numpy()
    sec = np.where(sec < shift * 3600, sec + 86400, sec)
    return pd.Series(TOD0 + pd.to_timedelta(sec, unit="s"), index=ts.index)


def _tod_range(shift: int) -> list:
    return [TOD0 + pd.Timedelta(hours=shift), TOD0 + pd.Timedelta(hours=shift + 24)]


def _prepare(df: pd.DataFrame, day_start_hour: int) -> pd.DataFrame:
    df = df[df["rec_time"].notna()].copy()
    shifted = df["rec_time"] - pd.Timedelta(hours=day_start_hour)
    df["day"] = shifted.dt.date
    df["hour"] = df["rec_time"].dt.hour
    df["tod_ts"] = _tod(df["rec_time"], day_start_hour)
    done = df["t2_done"] == 1
    df["status"] = np.select(
        [df["is_song"] == 1,
         done & (df["t2_skipped"] == 1),
         done & df["is_song"].isna(),
         done & (df["vocal_windows"].fillna(0) > 0),
         done],
        ["song", "no bird sound", "unscored", "calls only", "no bird sound"], default="pending")
    song = df["status"] == "song"
    for col in ("song_bouts", "song_bout_sec"):
        if col not in df:
            df[col] = np.nan
    df["song_sec"] = df["song_sec"].fillna(0.0)
    df["duration"] = df["duration"].fillna(0.0)
    # Song time = summed bout durations (falls back to vocal seconds while bouts are not computed).
    df["song_time"] = np.where(song, df["song_bout_sec"].fillna(df["song_sec"]), 0.0)
    df["bouts"] = np.where(song, df["song_bouts"].fillna(0), 0).astype(int)
    return df


def _prepare_bouts(b: pd.DataFrame, song_paths: set, day_start_hour: int) -> pd.DataFrame:
    b = b[b["path"].isin(song_paths) & b["time"].notna()].copy()
    b["day"] = (b["time"] - pd.Timedelta(hours=day_start_hour)).dt.date
    b["tod_ts"] = _tod(b["time"], day_start_hour)
    b["score"] = b["score"].astype(float)
    return b


def _bin_menu(prop: str, x: float, y: float = 1.02, extra=None) -> dict:
    """Buttons that change the bin size of every histogram trace in the figure.
    `extra(minutes)` adds more properties to restyle with each size (e.g. colour ranges)."""
    return dict(type="buttons", direction="right", x=x, y=y, xanchor="left", yanchor="bottom",
                showactive=True, active=BIN_MINUTES.index(DEFAULT_BIN), pad=dict(r=2, t=2),
                buttons=[dict(label=f"{m} min", method="restyle",
                              args=[{prop: m * 60000} | (extra(m) if extra else {})])
                         for m in BIN_MINUTES], font=dict(size=11))


def _scale(c0: str, c1: str) -> list:
    """Colour scale whose zero is transparent (empty bins disappear in light and dark mode)."""
    return [[0, "rgba(0,0,0,0)"], [1e-6, c0], [1, c1]]


def _sina(days: np.ndarray, hours: np.ndarray, rng, width: float = 0.42, bw_h: float = 0.35) -> np.ndarray:
    """Horizontal offsets (in days) that spread each day's dots by their local density
    (a sina plot): dense times of day get wide spreads, lone dots stay near the centre."""
    off = np.zeros(len(hours))
    grid = np.arange(-1, 49) * 0.5  # half-hour grid over two days of hours (day shift can push past 24)
    kern = np.exp(-0.5 * (np.arange(-6, 7) * 0.5 / bw_h) ** 2)
    for d in np.unique(days):
        idx = np.flatnonzero(days == d)
        if len(idx) < 2:
            continue
        h = hours[idx]
        counts, _ = np.histogram(h, bins=np.append(grid, grid[-1] + 0.5) - 0.25)
        dens = np.convolve(counts, kern, mode="same")
        dens = np.interp(h, grid, dens / max(dens.max(), 1e-9))
        off[idx] = rng.uniform(-1, 1, len(idx)) * width * dens
    return off


# --------------------------------------------------------------- tables --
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
            "song bouts": f"{int(d['bouts'].sum()):,}",
            "song time": _fmt_min(d["song_time"].sum()),
            "first song": first.strftime("%H:%M") if pd.notna(first) else "-",
            "last song": last.strftime("%H:%M") if pd.notna(last) else "-",
            "clipped": int(d["clipped"].fillna(0).sum()),
            "errors": int(d["error"].notna().sum()),
        })
    cols = (["day"] if link_days else []) + ["source", "files", "recorded", "analysed", "song files", "% song",
                                             "song bouts", "song time", "first song", "last song", "clipped",
                                             "errors"]
    head = "".join(f'<th class="{"l" if c in ("day", "source") else ""}">{c}</th>' for c in cols)
    body = ""
    for r in sorted(rows, key=lambda r: (str(r["day"]), str(r["source"])), reverse=link_days):
        cells = []
        for c in cols:
            v = r[c]
            v = f'<a href="{v}.html">{v}</a>{_dn(v)}' if c == "day" else html.escape(str(v))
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
            "For real song detection give the bird song examples: starter clips from its own recordings, "
            "or songs in the species library (GUI: the bird&#39;s Song reference tab).</div>")


EXAMPLES_NOTE = ("Each row is the whole file (0&ndash;12 kHz; scroll sideways). Every song bout found in it is "
                 "marked: red edge lines on the spectrogram and a labelled red bar under it (solid for the example bout, "
                 "pale for the others). "
                 "Play starts at the bout and a blue line follows the sound; click the spectrogram to play "
                 "from that point, or drag over it to play just that part (space plays it again). Sound and file links need the recordings on this computer.")

BOUT_NOTE = ('<p class="note">Song bout = a run of song sound with no silence longer than {gap} s inside it '
             "(roughly one rendition, motifs and their short gaps included); song time = summed bout "
             "durations. A song file is a file with at least one song window, whatever its length.{join}</p>")
JOIN_NOTE = (" A bout that runs from the end of one recording into the next (back to back) counts once, "
             "with its first recording; the player shows the recordings as one.")


def daily_page(df_day: pd.DataFrame, bouts_day: pd.DataFrame, day: dt.date, days: list, cfg,
               model_tags: str, reports_dir: Path, ref: dict | None = None) -> str:
    sources = sorted(df_day["source"].astype(str).unique())
    song = df_day[df_day["status"] == "song"]
    shift = int(cfg["report"]["day_start_hour"])

    # this day's recordings, numbered for its plots, examples and table (the page's own list)
    a = df_day[df_day["t2_done"] == 1]
    from chirpwatcher.joins import part_paths
    files_js, fidx = inline_recordings(reports_dir, sorted(set(a["path"]) | set(bouts_day["path"])
                                                           | part_paths(bouts_day)), cfg["watch"]["roots"])
    files_js += _join_js(bouts_day, fidx)

    i = days.index(day)
    prev_l = f'<a href="{days[i - 1]}.html">&larr; {days[i - 1]}</a>' if i > 0 else ""
    next_l = f'<a href="{days[i + 1]}.html">{days[i + 1]} &rarr;</a>' if i + 1 < len(days) else ""
    parts = [f'<nav>{_station_link(cfg)}<a href="index.html">Overview</a>{prev_l}{next_l}</nav>',
             f"<h1>{_title_name(cfg)}{day}{_dn(day)} &middot; {html.escape(', '.join(sources))}</h1>",
             f'<div class="sub">Generated {dt.datetime.now():%Y-%m-%d %H:%M} &middot; model: {html.escape(model_tags)}</div>',
             _zero_shot_note(model_tags)]

    analysed = int((df_day["t2_done"] == 1).sum())
    calls = int((df_day["status"] == "calls only").sum())
    pending = int((df_day["status"] == "pending").sum())
    latest = df_day.loc[df_day["t2_done"] == 1, "rec_time"].max()
    first_b, last_b = (bouts_day["time"].min(), bouts_day["time"].max()) if len(bouts_day) else (None, None)
    parts.append(_cards([
        ("song bouts", f"{int(df_day['bouts'].sum()):,}"),
        ("song time", _fmt_min(df_day["song_time"].sum())),
        ("song files", f"{len(song):,} ({100 * len(song) / max(1, analysed):.0f}%)"),
        ("first / last song", f"{first_b:%H:%M} / {last_b:%H:%M}" if first_b is not None else "-"),
        ("calls-only files", f"{calls:,} ({100 * calls / max(1, analysed):.0f}%)"),
        ("files / recorded", f"{len(df_day):,} / {_fmt_min(df_day['duration'].sum())}"),
        ("analysed up to / pending", f"{latest:%H:%M} / {pending:,}" if pd.notna(latest) else f"- / {pending:,}"),
    ]))
    parts.append("<h2>Per source</h2>" + _summary_table(df_day))
    parts.append(files_js + SPEC_BAR.format(where="the score plot"))

    # Activity through the day: files by status, song time and bouts; bin size from the buttons.
    t0 = pd.Timestamp(day) + pd.Timedelta(hours=shift)
    xb = dict(start=t0, end=t0 + pd.Timedelta(days=1), size=DEFAULT_BIN * 60000)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.45, 0.3, 0.25],
                        subplot_titles=("Files (by result)", "Song time (minutes)", "Song bouts"))
    for st, c in STATUS_ORDER:
        d = df_day[df_day["status"] == st]
        if len(d):
            fig.add_histogram(x=d["rec_time"], xbins=xb, name=st, marker_color=c, legendgroup=st,
                              hovertemplate=f"%{{x}}<br>%{{y}} {st} files<extra></extra>", row=1, col=1)
    fig.add_histogram(x=bouts_day["time"], y=bouts_day["dur"] / 60, histfunc="sum", xbins=xb, name="song time",
                      marker_color=SONG_C, showlegend=False,
                      hovertemplate="%{x}<br>%{y:.2f} min song<extra></extra>", row=2, col=1)
    fig.add_histogram(x=bouts_day["time"], xbins=xb, name="song bouts", marker_color="#8c2f3c", showlegend=False,
                      hovertemplate="%{x}<br>%{y} bouts<extra></extra>", row=3, col=1)
    fig.update_layout(barmode="stack", height=640, bargap=0.05,
                      title="Activity through the day", legend=dict(orientation="h", y=-0.08),
                      updatemenus=[_bin_menu("xbins.size", x=1.0, y=1.02) | {"xanchor": "right"}])
    fig.update_xaxes(**_tod_axis(t0))
    fig.update_yaxes(rangemode="tozero")
    parts.append(_fig_html(fig, top=95))

    # Every analysed file: time of day vs. max song score; and every song bout (its spectrogram and
    # player from either; the bouts also frame the bouts in the player).
    fig = go.Figure()
    for src in sources:
        d = a[a["source"].astype(str) == src]
        fig.add_scattergl(x=d["rec_time"], y=d["song_score_max"], mode="markers", name=src,
                          marker=dict(size=5, opacity=0.6), customdata=_ids(d, False, fidx),
                          text=[Path(p).name for p in d["path"]],
                          hovertemplate="%{text}<br>%{x|%H:%M:%S}<br>score %{y:.2f}<extra></extra>")
    if len(bouts_day):
        fig.add_scattergl(x=bouts_day["time"], y=bouts_day["score"], mode="markers", name="song bouts",
                          marker=dict(size=6, opacity=0.6, color=SONG_C, symbol="diamond", line=dict(width=0)),
                          customdata=_ids(bouts_day, True, fidx),
                          text=[f"{du:.1f} s bout" for du in bouts_day["dur"]],
                          hovertemplate="%{x|%H:%M:%S} · score %{y:.2f} · %{text}<extra></extra>")
    thr = _threshold(cfg, df_day)
    fig.add_hline(y=thr, line_dash="dot", annotation_text=f"threshold {thr}")
    fig.update_layout(title="Max song score per file, and song bouts", height=360,
                      yaxis=dict(range=[-0.02, 1.02], title="score"), xaxis=_tod_axis(t0))
    parts.append(_fig_html(fig))

    # Song examples spread over the day.
    ex = pick_examples(bouts_day, 8)
    if len(ex):
        parts.append("<h2>Song examples</h2>"
                     '<p class="note">The best-scoring bout from each part of the day. ' + EXAMPLES_NOTE
                     + "</p>" + gallery(ex, reports_dir, all_bouts=bouts_day, file_index=fidx))

    # Top song files.
    top = song.sort_values(["song_time", "song_score_max"], ascending=False).head(int(cfg["report"]["top_n_files"]))
    if len(top):
        from chirpwatcher import archives
        from chirpwatcher.locate import here

        def name(p):  # play button (spectrogram and player in the page), and a link unless inside an archive
            btn = (f'<button type="button" class="cwplay" data-cwopen="{fidx[p]}" title="open its spectrogram and '
                   f'player">&#9654;</button> ' if p in fidx else "")
            n = html.escape(Path(p).name)
            q = here(p)  # where it is now
            return btn + (n if archives.split(q) is not None else f'<a href="{Path(q).as_uri()}">{n}</a>')
        rows = "".join(
            f'<tr><td class="l">{name(p)}</td>'
            f'<td class="l">{html.escape(str(s))}</td><td>{t:%H:%M:%S}</td><td>{dur:.1f}</td>'
            f"<td>{st:.1f}</td><td>{nb}</td><td>{sc:.2f}</td><td>{nw}/{nt}</td></tr>"
            for p, s, t, dur, st, nb, sc, nw, nt in zip(
                top["path"], top["source"], top["rec_time"], top["duration"], top["song_time"], top["bouts"],
                top["song_score_max"], top["song_windows"].fillna(0).astype(int),
                top["n_windows"].fillna(0).astype(int)))
        parts.append(
            f"<h2>Top {len(top)} song files (most song time)</h2>"
            '<div class="tbl"><table><thead><tr><th class="l">file</th><th class="l">source</th><th>time</th>'
            "<th>file (s)</th><th>song (s)</th><th>bouts</th><th>max score</th><th>song windows</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>")
    parts.append(BOUT_NOTE.format(gap=cfg["song"]["bout_gap_seconds"], join=JOIN_NOTE if cfg["song"].get("join_files", True) else ""))
    return _page(f"ChirpWatcher {day}", "".join(parts), ref=ref, bird=cfg.bird)


# --------------------------------------------------------------- overview --
def _heatmap(d: pd.DataFrame, b: pd.DataFrame, days: list, shift: int, title: str, events=()) -> str:
    """Day (x) by time of day (y, upwards), metric and bin size switchable in the page."""
    x0, x1 = _day_range(days)
    y0, y1 = _tod_range(shift)
    half = pd.Timedelta(minutes=2.5)

    def agg(day, tod, w):
        g = pd.DataFrame({"x": (pd.to_datetime(pd.Series(day).astype(str)) + pd.Timedelta(hours=12)).to_numpy(),
                          "y": (pd.Series(tod).dt.floor("5min") + half).to_numpy(), "z": np.asarray(w, float)})
        return g.groupby(["x", "y"], as_index=False)["z"].sum()

    song = d[d["status"] == "song"]
    metrics = [
        ("song time", agg(b["day"], b["tod_ts"], b["dur"] / 60), ("#f6c1c8", "#8c1d2c"), "min song"),
        ("song bouts", agg(b["day"], b["tod_ts"], np.ones(len(b))), ("#f6c1c8", "#8c1d2c"), "bouts"),
        ("song files", agg(song["day"], song["tod_ts"], np.ones(len(song))), ("#f6c1c8", "#8c1d2c"), "song files"),
        ("files", agg(d["day"], d["tod_ts"], np.ones(len(d))), ("#c6dbef", "#08306b"), "files"),
        ("recorded", agg(d["day"], d["tod_ts"], d["duration"] / 60), ("#c7e9c0", "#00441b"), "min recorded"),
    ]
    def zmax(g, minutes):
        """Largest bin at this bin size; the colour range is always [0, that] (1 when empty),
        so an empty map stays empty instead of being coloured around zero."""
        if g.empty:
            return 1.0
        k = ((g["y"] - y0).dt.total_seconds() // (minutes * 60)).astype(int)
        top = float(g.groupby([g["x"], k])["z"].sum().max())
        return top if top > 0 else 1.0

    fig = go.Figure()
    for i, (name, g, (c0, c1), unit) in enumerate(metrics):
        fig.add_histogram2d(
            x=g["x"], y=g["y"], z=g["z"], histfunc="sum", visible=(i == 0), name=name,
            xbins=dict(start=x0, end=x1, size=86400000),
            ybins=dict(start=y0, end=y1, size=DEFAULT_BIN * 60000),
            colorscale=_scale(c0, c1), zauto=False, zmin=0, zmax=zmax(g, DEFAULT_BIN), colorbar=dict(thickness=12, title=dict(text=unit, side="right")),
            hovertemplate=f"%{{x|%Y-%m-%d}} %{{y|%H:%M}}<br>%{{z:.3~g}} {unit}<extra></extra>")
    menus = [dict(type="buttons", direction="right", x=0, y=1.02, xanchor="left", yanchor="bottom",
                  showactive=True, active=0, pad=dict(r=2, t=2), font=dict(size=11),
                  buttons=[dict(label=m[0], method="update",
                                args=[{"visible": [j == i for j in range(len(metrics))]}])
                           for i, m in enumerate(metrics)]),
             _bin_menu("ybins.size", x=1.0, y=1.02,
                       extra=lambda m: {"zmax": [zmax(g, m) for _, g, _, _ in metrics]}) | {"xanchor": "right"}]
    fig.update_layout(title=dict(text=title, y=0.985), height=540, updatemenus=menus,
                      xaxis=_day_axis(x0, x1, len(days)), meta=dict(dayaxes=["xaxis"]),
                      yaxis=dict(type="date", range=[y0, y1], tickformat="%H:%M", dtick=7200000,
                                 title="time of day"))
    _add_events(fig, events, shift)
    return _fig_html(fig, top=95)


CUM_STEP_MIN = 5        # cumulative curves are sampled every 5 min
CUM_TYPICAL_DAYS = 7    # the "typical day" band: the days just before the latest one


def _cum_colors(n: int) -> list:
    """Old days pale blue-grey to recent days deep blue (the latest day gets the accent colour)."""
    from plotly.colors import sample_colorscale
    if n <= 0:
        return []
    return sample_colorscale([[0, "#c5d3e3"], [0.5, "#6f93bd"], [1, "#1f3f78"]],
                             [i / max(1, n - 1) for i in range(n)])


def _cumulative(d: pd.DataFrame, b: pd.DataFrame, days: list, shift: int) -> str:
    """Song accumulated over the day, one line per day: how much has the bird sung by this time,
    compared with the days before. The line of a day runs while it was recorded."""
    step = CUM_STEP_MIN * 60
    grid = np.arange(0, 86400 + 1, step)                        # seconds since the day starts
    xs = [TOD0 + pd.Timedelta(hours=shift) + pd.Timedelta(seconds=int(g)) for g in grid]
    x_str = [t.strftime("%Y-%m-%d %H:%M") for t in xs]

    def since_start(tod: pd.Series) -> np.ndarray:
        return (tod - TOD0).dt.total_seconds().to_numpy() - shift * 3600

    f_start = since_start(d["tod_ts"])
    f_end = f_start + d["duration"].to_numpy(float)
    b_end = since_start(b["tod_ts"]) + b["dur"].to_numpy(float)
    metrics = [("song time", "min of song", b_end, b["dur"].to_numpy(float) / 60, b["day"].to_numpy()),
               ("song bouts", "song bouts", b_end, np.ones(len(b)), b["day"].to_numpy()),
               ("recorded", "h recorded", f_end, d["duration"].to_numpy(float) / 3600, d["day"].to_numpy())]
    f_day = d["day"].to_numpy()

    curves = {m[0]: [] for m in metrics}       # per metric: one array per day (NaN where not recorded)
    for day in days:
        on = f_day == day
        if not on.any():
            for m in metrics:
                curves[m[0]].append(np.full(len(grid), np.nan))
            continue
        lo = np.floor(f_start[on].min() / step) * step
        hi = np.ceil(min(f_end[on].max(), 86400) / step) * step
        cover = (grid >= lo) & (grid <= hi)
        for name, _, t, w, dd in metrics:
            sel = dd == day
            order = np.argsort(t[sel])
            cum = np.concatenate([[0.0], np.cumsum(w[sel][order])])
            y = cum[np.searchsorted(t[sel][order], grid, side="right")]
            curves[name].append(np.where(cover, y, np.nan))

    n = len(days)
    latest = n - 1
    prev = list(range(max(0, latest - CUM_TYPICAL_DAYS), latest))
    band = len(prev) >= 3
    colors = _cum_colors(n - 1) + [SONG_C]
    labels = [f"{pd.Timestamp(day):%b %d}" for day in days]

    def r(a):
        return [None if not np.isfinite(v) else round(float(v), 3) for v in a]

    def band_of(name):
        """Median and middle 50% of the typical days at each time (where at least 3 were recorded)."""
        if not band:
            return None
        a = np.array([curves[name][i] for i in prev])
        ok = np.isfinite(a).sum(axis=0) >= 3
        with np.errstate(all="ignore"):
            q = np.nanpercentile(np.where(ok, a, 0), [25, 50, 75], axis=0)
        return [np.where(ok, v, np.nan) for v in q]

    def summary(name, unit):
        """Where the latest day stands now against the typical days at the same time of day."""
        y = curves[name][latest]
        k = np.flatnonzero(np.isfinite(y))
        if not len(k):
            return ""
        k = k[-1]
        when = xs[k].strftime("%H:%M")
        txt = f"<b>{labels[latest]}</b> by {when}: <b>{y[k]:.3g}</b> {unit}"
        if band:
            at = np.array([curves[name][i][k] for i in prev])
            at = at[np.isfinite(at)]
            if len(at) >= 3:
                rank = int((at < y[k]).sum())
                txt += (f" · the {len(prev)} days before, by {when}: median {np.median(at):.3g} "
                        f"(range {at.min():.3g}–{at.max():.3g}); higher than {rank} of {len(at)}")
        return txt

    fig = go.Figure()
    first = metrics[0][0]
    bq = band_of(first)
    # The band of the days before the focus day: always 3 traces, as the page can make any day the focus.
    nb = len(prev)
    fig.add_scatter(x=x_str, y=r(bq[0]) if bq else [], mode="lines", line=dict(width=0), hoverinfo="skip",
                    showlegend=False, legendgroup="typ")
    fig.add_scatter(x=x_str, y=r(bq[2]) if bq else [], mode="lines", line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(128,128,128,0.22)", name=f"middle 50% of the {nb} days before",
                    legendgroup="typ", hoverinfo="skip", legendrank=2000)
    fig.add_scatter(x=x_str, y=r(bq[1]) if bq else [], mode="lines", line=dict(color="#8a9097", width=2, dash="dash"),
                    name=f"median of the {nb} days before", legendgroup="typ", legendrank=2001,
                    hovertemplate="median of the days before: %{y:.3~g}<extra></extra>")
    n_band = 3
    for i, day in enumerate(days):
        y = curves[first][i]
        last = i == latest
        k = np.flatnonzero(np.isfinite(y))
        size = np.zeros(len(grid))
        if last and len(k):
            size[k[-1]] = 9
        fig.add_scatter(x=x_str, y=r(y), mode="lines+markers" if last else "lines", name=labels[i],
                        meta=str(day), legendrank=1000 - i,
                        line=dict(color=colors[i], width=3.2 if last else 1.6, shape="linear"),
                        marker=dict(size=size.tolist(), color=colors[i]),
                        opacity=1 if last else 0.85,
                        visible=True if i >= n - CUM_TYPICAL_DAYS - 1 else "legendonly",
                        hovertemplate="%{fullData.name}: %{y:.3~g}<extra></extra>")

    def ann(text):
        return [dict(text=text, xref="paper", yref="paper", x=0, y=1.0, xanchor="left", yanchor="bottom",
                     showarrow=False, align="left", font=dict(size=12))] if text else []

    # The buttons only tell the page script (SOFAR_JS) what to show: the metric, how many days, the focus day.
    spans = [(f"last {k} days", k) for k in (CUM_TYPICAL_DAYS + 1, 15, 31) if k < n] + [("all days", n)]
    menus = [dict(type="buttons", direction="right", x=0, y=1.10, xanchor="left", yanchor="bottom", showactive=True,
                  active=0, pad=dict(r=2, t=2), font=dict(size=11), name="metric",
                  buttons=[dict(label=m[0], method="skip") for m in metrics]),
             dict(type="dropdown", direction="down", x=0.56, y=1.10, xanchor="right", yanchor="bottom",
                  showactive=True, active=0, pad=dict(r=2, t=2), font=dict(size=11), name="focus",
                  buttons=[dict(label=f"focus: {labels[i]}", method="skip") for i in range(n - 1, -1, -1)]),
             dict(type="buttons", direction="right", x=1, y=1.10, xanchor="right", yanchor="bottom", showactive=True,
                  active=0, pad=dict(r=2, t=2), font=dict(size=11), name="span",
                  buttons=[dict(label=lab, method="skip") for lab, _ in spans])]
    sofar = dict(metrics=[[m[0], m[1]] for m in metrics], curves=[[r(c) for c in curves[m[0]]] for m in metrics],
                 labels=labels, song=SONG_C, typical=CUM_TYPICAL_DAYS, spans=[k for _, k in spans],
                 when=[t.strftime("%H:%M") for t in xs], nband=n_band)
    fig.update_layout(
        title=dict(text="Song so far, by time of day (one line per day: the focus day in red, the days before "
                        "it in blues, darker = closer to it)", y=0.985),
        height=560, updatemenus=menus, annotations=ann(summary(first, metrics[0][1])),
        hovermode="x unified", meta=dict(daytraces=True, sofar=sofar),
        legend=dict(font=dict(size=11), itemclick="toggle", itemdoubleclick="toggleothers"),
        xaxis=dict(type="date", title="time of day", hoverformat="%H:%M", **_tod_axis(TOD0 + pd.Timedelta(hours=shift))),
        yaxis=dict(title=metrics[0][1], rangemode="tozero"))
    return f'<div class="cwsofar">{_fig_html(fig, top=120)}<script>{SOFAR_JS}</script></div>'


# The "song so far" panel's buttons (metric, how many days, focus day) are drawn by the page: any day
# can be the focus, with the band of the days before it and the line saying where it stands.
SOFAR_JS = r"""
(function () {
  const host = document.currentScript.parentElement;  // div.cwsofar: this panel
  function go() {
    const gd = host && host.querySelector('.js-plotly-plot');
    if (!gd || !gd.layout || !gd.on || !window.Plotly) { setTimeout(go, 200); return; }
    const M = gd.layout.meta.sofar, n = M.labels.length, NB = M.nband;
    const S = {m: 0, k: n - 1, span: M.spans[0]};
    const stops = [[197, 211, 227], [111, 147, 189], [31, 63, 120]];
    const ramp = f => { const s = f <= 0.5 ? 0 : 1, g = f <= 0.5 ? f * 2 : (f - 0.5) * 2;
      return 'rgb(' + stops[s].map((c, i) => Math.round(c + (stops[s + 1][i] - c) * g)).join(',') + ')'; };
    const ok = v => v !== null && v !== undefined && isFinite(v);
    const fmt = v => String(+(+v).toPrecision(3));
    const q = (a, p) => { const s = a.slice().sort((x, y) => x - y), h = (s.length - 1) * p, l = Math.floor(h);
      return s[l] + (s[Math.min(l + 1, s.length - 1)] - s[l]) * (h - l); };
    const lastOk = a => { for (let j = a.length - 1; j >= 0; j--) if (ok(a[j])) return j; return -1; };
    function refresh() {
      const cur = M.curves[S.m], k = S.k, unit = M.metrics[S.m][1], fl = M.labels[k];
      const prev = []; for (let i = Math.max(0, k - M.typical); i < k; i++) prev.push(i);
      const lo = [], md = [], hi = [];
      for (let t = 0; t < M.when.length; t++) {
        const v = prev.map(i => cur[i][t]).filter(ok), b = prev.length >= 3 && v.length >= 3;
        lo.push(b ? q(v, 0.25) : null); md.push(b ? q(v, 0.5) : null); hi.push(b ? q(v, 0.75) : null);
      }
      Plotly.restyle(gd, {y: [lo, hi, md], name: ['', 'middle 50% of the ' + prev.length + ' days before ' + fl,
                                                  'median of the ' + prev.length + ' days before ' + fl]}, [0, 1, 2]);
      const from = S.span >= n ? 0 : Math.max(0, k - S.span + 1);
      const idx = [], ys = [], vis = [], col = [], wid = [], mode = [], size = [], op = [];
      for (let i = 0; i < n; i++) {
        idx.push(NB + i); ys.push(cur[i]);
        vis.push(i >= from && i <= k ? true : 'legendonly');
        const sz = cur[i].map(() => 0);
        if (i === k) { const j = lastOk(cur[i]); if (j >= 0) sz[j] = 9; }
        col.push(i === k ? M.song : i < k ? ramp(k > 1 ? i / (k - 1) : 1) : '#c0c5c9');
        wid.push(i === k ? 3.2 : 1.6); mode.push(i === k ? 'lines+markers' : 'lines');
        size.push(sz); op.push(i === k ? 1 : 0.85);
      }
      Plotly.restyle(gd, {y: ys, visible: vis, 'line.color': col, 'marker.color': col, 'line.width': wid,
                          mode: mode, 'marker.size': size, opacity: op}, idx);
      let txt = '';
      const y = cur[k], j = lastOk(y);
      if (j >= 0) {
        const when = M.when[j];
        txt = '<b>' + fl + '</b> by ' + when + ': <b>' + fmt(y[j]) + '</b> ' + unit;
        const at = prev.map(i => cur[i][j]).filter(ok);
        if (prev.length >= 3 && at.length >= 3) {
          const rank = at.filter(v => v < y[j]).length;
          txt += ' · the ' + prev.length + ' days before, by ' + when + ': median ' + fmt(q(at, 0.5)) +
                 ' (range ' + fmt(Math.min(...at)) + '–' + fmt(Math.max(...at)) + '); higher than ' + rank +
                 ' of ' + at.length;
        }
      }
      const a0 = (gd.layout.annotations || [])[0] || {xref: 'paper', yref: 'paper', x: 0, y: 1, xanchor: 'left',
        yanchor: 'bottom', showarrow: false, align: 'left', font: {size: 12}};
      Plotly.relayout(gd, {'yaxis.title.text': unit, annotations: txt ? [Object.assign({}, a0, {text: txt})] : []});
    }
    gd.on('plotly_buttonclicked', ev => {
      const name = ev.menu && ev.menu.name, a = ev.active;
      if (name === 'metric') S.m = a;
      else if (name === 'span') S.span = M.spans[a];
      else if (name === 'focus') S.k = n - 1 - a;
      else return;
      refresh();
    });
  }
  go();
})();
"""


MODEL_CACHE = "song_model_days.json"   # in the reports folder: each replayed day is computed once


def _model_so_far(cfg, days: list, shift: int, reports_dir: Path | None = None) -> str:
    """Song so far against the song model (songmodel), for any recorded day as it was judged live (the
    model learned from the days before only; a dropdown picks the day). The day's song so far, the
    model's expected song, its 90% range and the alert line (the song so far at which p =
    alerts.low_song_p), the old usual (median of the 7 days before) for comparison, and below, the
    model's p-value through the day: solid from when the day is judged (alerts.song_judge_from_percent),
    dotted before (shown, not judged); or as a surprise, -log10(p) (2 = p 0.01, 3 = p 0.001). The page
    script (MODEL_JS) redraws the fixed traces from the days kept in the layout."""
    import sqlite3

    from chirpwatcher import songmodel as sm
    from chirpwatcher.station_report import judge_from
    if not days:
        return ""
    a = cfg.get("alerts") or {}
    first, last = pd.Timestamp(days[0]).date(), pd.Timestamp(days[-1]).date()
    try:
        con = sqlite3.connect(f"file:{cfg.db_path}?mode=ro", uri=True, timeout=5)
        try:
            known = sm.days_from_db(con, shift, last + dt.timedelta(days=1), (last - first).days + 2)
        finally:
            con.close()
    except sqlite3.Error:
        return ""
    if not known:
        return ""
    p_max = float(a.get("low_song_p") or 0.01)
    cache_file = reports_dir / MODEL_CACHE if reports_dir is not None else None
    cache = {}
    if cache_file is not None and cache_file.exists():
        try:
            cache = json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache = {}
    rep = sm.replay(known, a.get("song_half_life_days") or 7, a.get("song_adapt") or "up", len(known),
                    judge_from(a), p_max, cache)
    if cache_file is not None and {r["key"] for r in rep} != set(cache):
        try:  # only the days of this report: results of old settings or data go
            cache_file.write_text(json.dumps({r["key"]: r for r in rep}), encoding="utf-8")
        except OSError:
            pass
    t0 = TOD0 + pd.Timedelta(hours=shift)
    xs = [(t0 + pd.Timedelta(seconds=int(g))).strftime("%Y-%m-%d %H:%M") for g in sm.GRID]
    bx = xs[::sm.BAND_STEP]
    px = xs[::sm.P_STEP]
    for r in rep:
        r["note"] = _model_note(r, p_max, sm)
        r["label"] = f"{pd.Timestamp(r['day']):%b %d}"
    d = rep[-1]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06)
    y0 = _model_day_ys(d, p_max, "p")
    fig.add_scatter(x=bx, y=y0["hi"], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False,
                    row=1, col=1)
    fig.add_scatter(x=bx, y=y0["lo"], mode="lines", line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(78,121,167,0.22)", name="model: 90% range (p 0.05-0.95)", customdata=y0["hi"],
                    row=1, col=1, hovertemplate="model 90%: %{y:.1f}-%{customdata:.1f} min<extra></extra>")
    fig.add_scatter(x=bx, y=y0["mean"], mode="lines", line=dict(color="#4e79a7", width=2, dash="dash"),
                    name="model: expected", row=1, col=1, hovertemplate="model expected: %{y:.1f} min<extra></extra>")
    fig.add_scatter(x=bx, y=y0["alert"], mode="lines", line=dict(color=SONG_C, width=1.4, dash="dot"),
                    name=f"alert below this (p < {p_max:g})", row=1, col=1,
                    hovertemplate=f"alert below: %{{y:.1f}} min (p {p_max:g})<extra></extra>")
    fig.add_scatter(x=xs, y=y0["old"], mode="lines", line=dict(color="#8a9097", width=1.6, dash="dot"),
                    name="old usual (median of 7 days before)", row=1, col=1,
                    hovertemplate="old usual: %{y:.1f} min<extra></extra>")
    fig.add_scatter(x=xs, y=y0["today"], mode="lines", line=dict(color=SONG_C, width=3), name="song so far",
                    row=1, col=1, hovertemplate="song so far: %{y:.1f} min<extra></extra>")
    fig.add_scatter(x=px, y=y0["early"], customdata=y0["early_p"], mode="lines",
                    line=dict(color="#8a9097", width=1.6, dash="dot"), name="model: p-value, not judged yet",
                    row=2, col=1, hovertemplate="p = %{customdata:.2g} (not judged)<extra></extra>")
    fig.add_scatter(x=px, y=y0["judged"], customdata=y0["judged_p"], mode="lines",
                    line=dict(color="#4e79a7", width=2), name="model: p-value (judged)",
                    row=2, col=1, hovertemplate="p = %{customdata:.2g}<extra></extra>")
    keep = ("label", "note", "ready", "today", "old", "band", "p_all", "p", "start")
    meta = dict(model=dict(days=[{k: r.get(k) for k in keep} for r in rep], pmax=p_max, floor=MODEL_P_FLOOR))
    fig.update_layout(
        title=dict(text="Song so far against the model (each day as it was judged live: learned from the days "
                        "before only)", y=0.985),
        height=640, hovermode="x unified", annotations=_model_ann(d["note"]), shapes=_model_hline(p_max, "p"),
        meta=meta,
        updatemenus=[dict(type="dropdown", direction="down", x=0, y=1.10, xanchor="left", yanchor="bottom",
                          showactive=True, active=0, pad=dict(r=2, t=2), font=dict(size=11), name="mday",
                          buttons=[dict(label=f"day: {r['label']}", method="skip") for r in reversed(rep)]),
                     dict(type="buttons", direction="right", x=1, y=1.10, xanchor="right", yanchor="bottom",
                          showactive=True, active=0, pad=dict(r=2, t=2), font=dict(size=11), name="mscale",
                          buttons=[dict(label="p-value", method="skip"),
                                   dict(label="surprise: -log10 p", method="skip")])],
        legend=dict(font=dict(size=11)),
        xaxis2=dict(type="date", title="time of day", hoverformat="%H:%M", **_tod_axis(t0)),
        xaxis=dict(type="date", hoverformat="%H:%M", **_tod_axis(t0)),
        yaxis=dict(title="min of song", rangemode="tozero"),
        yaxis2=_model_yaxis2(p_max, "p"))
    return f'<div class="cwsofar">{_fig_html(fig, top=120)}<script>{MODEL_JS}</script></div>'


MODEL_P_FLOOR = 1e-12


def _model_yaxis2(p_max: float, scale: str) -> dict:
    if scale == "p":
        return dict(title=dict(text=f"p (alert < {p_max:g})"), type="log", range=[-6, 0.05], exponentformat="power")
    return dict(title=dict(text=f"surprise (alert > {-np.log10(p_max):.3g})"), type="linear", range=[0, 8])


def _model_hline(p_max: float, scale: str) -> list:
    y = p_max if scale == "p" else -np.log10(p_max)
    return [dict(type="line", xref="x2 domain", x0=0, x1=1, yref="y2", y0=y, y1=y,
                 line=dict(color=SONG_C, width=1, dash="dot"))]


def _model_day_ys(d: dict, p_max: float, scale: str) -> dict:
    """The y values of the panel's traces for one replayed day (the same as MODEL_JS draws)."""
    b = d.get("band") or {}
    n = len(b.get("mean") or [])
    first = next((i for i, p in enumerate(d.get("p") or []) if p is not None), None)
    pa = d.get("p_all") or []
    early = [p if (first is None or i <= first) else None for i, p in enumerate(pa)]
    judged = list(d.get("p") or [])

    def sc(ps):
        ps = [None if p is None else max(p, MODEL_P_FLOOR) for p in ps]
        return ps if scale == "p" else [None if p is None else round(-np.log10(p), 2) for p in ps]
    st = d.get("start")
    alert = [v if st is not None and m * 60 >= st else None
             for v, m in zip(b.get("alert") or [], b.get("grid_min") or [])]
    return dict(hi=b.get("hi") or [], lo=b.get("lo") or [], mean=b.get("mean") or [], alert=alert or [None] * n,
                old=d.get("old") or [], today=d.get("today") or [], early=sc(early), early_p=early,
                judged=sc(judged), judged_p=judged)


# The model panel's day dropdown and p-value / surprise switch: the traces are redrawn from the replayed
# days kept in the layout (layout.meta.model), the same way _model_day_ys gives the first one.
MODEL_JS = r"""
(function () {
  const host = document.currentScript.parentElement;
  function go() {
    const gd = host && host.querySelector('.js-plotly-plot');
    if (!gd || !gd.layout || !gd.on || !window.Plotly) { setTimeout(go, 200); return; }
    const M = gd.layout.meta.model, n = M.days.length, S = {k: n - 1, scale: 'p'};
    const lg = Math.log10(M.pmax);
    function ys(d) {
      const b = d.band || {}, pa = d.p_all || [], pj = d.p || [];
      let first = pj.findIndex(p => p !== null && p !== undefined);
      const early = pa.map((p, i) => (first < 0 || i <= first) ? p : null);
      const sc = ps => ps.map(p => p === null || p === undefined ? null :
        (S.scale === 'p' ? Math.max(p, M.floor) : Math.round(-Math.log10(Math.max(p, M.floor)) * 100) / 100));
      const st = d.start;
      const alert = (b.alert || []).map((v, i) => (st !== null && st !== undefined && b.grid_min[i] * 60 >= st) ? v : null);
      return {hi: b.hi || [], lo: b.lo || [], mean: b.mean || [], alert: alert, old: d.old || [],
              today: d.today || [], early: sc(early), earlyP: early, judged: sc(pj), judgedP: pj};
    }
    function refresh() {
      const d = M.days[S.k], y = ys(d);
      Plotly.restyle(gd, {y: [y.hi, y.lo, y.mean, y.alert, y.old, y.today, y.early, y.judged],
                          customdata: [null, y.hi, null, null, null, null, y.earlyP, y.judgedP]}, [0, 1, 2, 3, 4, 5, 6, 7]);
      const p = S.scale === 'p', yv = p ? M.pmax : -lg;
      const a0 = (gd.layout.annotations || [])[0] || {xref: 'paper', yref: 'paper', x: 0, y: 1, xanchor: 'left',
        yanchor: 'bottom', showarrow: false, align: 'left', font: {size: 12}};
      const sh = Object.assign({}, (gd.layout.shapes || [])[0], {y0: yv, y1: yv});
      Plotly.relayout(gd, {annotations: [Object.assign({}, a0, {text: d.note})], shapes: [sh],
        'yaxis2.type': p ? 'log' : 'linear', 'yaxis2.range': p ? [-6, 0.05] : [0, 8],
        'yaxis2.title.text': p ? 'p (alert < ' + M.pmax + ')' : 'surprise (alert > ' + (+(-lg).toPrecision(3)) + ')'});
    }
    gd.on('plotly_buttonclicked', ev => {
      const name = ev.menu && ev.menu.name;
      if (name === 'mday') S.k = n - 1 - ev.active;
      else if (name === 'mscale') S.scale = ev.active ? 's' : 'p';
      else return;
      refresh();
    });
  }
  go();
})();
"""


def _model_note(d: dict, p_max: float, sm) -> str:
    day = f"{pd.Timestamp(d['day']):%b %d}"
    y = np.array([np.nan if v is None else v for v in d.get("today") or []], float)
    k = np.flatnonzero(np.isfinite(y))
    if not d.get("ready"):
        return f"<b>{day}</b>: the model was not ready yet (it needs about 3 recent complete days)"

    def hm(sec):
        return f"{int(sec // 3600) % 24:02d}:{int(sec % 3600 // 60):02d}"
    txt = f"<b>{day}</b>"
    if len(k):
        k = int(k[-1])
        mean = float(np.interp(sm.GRID[k] / 60, d["band"]["grid_min"], d["band"]["mean"]))
        txt += f" by {hm(sm.GRID[k])}: <b>{y[k]:.1f}</b> min, model expected {mean:.1f}"
    if d.get("start") is not None:
        txt += f" · judged from {hm(d['start'])}"
    ps = [(p, i) for i, p in enumerate(d.get("p") or []) if p is not None]
    if ps:
        p, i = min(ps)
        txt += (f" · lowest p {sm.fmt_p(p)} at {hm(sm.GRID[i * sm.P_STEP])}"
                + (f" (<b>below {p_max:g}: alert</b>)" if p < p_max else ""))
    else:
        txt += " · not judged (too early, or no recordings)"
    return txt


def _model_ann(text: str) -> list:
    return [dict(text=text, xref="paper", yref="paper", x=0, y=1.0, xanchor="left", yanchor="bottom",
                 showarrow=False, align="left", font=dict(size=12))]


# ------------------------------------------------------- experiment events --
EVENT_C = "#7b5cd6"


def parse_events(cfg) -> list[tuple[pd.Timestamp, bool, str]]:
    """report.events: 'YYYY-MM-DD [HH:MM] label' strings (or {date, time, label}) ->
    sorted (time, has a time of day, label)."""
    out = []
    for e in cfg["report"].get("events") or []:
        if isinstance(e, dict):
            when = str(e.get("date", "")).strip()
            if e.get("time"):
                when += " " + str(e["time"]).strip()
            label = str(e.get("label") or "")
        else:
            m = re.match(r"\s*(\d{4}-\d\d-\d\d)(?:[ T](\d{1,2}:\d\d))?\s*[-:–]?\s*(.*)$", str(e))
            if not m:
                continue
            when, label = m[1] + (" " + m[2] if m[2] else ""), m[3].strip()
        try:
            t = pd.Timestamp(when)
        except (ValueError, TypeError):
            continue
        if pd.isna(t):
            continue
        out.append((t, " " in when, label))
    return sorted(out, key=lambda x: x[0])


def _add_events(fig: go.Figure, events, shift: int, real: bool = False):
    """Experiment events as labelled vertical lines across the figure. On a day axis day d's column
    runs from d 00:00 to d+1 00:00 (its hours counted from day_start_hour); `real`: the x axis is
    wall-clock time."""
    for t, timed, label in events:
        if real:
            x = t if timed else t + pd.Timedelta(hours=shift)
        else:
            x = t - pd.Timedelta(hours=shift) if timed else t
        fig.add_shape(type="line", xref="x", yref="paper", x0=x, x1=x, y0=0, y1=1, layer="above",
                      line=dict(color=EVENT_C, width=1.5, dash="dot"))
        if label:
            fig.add_annotation(x=x, xref="x", yref="paper", y=1, yanchor="top", xanchor="left", showarrow=False,
                               text=html.escape(label), font=dict(size=11, color=EVENT_C),
                               bgcolor="rgba(128,128,128,0.15)")


# ------------------------------------------------------------- day summaries --
def _noon(days) -> list:
    return [pd.Timestamp(d) + pd.Timedelta(hours=12) for d in days]


def _bout_lengths(b: pd.DataFrame, days: list, events=(), shift: int = 0) -> str:
    """Song bout durations per day: box = middle 50%, whiskers = 5-95%, line = median."""
    if b.empty:
        return ""
    g = b.groupby("day")["dur"]
    q = g.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack()
    n, mean = g.size(), g.mean()
    x = _noon(q.index)
    x0, x1 = _day_range(days)
    fig = go.Figure()
    fig.add_box(x=x, q1=q[0.25], median=q[0.5], q3=q[0.75], lowerfence=q[0.05], upperfence=q[0.95], mean=mean,
                name="bout duration", width=0.6 * 86400000, marker_color=SONG_C, line=dict(color=SONG_C, width=1.2),
                fillcolor="rgba(209,73,91,0.22)", hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=x, y=q[0.5], mode="lines+markers", line=dict(color=SONG_C, width=1.5), marker=dict(size=5),
                    showlegend=False,
                    text=[f"{pd.Timestamp(d):%Y-%m-%d}: median {m:.2f} s · mean {a:.2f} s · middle 50% "
                          f"{lo:.2f}–{hi:.2f} s · {k:,} bouts"
                          for d, m, a, lo, hi, k in zip(q.index, q[0.5], mean, q[0.25], q[0.75], n)],
                    hovertemplate="%{text}<extra></extra>")
    menus = [dict(type="buttons", direction="right", x=1, y=1.02, xanchor="right", yanchor="bottom",
                  showactive=True, active=0, pad=dict(r=2, t=2), font=dict(size=11),
                  buttons=[dict(label="linear", method="relayout", args=[{"yaxis.type": "linear"}]),
                           dict(label="log", method="relayout", args=[{"yaxis.type": "log"}])])]
    fig.update_layout(title=dict(text="Song bout duration per day (box: middle 50%, whiskers: 5–95%, "
                                      "line: median)", y=0.985),
                      height=380, updatemenus=menus, xaxis=_day_axis(x0, x1, len(days)), meta=dict(dayaxes=["xaxis"]),
                      yaxis=dict(title="bout duration (s)", rangemode="tozero"))
    _add_events(fig, events, shift)
    return _fig_html(fig, top=80)


def _song_quantile_times(t_end: np.ndarray, w: np.ndarray, qs) -> list:
    """Times by which the fractions qs of the day's song were done."""
    o = np.argsort(t_end)
    c = np.cumsum(w[o])
    if not len(c) or c[-1] <= 0:
        return [None] * len(qs)
    return [t_end[o][min(len(c) - 1, int(np.searchsorted(c, q * c[-1])))] for q in qs]


def day_spans(d: pd.DataFrame, b: pd.DataFrame, days: list, shift: int) -> pd.DataFrame:
    """Per day (seconds since the day start): recording start/end, first/last song, and the times by
    which 5% and 95% of the day's song time were done."""
    def since(tod):
        return (tod - TOD0).dt.total_seconds().to_numpy() - shift * 3600
    fs, fe = since(d["tod_ts"]), since(d["tod_ts"]) + d["duration"].to_numpy(float)
    bs = since(b["tod_ts"]) if len(b) else np.array([])
    be = bs + (b["dur"].to_numpy(float) if len(b) else 0)
    fday, bday = d["day"].to_numpy(), b["day"].to_numpy() if len(b) else np.array([])
    rows = []
    for day in days:
        on, sb = fday == day, bday == day
        r = dict(day=day, rec_start=fs[on].min() if on.any() else np.nan,
                 rec_end=min(fe[on].max(), 86400.0) if on.any() else np.nan,
                 first=bs[sb].min() if sb.any() else np.nan, last=be[sb].max() if sb.any() else np.nan,
                 q05=np.nan, q95=np.nan)
        if sb.any():
            r["q05"], r["q95"] = _song_quantile_times(be[sb], b["dur"].to_numpy(float)[sb], (0.05, 0.95))
        rows.append(r)
    return pd.DataFrame(rows)


def _song_span(d: pd.DataFrame, b: pd.DataFrame, days: list, shift: int, events=()) -> str:
    """First and last song of each day, the middle 90% of the day's singing, and the recorded hours."""
    s = day_spans(d, b, days, shift)
    if s["first"].isna().all():
        return ""
    x0, x1 = _day_range(days)
    y0, _ = _tod_range(shift)
    t = lambda v: y0 + pd.to_timedelta(v, unit="s")  # noqa: E731
    xs = _noon(s["day"])
    fmt = lambda v: "-" if not np.isfinite(v) else (y0 + pd.Timedelta(seconds=float(v))).strftime("%H:%M")  # noqa: E731

    def segments(a, b_):
        x, y = [], []
        for xi, lo, hi in zip(xs, a, b_):
            if np.isfinite(lo) and np.isfinite(hi):
                x += [xi, xi, None]
                y += [t(lo), t(hi), None]
        return x, y
    fig = go.Figure()
    x, y = segments(s["rec_start"], s["rec_end"])
    fig.add_scatter(x=x, y=y, mode="lines", line=dict(color="rgba(128,128,128,0.35)", width=14), name="recorded",
                    hoverinfo="skip")
    x, y = segments(s["q05"], s["q95"])
    fig.add_scatter(x=x, y=y, mode="lines", line=dict(color="rgba(209,73,91,0.55)", width=7),
                    name="middle 90% of the song time", hoverinfo="skip")
    info = [f"{pd.Timestamp(r.day):%Y-%m-%d}: first song {fmt(r.first)}, last {fmt(r.last)} · 90% of the song "
            f"between {fmt(r.q05)} and {fmt(r.q95)} · recorded {fmt(r.rec_start)}–{fmt(r.rec_end)}"
            for r in s.itertuples()]
    for col, name, sym, c in (("first", "first song", "triangle-up", "#2a9d8f"),
                              ("last", "last song", "triangle-down", "#e07a2f")):
        ok = s[col].notna().to_numpy()
        fig.add_scatter(x=[xi for xi, o in zip(xs, ok) if o], y=t(s.loc[ok, col]), mode="lines+markers", name=name,
                        line=dict(color=c, width=1, dash="dot"), marker=dict(symbol=sym, size=9, color=c),
                        text=[i for i, o in zip(info, ok) if o], hovertemplate="%{text}<extra></extra>")
    y0r, y1r = _tod_range(shift)
    fig.update_layout(title=dict(text="When the bird sang: first and last song of each day", y=0.985), height=480,
                      xaxis=_day_axis(x0, x1, len(days)), meta=dict(dayaxes=["xaxis"]),
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom", font=dict(size=11)),
                      yaxis=dict(type="date", range=[y0r, y1r], tickformat="%H:%M", dtick=7200000, title="time of day"))
    _add_events(fig, events, shift)
    return _fig_html(fig, top=80)


def _tod_axis(t0) -> dict:
    """One day of wall-clock time; seconds appear when zoomed in to under a few minutes."""
    return dict(range=[t0, t0 + pd.Timedelta(days=1)], tickformat="%H:%M",
                tickformatstops=[dict(dtickrange=[None, 60000], value="%H:%M:%S"),
                                 dict(dtickrange=[60000, None], value="%H:%M")])


def _day_range(days: list) -> list:
    return [pd.Timestamp(days[0]), pd.Timestamp(days[-1]) + pd.Timedelta(days=1)]


def _day_axis(x0, x1, n_days: int) -> dict:
    """Date axis with a label at the middle of every (2nd, 7th) day. The labels are an explicit
    list, so the page script can turn them into days since day 0 (see DAYS_JS)."""
    step = 1 if n_days <= 21 else (2 if n_days <= 45 else 7)
    noons = pd.date_range(pd.Timestamp(x0) + pd.Timedelta(hours=12), pd.Timestamp(x1), freq=f"{step}D")
    return dict(type="date", range=[x0, x1], tickmode="array", tickvals=[t.strftime("%Y-%m-%d 12:00") for t in noons],
                ticktext=[t.strftime("%b %d") for t in noons], title="day")


def _raster(song: pd.DataFrame, b: pd.DataFrame, days: list, shift: int, fidx: dict, events=()) -> str:
    """One dot per song bout (or per song file), spread sideways by density; time goes up."""
    rng = np.random.default_rng(0)
    x0, x1 = _day_range(days)
    y0, y1 = _tod_range(shift)
    fig = go.Figure()
    kinds = []
    for kind, d, size, label in (
            ("song bouts", b, (4 + np.sqrt(b["dur"].clip(0, 30)) * 1.6) if len(b) else [],
             [f"{t:%H:%M:%S} · {du:.1f} s · score {sc:.2f}" for t, du, sc in zip(b["time"], b["dur"], b["score"])]),
            ("song files", song, 5,
             [f"{t:%H:%M:%S} · {Path(p).name} · {n} bouts · {st:.0f} s song"
              for t, p, n, st in zip(song["rec_time"], song["path"], song["bouts"], song["song_time"])])):
        dd = np.array([str(x) for x in d["day"]])
        hours = ((d["tod_ts"] - TOD0).dt.total_seconds() / 3600).to_numpy()
        off = _sina(dd, hours, rng)
        x = pd.to_datetime(pd.Series(dd)) + pd.to_timedelta(0.5 + off, unit="D")
        fig.add_scattergl(x=x, y=d["tod_ts"], mode="markers", name=kind, visible=(kind == "song bouts"),
                          customdata=_ids(d, kind == "song bouts", fidx),
                          marker=dict(size=size, opacity=0.45, color=SONG_C if kind == "song bouts" else "#8c2f3c",
                                      line=dict(width=0)),
                          text=label, hovertemplate="%{text}<extra></extra>", showlegend=False)
        kinds.append(kind)
    menus = [dict(type="buttons", direction="right", x=0, y=1.02, xanchor="left", yanchor="bottom",
                  showactive=True, active=0, pad=dict(r=2, t=2), font=dict(size=11),
                  buttons=[dict(label=f"one dot per {k[5:-1]}", method="update",
                                args=[{"visible": [j == i for j in range(len(kinds))]}])
                           for i, k in enumerate(kinds)])]
    fig.update_layout(title=dict(text="Song raster (dots spread sideways where song is dense; "
                                      "bout dot size = duration)", y=0.985), height=540, updatemenus=menus,
                      xaxis=_day_axis(x0, x1, len(days)), meta=dict(dayaxes=["xaxis"]),
                      yaxis=dict(type="date", range=[y0, y1], tickformat="%H:%M", dtick=7200000,
                                 title="time of day"))
    _add_events(fig, events, shift)
    return _fig_html(fig, top=95)


def _ids(d: pd.DataFrame, bouts: bool, fidx: dict) -> np.ndarray:
    """Per dot: the file's number in the page's recordings list (bouts: [number, onset, offset]).
    Numeric arrays are stored in binary in the page, which keeps pages with many dots small."""
    idx = np.array([fidx[p] for p in d["path"]], np.int32)
    if bouts:
        return np.column_stack([idx.astype(np.float64), d["onset"].to_numpy(np.float64),
                                d["offset"].to_numpy(np.float64)])
    return idx


def write_recordings(reports_dir: Path, paths, roots) -> dict:
    """reports/recordings.js: where each plotted recording is, relative to the bird's recordings
    folder, so the page can open it where it was analysed (through ChirpWatcher's recordings server,
    whose port and token it holds) or from a folder the user picks (wherever the data is now).
    Front-coded (shared prefix length + rest), because neighbouring names share most characters.
    Returns path -> number used by the plots."""
    data, idx = recordings_data(reports_dir, paths, roots)
    (reports_dir / "recordings.js").write_text("window.CW_FILES = " + json.dumps(data) + ";\n", encoding="utf-8")
    return idx


def inline_recordings(reports_dir: Path, paths, roots) -> tuple[str, dict]:
    """The recordings list inside a page (a day page: written on its own, so its numbers must not
    depend on the overview's list). Returns (script tag, path -> number)."""
    data, idx = recordings_data(reports_dir, paths, roots)
    return "<script>window.CW_FILES = " + json.dumps(data).replace("</", "<\\/") + ";</script>", idx


def recordings_data(reports_dir: Path, paths, roots) -> tuple[dict, dict]:
    """The recordings list (see write_recordings) and path -> number. The list says where each
    recording is now (locate.py: its folder may have moved since it was analysed); the numbers are
    keyed by the path it was analysed under, as the plots know it."""
    from chirpwatcher.locate import here
    rp = [Path(r) for r in roots]
    entries = []
    for path in paths:
        q, key = Path(here(path)), None
        for i, r in enumerate(rp):
            try:
                key = f"{i}:{q.relative_to(r).as_posix()}"
                break
            except ValueError:
                pass
        entries.append((key or "-1:" + "/".join(q.parts[1:]), path))
    entries.sort()
    lines, prev = [], ""
    for key, _ in entries:
        n = len(os.path.commonprefix([prev, key]))
        lines.append(f"{n},{key[n:]}")
        prev = key
    rel_roots = []
    for r in rp:  # the same folders relative to the reports (for a page served over http)
        try:
            rel_roots.append(Path(os.path.relpath(r, reports_dir)).as_posix())
        except ValueError:  # another drive
            rel_roots.append(None)
    from chirpwatcher import recserve
    data = {"roots": [r.as_posix() for r in rp], "rel_roots": rel_roots, "data": "\n".join(lines),
            "serve": recserve.settings()}  # ChirpWatcher's recordings server on this computer
    return data, {path: i for i, (_, path) in enumerate(entries)}


def _ms(ts: pd.Series) -> np.ndarray:
    """Wall-clock times as plotly date numbers (ms), binary in the page instead of text."""
    return ((pd.to_datetime(ts) - pd.Timestamp(0)) / pd.Timedelta(milliseconds=1)).to_numpy(np.float64)


MAX_FILE_DOTS = 15000


def _score_files(df: pd.DataFrame):
    files = df[df["song_score_max"].notna() & df["rec_time"].notna()]
    song, other = files[files["status"] == "song"], files[files["status"] != "song"]
    cut = len(other) > MAX_FILE_DOTS
    if cut:
        other = other.nlargest(MAX_FILE_DOTS, "song_score_max")
    return files, song, other, cut


def _score_plot(df: pd.DataFrame, b: pd.DataFrame, days: list, thr: float, fidx: dict, events=(),
                shift: int = 0) -> str:
    """Song score against date and time: one dot per bout, or per analysed file (song and not)."""
    files, song, other, cut = _score_files(df)
    x0, x1 = _day_range(days)
    fig = go.Figure()
    fig.add_scattergl(x=_ms(b["time"]), y=b["score"].to_numpy(np.float32), mode="markers", name="song bouts",
                      customdata=_ids(b, True, fidx),
                      text=[f"{du:.1f} s bout" for du in b["dur"]],
                      marker=dict(size=5, opacity=0.5, color=SONG_C, line=dict(width=0)),
                      hovertemplate="%{x|%Y-%m-%d %H:%M:%S} · score %{y:.2f} · %{text}<extra></extra>")
    for name, d, c, vis in (("not song", other, "#9aa0a6", False), ("song files", song, "#8c2f3c", False)):
        fig.add_scattergl(x=_ms(d["rec_time"]), y=d["song_score_max"].to_numpy(np.float32), mode="markers",
                          name=name, visible=vis,
                          customdata=_ids(d, False, fidx),
                          marker=dict(size=4 if name == "not song" else 5, opacity=0.45, color=c, line=dict(width=0)),
                          hovertemplate="%{x|%Y-%m-%d %H:%M:%S} · best window %{y:.2f} · " + name + "<extra></extra>")
    lo = min(0.0, float(np.nanmin(files["song_score_max"])) if len(files) else 0.0)
    hi = max(1.0, float(np.nanmax(files["song_score_max"])) if len(files) else 1.0)
    menus = [dict(type="buttons", direction="right", x=0, y=1.02, xanchor="left", yanchor="bottom",
                  showactive=True, active=0, pad=dict(r=2, t=2), font=dict(size=11),
                  buttons=[dict(label="one dot per bout", method="update", args=[{"visible": [True, False, False]}]),
                           dict(label="one dot per file", method="update",
                                args=[{"visible": [False, True, True]}])])]
    note = f"<br><sup>per file: only the {MAX_FILE_DOTS:,} best-scoring non-song files</sup>" if cut else ""
    fig.update_layout(title=dict(text=f"Song score over time (dashed line: threshold {thr:g}){note}", y=0.985),
                      height=420, updatemenus=menus, showlegend=False,
                      xaxis=_day_axis(x0, x1, len(days)), meta=dict(dayaxes=["xaxis"], timeaxes=["xaxis"]),
                      yaxis=dict(range=[lo - 0.02, hi + 0.02], title="song score"),
                      shapes=[dict(type="line", xref="paper", x0=0, x1=1, y0=thr, y1=thr,
                                   line=dict(color=SONG_C, width=1, dash="dash"))])
    _add_events(fig, events, shift, real=True)
    return _fig_html(fig, top=95)


SPEC_BAR = ('<div class="refbar" id="cwspec"><label><input type="checkbox"> Show spectrograms</label>'
            '<span class="note">pointer on a dot of {where}: its spectrogram; click: open and '
            'play it</span><span class="cwdir" hidden>&middot; recordings: <span class="cwname"></span> '
            '<button type="button" class="cwpick">allow folder&hellip;</button> '
            '<button type="button" class="cwarc" hidden>allow archive&hellip;</button></span>'
            '<span class="note msg"></span></div>')


def _overview_paths(df: pd.DataFrame, bouts: pd.DataFrame) -> set:
    """Recordings the overview's plots and examples point at."""
    _, sf_song, sf_other, _ = _score_files(df)
    from chirpwatcher.joins import part_paths
    return (set(df.loc[df["status"] == "song", "path"]) | set(bouts["path"]) | set(sf_song["path"])
            | set(sf_other["path"]) | set(best_per_day(bouts, 60)["path"]) | part_paths(bouts))


def _join_js(bouts: pd.DataFrame, fidx: dict) -> str:
    """window.CW_JOIN for the player: bouts that run into the next recording (joins.page_links)."""
    from chirpwatcher.joins import page_links
    links = page_links(bouts, fidx)
    return f"<script>window.CW_JOIN = {json.dumps(links)};</script>" if links else ""


def overview_page(df: pd.DataFrame, bouts: pd.DataFrame, cfg, model_tags: str, reports_dir: Path,
                  ref: dict | None = None, fidx: dict | None = None, m: pd.DataFrame | None = None,
                  dev: str = "", bm: pd.DataFrame | None = None) -> str:
    sources = sorted(df["source"].astype(str).unique())
    song = df[df["status"] == "song"]
    days = sorted(df["day"].unique())
    shift = int(cfg["report"]["day_start_hour"])
    events = parse_events(cfg)
    nav = _station_link(cfg)
    parts = [f"<nav>{nav}</nav>" if nav else "", f"<h1>{_title_name(cfg)}ChirpWatcher overview</h1>",
             f'<div class="sub">{days[0]} &ndash; {days[-1]} &middot; {len(days)} days &middot; '
             f"{html.escape(', '.join(sources))} &middot; generated {dt.datetime.now():%Y-%m-%d %H:%M} "
             f"&middot; model: {html.escape(model_tags)}</div>", REF_BAR, _zero_shot_note(model_tags)]
    parts.append(_cards([
        ("files", f"{len(df):,}"), ("recorded", _fmt_min(df["duration"].sum())),
        ("song files", f"{len(song):,}"), ("song bouts", f"{int(df['bouts'].sum()):,}"),
        ("song time", _fmt_min(df["song_time"].sum())),
        ("pending", f"{int((df['status'] == 'pending').sum()):,}"),
        ("errors", f"{int(df['error'].notna().sum()):,}"),
    ]))

    # Daily totals.
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=("Recorded per day (hours of audio)", "Song time per day (minutes)",
                                        "Song bouts and song files per day"))
    for src in sources:
        d = df[df["source"].astype(str) == src]
        g = d.groupby("day").agg(rec=("duration", "sum"), st=("song_time", "sum"), nb=("bouts", "sum"),
                                 nf=("status", lambda s: int((s == "song").sum())))
        x = pd.to_datetime(pd.Series(g.index.astype(str))) + pd.Timedelta(hours=12)
        fig.add_scatter(x=x, y=g["rec"] / 3600, mode="lines+markers", name=f"{src} recorded", legendgroup=src,
                        row=1, col=1)
        fig.add_scatter(x=x, y=g["st"] / 60, mode="lines+markers", name=f"{src} song time", legendgroup=src,
                        line_color=SONG_C, row=2, col=1)
        fig.add_scatter(x=x, y=g["nb"], mode="lines+markers", name=f"{src} bouts", legendgroup=src,
                        line_color="#8c2f3c", row=3, col=1)
        fig.add_scatter(x=x, y=g["nf"], mode="lines+markers", name=f"{src} song files", legendgroup=src,
                        line=dict(color="#8c2f3c", dash="dot"), marker_symbol="circle-open", row=3, col=1)
    ax = _day_axis(*_day_range(days), len(days))
    fig.update_xaxes(**{k: v for k, v in ax.items() if k != "title"})
    fig.update_xaxes(title="day", row=3, col=1)
    fig.update_traces(xhoverformat="%Y-%m-%d")
    fig.update_layout(height=660, meta=dict(dayaxes=["xaxis", "xaxis2", "xaxis3"]))
    fig.update_yaxes(rangemode="tozero")
    _add_events(fig, events, shift)
    parts.append(_section("per-day", "Day by day", "".join([
        _anchor("daily-totals", "Recorded, song time, bouts") + _fig_html(fig),
        _anchor("bout-lengths", "Bout lengths") + _bout_lengths(bouts, days, events, shift),
        _anchor("song-span", "First and last song") + _song_span(df, bouts, days, shift, events)])))

    tod = []
    for i, src in enumerate(sources):
        d = df[df["source"].astype(str) == src]
        bs = bouts[bouts["source"].astype(str) == src]
        tod.append(_anchor(f"heatmap-{i}", "Activity heatmap" + (f": {src}" if len(sources) > 1 else ""))
                   + _heatmap(d, bs, days, shift, f"{src}: activity by day and time of day", events))
    tod.append(_anchor("so-far", "Song so far, by time of day") + _cumulative(df, bouts, days, shift))
    try:
        so_far_model = _model_so_far(cfg, days, shift, reports_dir)
    except Exception as err:  # the report must not fail on the model
        print(f"[report] song model panel skipped: {type(err).__name__}: {err}")
        so_far_model = ""
    if so_far_model:
        tod.append(_anchor("so-far-model", "Song so far against the model") + so_far_model)
    parts.append(_section("time-of-day", "Time of day", "".join(tod)))
    ex = best_per_day(bouts, 60)
    if fidx is None:
        fidx = write_recordings(reports_dir, sorted(_overview_paths(df, bouts)), cfg["watch"]["roots"])
    # The spectrogram bar stays outside the sections, so it stays at the top all the way down.
    parts.append(_join_js(bouts, fidx)
                 + SPEC_BAR.format(where="the raster, score plot" + (" or sound map" if m is not None else "")
                                  + (" or bout map" if bm is not None else "")))
    parts.append(_section("bouts", "Every bout", "".join([
        _anchor("raster", "Song raster") + _raster(song, bouts, days, shift, fidx, events),
        _anchor("scores", "Song score over time") + _score_plot(df, bouts, days, _threshold(cfg, df), fidx,
                                                               events, shift)])))
    if m is not None:
        parts.append(_section("map", "Sound map", map_section(m, cfg, _threshold(cfg, df), fidx)))
    if bm is not None:
        parts.append(_section("bout-map", "Bout map", bout_map_section(bm, cfg, _threshold(cfg, df), fidx)))
    parts.append(_section("development", "Song development", dev))

    if len(ex):
        parts.append(_section("examples", "Song examples, one per day",
                              '<p class="note">The best-scoring bout of each day, newest first, to follow song '
                              "development. " + EXAMPLES_NOTE + "</p>"
                              + gallery(ex, reports_dir, caption=lambda r: f"{r.day}{_dn(r.day)} {r.time:%H:%M}",
                                        all_bouts=bouts[bouts["path"].isin(set(ex["path"]))], file_index=fidx)))

    parts.append(_section("days", "Days", _summary_table(df, link_days=True)
                          + BOUT_NOTE.format(gap=cfg["song"]["bout_gap_seconds"], join=JOIN_NOTE if cfg["song"].get("join_files", True) else "")))
    return _page("ChirpWatcher overview", "".join(parts), ref=ref, bird=cfg.bird)


# --------------------------------------------------------------- sound map --
CLUSTER_COLORS = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2", "#edc948", "#b07aa1", "#ff9da7",
                  "#9c755f", "#2f4b7c", "#a05195", "#665191", "#d45087", "#003f5c", "#7a5195", "#ffa600"]


def _cluster_name(c: int) -> str:
    return f"cluster {c + 1}" if c >= 0 else "between clusters"


# Day slider under the sound map: one day's windows highlighted, earlier days faint, later ones
# almost hidden; play steps through the days (the song island forming and moving).
MAPDAY_JS = r"""
// A day slider under a map (the sound map, the bout map): every .cwmapday bar not set up yet.
document.querySelectorAll('.cwmapday').forEach(bar => {
  if (bar.dataset.on) return;
  bar.dataset.on = '1';
  const gd = bar.previousElementSibling.querySelector('.js-plotly-plot');
  const [BIG, SMALL] = (bar.dataset.sizes || '6,3').split(',').map(Number);  // the day's dots, the others
  const rng = bar.querySelector('input[type=range]'), lab = bar.querySelector('.lab'),
        play = bar.querySelector('button'), DAYS = JSON.parse(bar.dataset.days);
  let saved = null, timer = 0, busy = false;
  // plotly keeps numeric arrays sent in binary as {dtype, bdata, shape, _inputArray}
  const plain = v => v && v._inputArray ? v._inputArray : v;
  const dayCol = t => {
    const cd = plain(t.customdata);
    if (!cd || !cd.length) return [];
    if (typeof cd[0] === 'object') return Array.from(cd, r => r[4]);  // one row per point
    const m = +String(t.customdata.shape).split(',')[1];             // flat, row after row
    return Array.from({length: cd.length / m}, (_, i) => cd[i * m + 4]);
  };
  const ref = () => { try { const s = JSON.parse(localStorage.getItem('chirpwatcher.ref.' + CW_REF.key) || '{}');
    return {date: s.date || CW_REF.date, label: s.label || CW_REF.label}; } catch (e) { return CW_REF; } };
  const label = k => {
    if (k < 0) return 'all days';
    const r = ref(), d = DAYS[k];
    const n = r.date ? Math.round((Date.parse(d) - Date.parse(r.date)) / 864e5) : null;
    return d + (n !== null ? ' (' + r.label + ' ' + n + ')' : '');
  };
  function apply(k) {
    lab.textContent = label(k);
    if (!gd || !gd.data) return;
    if (k < 0) {
      if (!saved) return;
      busy = true;
      Plotly.update(gd, {'marker.color': saved.color, 'marker.size': saved.size},
                    {'coloraxis.showscale': saved.scale}).finally(() => { busy = false; });
      saved = null;
      return;
    }
    if (!saved) saved = {color: gd.data.map(t => plain(t.marker.color)), size: gd.data.map(t => plain(t.marker.size)),
                         scale: !(gd.layout.coloraxis && gd.layout.coloraxis.showscale === false)};
    const col = [], size = [];
    gd.data.forEach(t => {
      const dc = t._cwDays || (t._cwDays = dayCol(t)), c = new Array(dc.length), s = new Array(dc.length);
      for (let i = 0; i < dc.length; i++) {
        const d = dc[i];
        c[i] = d === k ? '#d1495b' : d < k ? 'rgba(128,128,128,0.35)' : 'rgba(128,128,128,0.06)';
        s[i] = d === k ? BIG : SMALL;
      }
      col.push(c); size.push(s);
    });
    busy = true;
    Plotly.update(gd, {'marker.color': col, 'marker.size': size}, {'coloraxis.showscale': false})
      .finally(() => { busy = false; });
  }
  rng.addEventListener('input', () => apply(+rng.value - 1));
  play.addEventListener('click', () => {
    if (timer) { clearInterval(timer); timer = 0; play.textContent = '▶ play'; return; }
    play.textContent = '■ stop';
    if (+rng.value >= DAYS.length) rng.value = 0;
    timer = setInterval(() => {
      rng.value = +rng.value + 1; apply(+rng.value - 1);
      if (+rng.value >= DAYS.length) { clearInterval(timer); timer = 0; play.textContent = '▶ play'; }
    }, 900);
  });
  const hook = () => { if (gd && gd.on && !gd._cwDay) { gd._cwDay = true;
    gd.on('plotly_buttonclicked', () => { saved = null; rng.value = 0; lab.textContent = label(-1); }); } };
  hook(); window.addEventListener('load', hook);
  lab.textContent = label(-1);
});
"""


def map_section(m: pd.DataFrame, cfg, thr: float, fidx: dict) -> str:
    """The overview's sound map: every sampled window as a dot, placed by similarity; colour
    switchable; one trace per cluster (click the legend to hide or isolate clusters)."""
    meta = m.attrs.get("meta", {})
    win = float(meta.get("window", cfg["perch"]["window_seconds"]))
    days = sorted(m["time"].dt.date.unique())
    day_pos = {d: i for i, d in enumerate(days)}
    d0 = pd.Timestamp(days[0])
    m = m.assign(dayn=((m["time"] - d0) / pd.Timedelta(days=1)).astype(np.float32))
    groups = [(c, g) for c, g in m.groupby("cluster")]
    # Within a trace the points are in random order (embedmap.load). The scattered windows between
    # clusters are drawn first, under the clusters; the legend still lists them last.
    groups = [x for x in groups if x[0] < 0] + [x for x in groups if x[0] >= 0]
    fig = go.Figure()
    for c, g in groups:
        idx = np.array([fidx[p] for p in g["path"]], np.float64)
        dayi = np.array([day_pos[t.date()] for t in g["time"]], np.float64)
        cd = np.column_stack([idx, g["start"].to_numpy(np.float64), g["start"].to_numpy(np.float64) + win,
                              np.ones(len(g)), dayi])
        text = [f"{t:%Y-%m-%d %H:%M:%S} · song {s:.2f} · bird sound {v:.2f} · {_cluster_name(c)}"
                for t, s, v in zip(g["time"], g["score"].fillna(np.nan), g["vocal"].fillna(np.nan))]
        fig.add_scattergl(x=g["x"].to_numpy(np.float32), y=g["y"].to_numpy(np.float32), mode="markers",
                          name=_cluster_name(c), customdata=cd, text=text, hovertemplate="%{text}<extra></extra>",
                          legendrank=c + 1 if c >= 0 else 100000, marker=dict(size=4, opacity=0.6, color=g["score"].to_numpy(np.float32),
                                      coloraxis="coloraxis", line=dict(width=0)))
    score_scale = [[0, "#c9ccd1"], [0.5, "#f0b8bf"], [1, SONG_C]]
    def colour(col, scale, lo, hi, title):
        return dict(method="update", label=title,
                    args=[{"marker.color": [g[col].to_numpy(np.float32).tolist() for _, g in groups]},
                          {"coloraxis": dict(colorscale=scale, cmin=lo, cmax=hi, showscale=True,
                                             colorbar=dict(title=title, thickness=12))}])
    tick_days = days[::max(1, len(days) // 8)]
    day_btn = colour("dayn", "Viridis", 0, max(1.0, float(m["dayn"].max())), "day")
    day_btn["args"][1]["coloraxis"]["colorbar"].update(
        tickvals=[(pd.Timestamp(d) - d0).days + 0.5 for d in tick_days], ticktext=[f"{d:%b %d}" for d in tick_days])
    cl_btn = dict(method="update", label="cluster",
                  args=[{"marker.color": [CLUSTER_COLORS[c % len(CLUSTER_COLORS)] if c >= 0 else "#b8bcc2"
                                          for c, _ in groups]},
                        {"coloraxis.showscale": False}])
    song_btn = dict(method="update", label=f"song (score ≥ {thr:g})",
                    args=[{"marker.color": [[SONG_C if s >= thr else "#b8bcc2" for s in g["score"].fillna(-1)]
                                            for _, g in groups]},
                          {"coloraxis.showscale": False}])
    buttons = [colour("score", score_scale, 0, 1, "song score"), song_btn,
               colour("vocal", "Blues", 0, 1, "bird-sound score"), day_btn, cl_btn]
    menus = [dict(type="buttons", direction="right", x=0, y=1.01, xanchor="left", yanchor="bottom", showactive=True,
                  active=0, pad=dict(r=2, t=2), font=dict(size=11), buttons=buttons)]
    fig.update_layout(height=780, updatemenus=menus,
                      legend=dict(itemsizing="constant", font=dict(size=11), orientation="h", y=-0.02, x=0),
                      coloraxis=dict(colorscale=score_scale, cmin=0, cmax=1,
                                     colorbar=dict(title="song score", thickness=12)),
                      xaxis=dict(showticklabels=False, title="", zeroline=False),
                      yaxis=dict(showticklabels=False, title="", zeroline=False),
                      dragmode="zoom")

    rows = []
    for c, g in groups[1:] + groups[:1] if groups and groups[0][0] < 0 else groups:  # table: clusters, then the rest
        sc = g["score"]
        rows.append(f'<tr><td class="l">{_cluster_name(c)}</td><td>{len(g):,}</td>'
                    f"<td>{100 * (sc >= thr).mean():.0f}%</td><td>{sc.median():.2f}</td>"
                    f"<td>{g['vocal'].median():.2f}</td><td>{g['sound_sec'].median():.1f}</td>"
                    f"<td>{g['time'].min():%b %d} &ndash; {g['time'].max():%b %d}</td></tr>")
    table = ('<h3 id="clusters" data-toc="Clusters" data-lv="1">Clusters</h3><p class="note">Islands found automatically on the map. A cluster that is '
             "mostly song is the bird&#39;s song; others are usually call types, cage noise or silence. "
             "Listen to a few dots of each before trusting a label.</p>"
             '<div class="tbl"><table><thead><tr><th class="l">cluster</th><th>windows</th><th>song windows</th>'
             "<th>median song score</th><th>median bird-sound score</th><th>median sound (s)</th><th>days</th>"
             f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>")
    sub = (f'{len(m):,} windows ({win:g} s) with sound, of {meta.get("n_candidates", len(m)):,}, sampled evenly over '
           f'{len(days)} days &middot; map built {html.escape(str(meta.get("built", "?")))} &middot; '
           f"rebuilt when the data grows by {100 * float(cfg['map']['rebuild_growth']):.0f}% "
           "(or GUI: Tools &gt; Rebuild sound map)")
    day_bar = _map_day_bar(days) if (cfg.get("development") or {}).get("enabled") else ""
    parts = [f'<div class="sub">{sub}</div>',
             '<p class="note">Each dot is one window of a recording, placed by how it sounds to Perch (UMAP of '
             "its embedding): similar sounds land close together, so song, each call type and noise form "
             "separate islands. Distances between islands mean little. Colour by song score, day (song "
             "development), or cluster; click a legend entry to hide a cluster, double-click to show only it. "
             "To use dots as song reference: GUI, the bird&#39;s Song reference tab, "
             "<i>Choose clips&hellip;</i>. One dot per song bout instead (each bout heard from its start, the "
             "sound around it masked): the <i>bout map</i>, built with <code>chirpwatcher bout-map</code> "
             "(or in <i>Choose clips&hellip;</i>, Map: song bouts).</p>", _anchor("map-plot", "Map") + _fig_html(fig, top=60), day_bar, table]
    return "".join(parts)


def bout_map_section(m: pd.DataFrame, cfg, thr: float, fidx: dict) -> str:
    """The bout map (boutmap, built on request): one dot per song bout, placed by similarity; hover for
    the bout's spectrogram, click to open it in the player."""
    meta = m.attrs.get("meta", {})
    m = m[m["path"].isin(fidx)]
    if not len(m):
        return ""
    days = sorted(m["time"].dt.date.unique())
    d0 = pd.Timestamp(days[0])
    m = m.assign(dayn=((m["time"] - d0) / pd.Timedelta(days=1)).astype(np.float32), dur=(m["end"] - m["start"]))
    groups = [(c, g) for c, g in m.groupby("cluster")]
    groups = [x for x in groups if x[0] < 0] + [x for x in groups if x[0] >= 0]
    day_pos = {d: i for i, d in enumerate(days)}
    fig = go.Figure()
    for c, g in groups:
        idx = np.array([fidx[p] for p in g["path"]], np.float64)
        dayi = np.array([day_pos[t.date()] for t in g["time"]], np.float64)
        # kind 0: a bout (the player opens the recording at it)
        cd = np.column_stack([idx, g["start"].to_numpy(np.float64), g["end"].to_numpy(np.float64),
                              np.zeros(len(g)), dayi])
        text = [f"{t:%Y-%m-%d %H:%M:%S} · song bout {d:.1f} s · score {s:.2f} · {_cluster_name(c)}"
                for t, d, s in zip(g["time"], g["dur"], g["score"].fillna(np.nan))]
        fig.add_scattergl(x=g["x"].to_numpy(np.float32), y=g["y"].to_numpy(np.float32), mode="markers",
                          name=_cluster_name(c), customdata=cd, text=text, hovertemplate="%{text}<extra></extra>",
                          legendrank=c + 1 if c >= 0 else 100000,
                          marker=dict(size=6, opacity=0.7, color=g["dur"].to_numpy(np.float32), coloraxis="coloraxis",
                                      line=dict(width=0)))
    hi = max(1.0, float(np.quantile(m["dur"], 0.95)))

    def colour(col, scale, lo, top, title):
        return dict(method="update", label=title,
                    args=[{"marker.color": [g[col].to_numpy(np.float32).tolist() for _, g in groups]},
                          {"coloraxis": dict(colorscale=scale, cmin=lo, cmax=top, showscale=True,
                                             colorbar=dict(title=title, thickness=12))}])
    tick_days = days[::max(1, len(days) // 8)]
    day_btn = colour("dayn", "Viridis", 0, max(1.0, float(m["dayn"].max())), "day")
    day_btn["args"][1]["coloraxis"]["colorbar"].update(
        tickvals=[(pd.Timestamp(d) - d0).days + 0.5 for d in tick_days], ticktext=[f"{d:%b %d}" for d in tick_days])
    cl_btn = dict(method="update", label="cluster",
                  args=[{"marker.color": [CLUSTER_COLORS[c % len(CLUSTER_COLORS)] if c >= 0 else "#b8bcc2"
                                          for c, _ in groups]},
                        {"coloraxis.showscale": False}])
    score_scale = [[0, "#c9ccd1"], [0.5, "#f0b8bf"], [1, SONG_C]]
    buttons = [colour("dur", "Viridis", 0, hi, "bout length (s)"), day_btn,
               colour("score", score_scale, 0, 1, "bout score"), cl_btn]
    menus = [dict(type="buttons", direction="right", x=0, y=1.01, xanchor="left", yanchor="bottom", showactive=True,
                  active=0, pad=dict(r=2, t=2), font=dict(size=11), buttons=buttons)]
    fig.update_layout(height=700, updatemenus=menus,
                      legend=dict(itemsizing="constant", font=dict(size=11), orientation="h", y=-0.02, x=0),
                      coloraxis=dict(colorscale="Viridis", cmin=0, cmax=hi,
                                     colorbar=dict(title="bout length (s)", thickness=12)),
                      xaxis=dict(showticklabels=False, title="", zeroline=False),
                      yaxis=dict(showticklabels=False, title="", zeroline=False), dragmode="zoom")
    rows = []
    for c, g in groups[1:] + groups[:1] if groups and groups[0][0] < 0 else groups:
        rows.append(f'<tr><td class="l">{_cluster_name(c)}</td><td>{len(g):,}</td><td>{g["dur"].median():.1f}</td>'
                    f"<td>{g['score'].median():.2f}</td>"
                    f"<td>{g['time'].min():%b %d} &ndash; {g['time'].max():%b %d}</td></tr>")
    table = ('<div class="tbl"><table><thead><tr><th class="l">cluster</th><th>bouts</th><th>median length (s)</th>'
             f"<th>median bout score</th><th>days</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>")
    how = "the mean of its 5 s inputs" if meta.get("embedding", "mean") == "mean" else "its first 5 s"
    sub = (f"{len(m):,} song bouts of {meta.get('n_bouts', len(m)):,}, sampled evenly over {len(days)} days "
           f"&middot; a bout is {how} &middot; built {html.escape(str(meta.get('built', '?')))} "
           "&middot; rebuilt on request (<code>chirpwatcher bout-map</code>, or GUI: Choose clips&hellip; &gt; "
           "Map: song bouts)")
    note = ('<p class="note">Each dot is one <b>song bout</b>, placed by how it sounds to Perch (UMAP). Unlike the '
            "sound map&#39;s 5 s windows, cut wherever the recording&#39;s clock puts them, each bout is heard from "
            "its own start, and everything around it (calls, noise, other bouts) is replaced by the recording&#39;s "
            "quiet background: renditions of the same song land together, and a different song, or a bout "
            "cut too long or too short, stands apart. Hover a dot for the bout&#39;s spectrogram (with its "
            "syllables&#39; letters when the syllable analysis cut that bout), click it to play it. Colour by bout length, day, score or cluster; click a legend entry to hide a cluster. "
            "Bouts re-cut since the map was built are not on it.</p>")
    day_bar = _map_day_bar(days, "bouts", (8, 4), "cwboutday",
                           "watch the song&#39;s bouts gather, and move as the song changes")
    return (f'<div class="sub">{sub}</div>' + note + _anchor("bout-map-plot", "Bout map") + _fig_html(fig, top=60)
            + day_bar + table)


def _map_day_bar(days: list, what: str = "windows", sizes: tuple[int, int] = (6, 3), bar_id: str = "cwmapday",
                 watch: str = "watch the song island form and move") -> str:
    """Day slider under a map: the sound map (song development option), the bout map."""
    return (f'<div class="refbar cwmapday" id="{bar_id}" data-sizes="{sizes[0]},{sizes[1]}" '
            f'data-days="{html.escape(json.dumps([str(d) for d in days]))}">'
            f'<b>Day</b> <input type="range" min="0" max="{len(days)}" value="0" style="width:min(520px,60vw)"> '
            '<span class="lab"></span> <button type="button">&#9654; play</button>'
            f'<span class="note">one day&#39;s {what} in red, earlier days grey, later ones hidden: {watch}. '
            "Left end = all days; a colour button resets it.</span></div>"
            f"<script>{MAPDAY_JS}</script>")


# ------------------------------------------------------- song development --
DEV_NOTE = ("Computed from the Perch embeddings of each day's song windows (a sample of up to {per_day} a day). "
            "<b>Similarity</b> to {what}: rising to a plateau as the song settles on its final form. "
            "<b>Variability</b>: how far a day's song windows lie from that day's average song; falling as the "
            "song becomes stereotyped. <b>Change from the day before</b>: distance between the average songs of "
            "consecutive days. Bands: middle 50% of the windows. Values are cosine similarities / distances of "
            "Perch embeddings: compare days with each other, not with other birds' absolute numbers.")


def development_section(cfg, store, days: list, shift: int, events=(), fidx=None) -> str:
    """Optional song-development plots (development.enabled)."""
    from chirpwatcher import development as dv
    try:
        s = dv.update_sample(cfg, store)
        t, what = dv.day_stats(cfg, s)
    except Exception as err:  # an analysis problem must not cost the reports
        print(f"[development] not updated: {type(err).__name__}: {err}")
        return ""
    head = ""  # the overview puts it in its section
    tutor_missing = bool(cfg["development"].get("tutor")) and dv.tutor_centroid(cfg) is None
    warn = ('<p class="warn">Tutor / adult song folders are set but not embedded yet: run <code>chirpwatcher '
            "development --tutor</code> (GUI: Tools &gt; Compute tutor similarity). Until then the similarity is "
            "to the bird's own latest song.</p>") if tutor_missing else ""
    if t.empty:
        return (head + warn + f'<p class="note">Not enough song windows yet (at least {dv.MIN_WINDOWS} per day).</p>'
                + syllable_section(cfg, days, shift, events, fidx))
    x0, x1 = _day_range(days)
    x = _noon(t["day"])
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=(f"Similarity to {what}", "Variability within the day (lower = more "
                                        "stereotyped)", "Change from the day before"))
    for row, key, c in ((1, "sim", SONG_C), (2, "spread", "#4f8fc0")):
        fig.add_scatter(x=x, y=t[f"{key}_q25"], mode="lines", line=dict(width=0), hoverinfo="skip",
                        showlegend=False, row=row, col=1)
        fig.add_scatter(x=x, y=t[f"{key}_q75"], mode="lines", line=dict(width=0), fill="tonexty",
                        fillcolor="rgba(128,128,128,0.2)", hoverinfo="skip", showlegend=False, row=row, col=1)
        fig.add_scatter(x=x, y=t[f"{key}_med"], mode="lines+markers", line=dict(color=c, width=2),
                        marker=dict(size=6), showlegend=False, row=row, col=1,
                        text=[f"{r.day}: median {getattr(r, key + '_med'):.3f} (middle 50% "
                              f"{getattr(r, key + '_q25'):.3f}–{getattr(r, key + '_q75'):.3f}) · {r.n} of "
                              f"{r.seen:,} song windows" for r in t.itertuples()],
                        hovertemplate="%{text}<extra></extra>")
    ch = t[t["change"].notna()]
    fig.add_bar(x=_noon(ch["day"]), y=ch["change"], marker_color="#8a9097", width=0.6 * 86400000, showlegend=False,
                row=3, col=1, text=[f"{d}: {v:.4f}" for d, v in zip(ch["day"], ch["change"])],
                hovertemplate="%{text}<extra></extra>", textposition="none")
    ax = _day_axis(x0, x1, len(days))
    fig.update_xaxes(**{k: v for k, v in ax.items() if k != "title"})
    fig.update_xaxes(title="day", row=3, col=1)
    fig.update_yaxes(title_text="cosine similarity", row=1, col=1)
    fig.update_yaxes(title_text="distance", row=2, col=1)
    fig.update_yaxes(title_text="distance", rangemode="tozero", row=3, col=1)
    fig.update_layout(height=760, meta=dict(dayaxes=["xaxis", "xaxis2", "xaxis3"]))
    _add_events(fig, events, shift)
    note = '<p class="note">' + DEV_NOTE.format(per_day=int(cfg["development"]["per_day"]), what=what) + "</p>"
    return (head + warn + note + _anchor("dev-similarity", "Similarity, variability, change") + _fig_html(fig)
            + syllable_section(cfg, days, shift, events, fidx))


SYL_NOTE = ("A sample of song bouts ({bouts} from {ndays} days) cut into syllables wherever the sound rises "
            "{thr:g} dB above the bout&#39;s quiet; syllables that look alike (spectrogram shape and length) are "
            "grouped into <b>types</b>, lettered in song order (A usually comes first; see Syntax below). Early in development types are "
            "blurred and shift; as the song crystallises they sharpen into the few syllables of the motif. "
            "Hover a dot for its spectrogram (the syllable marked in its type&#39;s colour); click it to "
            "hear the syllable, then its bout. Click a legend entry to hide a type. <b>A region</b>: choose "
            "<i>box select</i> or <i>lasso</i> (top right of the map) and draw around it, to hear its syllables "
            "one after another (a random pick), see them side by side and what types and days they come from "
            "(double-click the map to clear it). Built {built}; redone "
            "with the report when a new day of song comes in, or now with <code>chirpwatcher development "
            "--syllables</code> (GUI: Tools &gt; Redo syllables now).")


def _type_colour(c: int) -> str:
    from chirpwatcher import syllables as sy
    if c == sy.NOISE:
        return "#6b6f75"
    return CLUSTER_COLORS[sy.colour_slot(c) % len(CLUSTER_COLORS)] if c >= 0 else "#b8bcc2"


HOW = {1: "your label", 2: "typed from your labels", 3: "unsure: between your types", 4: "far from your labelled syllables",
       5: "typed by following the song (near recent syllables typed from your labels)"}

CORR_CSS = """
.cwcorr { margin:2px 0 6px; font-size:12px; color:var(--muted); }
.cwcorr > button { font-size:12px; cursor:pointer; }
.cwcorr > button.open { font-weight:600; }
.cwcorr .ccbody { border:1px solid var(--line); border-radius:6px; padding:6px 8px; margin-top:4px; }
.cwcorr .ccrow { margin:3px 0; display:flex; flex-wrap:wrap; gap:4px 8px; align-items:center; }
.cwcorr .ccrow b { color:var(--fg); }
.cwcorr select, .cwcorr input, .cwcorr .ccrow button { font-size:12px; }
.cwcorr .cce { display:inline-flex; align-items:center; gap:2px; border:1px solid var(--line); border-radius:10px;
               padding:0 2px 0 8px; }
.cwcorr .cce button { border:0; background:none; color:var(--muted); cursor:pointer; font-size:14px; padding:0 4px; }
.cwcorr .cce button:hover { color:#d1495b; }
.cwcorr [data-c=st] { color:var(--fg); }
"""

REVIEW_CSS = """
.cwrev { margin:4px 0 6px; font-size:12px; color:var(--muted); border:1px solid var(--line); border-radius:6px; padding:2px 8px; }
.cwrev > summary { cursor:pointer; color:var(--fg); font-weight:600; padding:3px 0; }
.cwrev > summary .n { font-weight:400; color:var(--muted); }
.cwrev table { border-collapse:collapse; margin:4px 0; }
.cwrev td, .cwrev th { padding:2px 8px; text-align:left; vertical-align:middle; border-bottom:1px solid var(--line); }
.cwrev th { font-weight:600; color:var(--muted); }
.cwrev td.num { text-align:right; font-variant-numeric:tabular-nums; }
.cwrev img { vertical-align:middle; border-radius:3px; margin-right:4px; }
.cwrev button { font-size:12px; cursor:pointer; }
.cwrev .rs { color:var(--fg); }
"""

REVIEW_JS = r"""
(function () {
  const S = () => window.cwSpec, R = window.CW_REVIEW || {};
  let playing = 0;
  async function play(cds, btn, msg) {
    const sp = S();
    if (!sp || !sp.on()) { msg.textContent = 'Tick \u201cShow spectrograms\u201d at the top of the page to hear them.'; return; }
    const me = ++playing;
    msg.textContent = '';
    btn.disabled = true;
    try {
      const ctx = sp.ctx();
      if (ctx.state === 'suspended') await ctx.resume();
      const clips = await Promise.all(cds.map(cd => sp.clip(cd)));
      const rate = sp.rate ? sp.rate() : 1;
      let t0 = ctx.currentTime + 0.05;
      for (const c of clips) {
        if (me !== playing) break;
        const b = ctx.createBuffer(1, c.x.length, c.sr); b.copyToChannel(c.x, 0);
        const s = ctx.createBufferSource(); s.buffer = b; s.playbackRate.value = rate; s.connect(ctx.destination);
        s.start(t0);
        t0 += c.x.length / c.sr / rate + 0.35;
      }
      setTimeout(() => { btn.disabled = false; }, Math.max(0, (t0 - ctx.currentTime) * 1000));
    } catch (e) { msg.textContent = ' ' + (e && e.message || e); btn.disabled = false; }
  }
  document.querySelectorAll('.cwrev').forEach(box => {
    const msg = box.querySelector('.rs');
    box.querySelectorAll('[data-play]').forEach(b => b.addEventListener('click', () => play((R.play || {})[b.dataset.play] || [], b, msg)));
    box.querySelectorAll('[data-merge]').forEach(b => b.addEventListener('click', () => {
      if (!window.cwCorr) { msg.textContent = 'The map is needed for corrections.'; return; }
      const [a, to] = JSON.parse(b.dataset.merge);
      if (window.cwCorr.merge(a, to)) { b.disabled = true; b.textContent = 'merged \u2713'; }
    }));
    box.querySelectorAll('[data-sel]').forEach(b => b.addEventListener('click', () => {
      if (window.cwCorr) window.cwCorr.select((R.sel || {})[b.dataset.sel] || [], b.dataset.what || '');
    }));
  });
})();
"""

CORR_HTML = """<div class="cwcorr" id="cwcorr"><button type="button" data-c="on" title="merge, rename and move syllable
types, mark sounds that are not syllables; the corrections also type the syllables of the days to come">&#9998; Correct
the types&hellip;</button> <span data-c="st"></span><div class="ccbody" hidden>
<div class="ccrow"><b>Merge</b> <select data-c="mfrom"></select> into <select data-c="mto"></select>
<button type="button" data-c="merge">merge</button> &middot; <b>Rename</b> <select data-c="rfrom"></select> to
<input type="text" data-c="rto" size="10" placeholder="new name"> <button type="button" data-c="rename">rename</button></div>
<div class="ccrow"><b>Selected</b> <span data-c="nsel"></span> &rarr; <select data-c="mvto"></select>
<input type="text" data-c="mvnew" size="10" placeholder="its name" hidden> <button type="button" data-c="move">move</button></div>
<div class="ccrow"><b>Changes</b> <span data-c="list"></span></div>
<div class="ccrow"><button type="button" data-c="save">&#128190; Save corrections</button>
<button type="button" data-c="reset">undo all</button></div>
<p class="note">Changes recolour the map at once (the legend keeps the old names until the syllables are redone) and are
kept in this browser until saved. <b>Save corrections</b> writes <code>syllable_corrections.json</code> into the bird&#39;s
output folder (Chrome, Edge: choose the folder once; other browsers download the file, to be moved there): a label for
every syllable shown, i.e. the types as you accept them now. When the syllables are next redone, these become
<i>reference examples</i>, and every syllable, today&#39;s and the days to come, gets the type of its nearest reference
examples by sound (spectrogram shape and length). A syllable far from all of them is not forced into a type: groups of
such syllables appear as new types (&ldquo;new 1&rdquo;, &hellip;) for you to name or merge, the rest stay unsorted.
Save again after each round of corrections.</p></div></div>"""

CORR_JS = r"""
(function () {
  const box = document.getElementById('cwcorr'), C = window.CW_CORR;
  if (!box || !C) return;
  const q = s => box.querySelector(s), esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const anchor = document.getElementById('syl-map'), gd = anchor && anchor.nextElementSibling && anchor.nextElementSibling.querySelector('.js-plotly-plot');
  if (!gd) return;
  const SYL = window.CW_SYL || {}, NOISE = 'noise', show = l => l === null ? 'unsorted' : l === NOISE ? 'not a syllable' : l;
  // every syllable dot: [trace, point, file, onset, its type's name as built]
  const arr = v => v && v._inputArray ? v._inputArray : v;
  const rows = t => {
    const raw = arr(t.customdata);
    if (!raw || !raw.length) return [];
    if (typeof raw[0] === 'object') return raw;
    const m = +String(t.customdata.shape || '').split(',')[1] || 0;
    return m ? Array.from({length: raw.length / m}, (_, i) => raw.slice(i * m, i * m + m)) : [];
  };
  const dots = [], traces = new Set();
  gd.data.forEach((t, ti) => rows(t).forEach((r, pi) => {
    if (r.length < 7 || +r[3] !== 2) return;
    const c = Math.round(+r[6]), base = c === -2 ? NOISE : c < 0 ? null : (SYL[c] || {}).name || null;
    dots.push({ti, pi, f: Math.round(+r[0]), on: +r[1], base});
    traces.add(ti);
  }));
  const key = d => d.ti + ':' + d.pi;
  // colours: the types' own; a new name gets the next colour slot (as the build will give it)
  const colour = {}, slot = Object.assign({}, C.slots || {});
  Object.values(SYL).forEach(s => { colour[s.name] = s.color; });
  let next = Math.max(-1, ...Object.values(slot)) + 1;
  const colourOf = l => {
    if (l === null) return '#b8bcc2';
    if (l === NOISE) return '#6b6f75';
    if (!colour[l]) { slot[l] = next++; colour[l] = C.palette[slot[l] % C.palette.length]; }
    return colour[l];
  };
  // the type names in colour order, renames in place, for the build (keeps the colours you see)
  const colourNames = () => {
    const out = [];
    Object.entries(slot).forEach(([n, i]) => { out[i] = n; });
    for (const e of edits) if (e.op === 'rename') { const i = out.indexOf(e.from); if (i >= 0 && !out.includes(e.to)) { out[i] = e.to; slot[e.to] = i; } }
    for (let i = 0; i < out.length; i++) if (out[i] === undefined) out[i] = '';
    return out;
  };
  // the changes, in order; kept in this browser until saved
  const store = 'cwcorr:' + (typeof CW_BIRD === 'string' ? CW_BIRD : '') + ':' + C.built;
  let edits = [];
  try { edits = (JSON.parse(localStorage.getItem(store) || '[]') || []).map(e => e.op === 'move' ? Object.assign(e, {pts: new Set(e.pts)}) : e); } catch (e) { edits = []; }
  const keep = () => { try { localStorage.setItem(store, JSON.stringify(edits.map(e => e.op === 'move' ? Object.assign({}, e, {pts: [...e.pts]}) : e))); } catch (e) {} };
  const label = d => {
    let l = d.base;
    for (const e of edits) {
      if (e.op === 'move') { if (e.pts.has(key(d))) l = e.to; }
      else if (l === e.from) l = e.to;
    }
    return l;
  };
  const names = () => {
    const s = new Set();
    Object.keys(SYL).map(Number).filter(c => c >= 0).sort((a, b) => a - b).forEach(c => s.add(SYL[c].name));
    dots.forEach(d => { const l = label(d); if (l !== null && l !== NOISE) s.add(l); });
    edits.forEach(e => { if (e.to && e.to !== NOISE) s.add(e.to); });
    return [...s].filter(n => dots.some(d => label(d) === n));
  };
  const opts = (sel, list, extra) => {
    const v = sel.value;
    sel.innerHTML = list.map(n => `<option value="${esc(n)}">${esc(n)}</option>`).join('') + (extra || '');
    if ([...sel.options].some(o => o.value === v)) sel.value = v;
  };
  let selected = [];
  function refresh() {
    const ns = names();
    opts(q('[data-c=mfrom]'), ns); opts(q('[data-c=mto]'), ns, '<option value="noise">not a syllable</option>');
    opts(q('[data-c=rfrom]'), ns);
    opts(q('[data-c=mvto]'), ns, '<option value="+new">new type&hellip;</option><option value="noise">not a syllable</option>' +
      '<option value="+none">unsorted</option>');
    q('[data-c=mvnew]').hidden = q('[data-c=mvto]').value !== '+new';
    q('[data-c=nsel]').textContent = selected.length ? `${selected.length} syllable${selected.length === 1 ? '' : 's'}` : 'none (draw a box or lasso on the map)';
    q('[data-c=move]').disabled = !selected.length;
    const list = q('[data-c=list]');
    list.innerHTML = edits.length ? edits.map((e, i) => `<span class="cce">${e.op === 'move' ? `${e.n} moved to <b>${esc(show(e.to))}</b>`
      : e.op === 'rename' ? `<b>${esc(e.from)}</b> renamed <b>${esc(e.to)}</b>` : `<b>${esc(e.from)}</b> merged into <b>${esc(show(e.to))}</b>`}` +
      `<button type="button" data-u="${i}" title="undo this">&times;</button></span>`).join('') : 'none yet';
    list.querySelectorAll('[data-u]').forEach(b => b.addEventListener('click', () => { edits.splice(+b.dataset.u, 1); changed(); }));
    q('[data-c=save]').disabled = false;
  }
  function recolour() {
    const by = {};
    dots.forEach(d => { (by[d.ti] = by[d.ti] || [])[d.pi] = colourOf(label(d)); });
    const tis = [...traces];
    Plotly.restyle(gd, {'marker.color': tis.map(ti => by[ti])}, tis);
  }
  function changed() { keep(); refresh(); recolour(); }
  // a renamed type keeps its colour (and its place in the colour list)
  const carry = e => { if (e.op === 'rename' && colour[e.from] && !colour[e.to]) { colour[e.to] = colour[e.from]; slot[e.to] = slot[e.from]; } };
  edits.forEach(carry);
  const add = e => { carry(e); edits.push(e); changed(); };
  q('[data-c=merge]').addEventListener('click', () => {
    const a = q('[data-c=mfrom]').value, b = q('[data-c=mto]').value;
    if (a && b && a !== b) add({op: 'merge', from: a, to: b});
  });
  q('[data-c=rename]').addEventListener('click', () => {
    const a = q('[data-c=rfrom]').value, b = q('[data-c=rto]').value.trim();
    if (!a || !b || a === b) return;
    if (/^(noise|unsorted|not a syllable)$/i.test(b)) { status('That name is taken by the page; choose another.'); return; }
    add({op: 'rename', from: a, to: b}); q('[data-c=rto]').value = '';
  });
  q('[data-c=mvto]').addEventListener('change', refresh);
  q('[data-c=move]').addEventListener('click', () => {
    let to = q('[data-c=mvto]').value;
    if (to === '+none') to = null;
    else if (to === '+new') {
      to = q('[data-c=mvnew]').value.trim();
      if (!to || /^(noise|unsorted|not a syllable)$/i.test(to)) { status('Type a name for the new type.'); return; }
    }
    if (!selected.length) return;
    add({op: 'move', to, pts: new Set(selected.map(key)), n: selected.length});
    q('[data-c=mvnew]').value = '';
  });
  q('[data-c=reset]').addEventListener('click', () => { if (edits.length && confirm('Undo all the changes not saved yet?')) { edits = []; changed(); } });
  const status = t => { q('[data-c=st]').innerHTML = t; };
  // the selected region (box or lasso on the map)
  gd.on('plotly_selected', ev => {
    const pts = (ev && ev.points) || [], m = new Map(dots.map(d => [key(d), d]));
    selected = pts.map(p => m.get(p.curveNumber + ':' + (p.pointNumber !== undefined ? p.pointNumber : p.pointIndex))).filter(Boolean);
    refresh();
  });
  gd.on('plotly_deselect', () => { selected = []; refresh(); });
  q('[data-c=on]').addEventListener('click', () => {
    const b = q('.ccbody'); b.hidden = !b.hidden;
    q('[data-c=on]').classList.toggle('open', !b.hidden);
    if (!b.hidden) { refresh(); if (edits.length) recolour(); }
  });
  // for the suggested merges and the review: merge two types, or select given syllables on the map
  const openPanel = () => {
    const b = q('.ccbody');
    if (b.hidden) { b.hidden = false; q('[data-c=on]').classList.add('open'); refresh(); if (edits.length) recolour(); }
  };
  const near = (a, b) => Math.abs(a - b) < 0.002;
  window.cwCorr = {
    names: () => names(),
    merge: (a, b) => {
      openPanel();
      const ns = names();
      if (!ns.includes(a) || (b !== NOISE && !ns.includes(b))) {
        status(`<b>${esc(!ns.includes(a) ? a : b)}</b> is not a type any more (merged or renamed above).`); return false;
      }
      add({op: 'merge', from: a, to: b});
      status(`Merged <b>${esc(a)}</b> into <b>${esc(b)}</b> (not saved yet).`);
      box.scrollIntoView({behavior: 'smooth', block: 'start'});
      return true;
    },
    select: (ids, what) => {  // ids: [[file, onset], ...]
      openPanel();
      const by = new Map();
      ids.forEach(([f, on]) => { (by.get(f) || by.set(f, []).get(f)).push(on); });
      selected = dots.filter(d => (by.get(d.f) || []).some(on => near(on, d.on)));
      const per = {};
      selected.forEach(d => { (per[d.ti] = per[d.ti] || []).push(d.pi); });
      const tis = [...traces];
      Plotly.restyle(gd, {selectedpoints: tis.map(ti => per[ti] || [])}, tis);
      refresh();
      status(`${selected.length} syllables${what ? ' of ' + esc(what) : ''} selected on the map: move them (below) to a type, ` +
             'a new type or <i>not a syllable</i>; double-click the map to clear.');
      box.scrollIntoView({behavior: 'smooth', block: 'start'});
    },
  };

  // ---- saving: syllable_corrections.json in the bird's output folder (Chrome, Edge: written there,
  // the folder chosen once; other browsers: downloaded, to be put there)
  const idb = (mode, fn) => new Promise((ok, bad) => {
    const r = indexedDB.open('chirpwatcher_out', 1);
    r.onupgradeneeded = () => r.result.createObjectStore('dirs');
    r.onerror = () => bad(r.error);
    r.onsuccess = () => {
      try { const t = r.result.transaction('dirs', mode), x = fn(t.objectStore('dirs')); t.oncomplete = () => ok(x && x.result); t.onerror = () => bad(t.error); }
      catch (e) { bad(e); }
    };
  });
  const outName = C.out.replace(/[\\/]+$/, '').split(/[\\/]/).pop();
  async function folder() {
    let h = null;
    try { h = await idb('readonly', s => s.get(C.out)); } catch (e) { h = null; }
    if (h) {
      let p = await h.queryPermission({mode: 'readwrite'});
      if (p !== 'granted') p = await h.requestPermission({mode: 'readwrite'});
      if (p === 'granted') return h;
    }
    status(`Choose the bird&#39;s output folder: <code>${esc(C.out)}</code>`);
    h = await window.showDirectoryPicker({id: 'cwout', mode: 'readwrite'});
    let models = true;
    try { await h.getDirectoryHandle('models'); } catch (e) { models = false; }
    if (h.name !== outName || !models) {  // only ever into the bird's output folder, never next to the recordings
      alert(`"${h.name}" is not the bird's output folder (${C.out}: it has a "models" folder). Nothing was saved there; ` +
            'the file is downloaded instead (move it into the output folder).');
      return null;
    }
    try { await idb('readwrite', s => s.put(h, C.out)); } catch (e) {}
    return h;
  }
  q('[data-c=save]').addEventListener('click', async () => {
    const labels = [];
    let n = 0;
    for (const d of dots) {
      const l = label(d), p = C.files[d.f];
      if (l === null || !p) continue;
      labels.push([p, Math.round(d.on * 10000) / 10000, l]); n++;
    }
    const summary = edits.map(e => ({op: e.op, from: e.from || null, to: e.to, n: e.n || dots.filter(d => d.base === e.from).length}));
    const text = JSON.stringify({version: 1, bird: typeof CW_BIRD === 'string' ? CW_BIRD : '', built: C.built, saved: new Date().toISOString(),
                                 labels, edits: summary, names: colourNames()});
    const done = where => {
      edits = []; keep();
      status(`Saved: a label for each of ${n.toLocaleString()} syllables ${where}. They are taken in when the syllables are next ` +
             'redone (<code>chirpwatcher report</code>, the watcher&#39;s next update, or GUI: Tools &gt; Redo syllables now); from ' +
             'then on new syllables are typed from them. The map shows your changes until then.');
    };
    try {
      if (window.showDirectoryPicker) {
        const h = await folder();
        if (h) {
          const f = await h.getFileHandle(C.file, {create: true}), w = await f.createWritable();
          await w.write(text); await w.close();
          done(`to <code>${esc(h.name)}/${esc(C.file)}</code>`);
          return;
        }
      }
    } catch (e) {
      if (e && e.name === 'AbortError') { status('Not saved.'); return; }
      status('Could not write to the folder (' + esc(e.message || e) + '); downloading instead.');
    }
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], {type: 'application/json'})); a.download = C.file;
    document.body.appendChild(a); a.click(); a.remove();
    done(`as a download: move <code>${esc(C.file)}</code> into <code>${esc(C.out)}</code>`);
  });
  if (C.pending) status(`Corrections saved ${esc(C.pending)} are waiting to be taken in (next time the syllables are redone).`);
  if (edits.length) { q('.ccbody').hidden = false; q('[data-c=on]').classList.add('open'); setTimeout(() => { refresh(); recolour(); }, 0); }
})();
"""


def syllable_section(cfg, days, shift, events=(), fidx=None) -> str:
    """Syllable types (development.enabled, after `development --syllables`): their map, their share
    per day, their duration and pitch over the days, and the average spectrogram of each."""
    from chirpwatcher import syllables as sy
    head = '<h3 id="syllables" data-toc="Syllables" data-lv="1">Syllables</h3>'
    got = sy.load(cfg)
    if got is None:
        return head + ('<p class="note">Not cut into syllables yet (it needs at least '
                       f"{sy.MIN_BOUTS} song bouts and {sy.MIN_SYLLABLES} syllables).</p>")
    t, mean, meta = got
    t = t[t["day"].isin(set(days))].reset_index(drop=True)
    if t.empty:
        return head + '<p class="note">No syllables on the days of this report.</p>'
    fidx = fidx or {}
    sdays = sorted(t["day"].unique())
    dpos = {d: i for i, d in enumerate(sdays)}
    t["dayi"] = t["day"].map(dpos).astype(float)
    t["ms"] = t["dur"].astype(float) * 1000
    cnt = t["type"].value_counts()
    types = sorted(c for c in cnt.index if c >= 0) + ([-1] if -1 in cnt.index else [])  # A, B, ...: song order
    noise = int(cnt.get(sy.NOISE, 0))
    rng = np.random.default_rng(0)
    note = '<p class="note">' + SYL_NOTE.format(bouts=meta.get("bouts", "?"), ndays=meta.get("days", "?"),
                                                 thr=float(meta.get("params", {}).get("threshold_db", 0)),
                                                 built=html.escape(str(meta.get("built", "?")))) + "</p>"

    # 1. syllable map
    fig = go.Figure()
    order = [-1] + [c for c in types if c >= 0] if -1 in types else types  # unsorted drawn first, underneath
    if noise:
        order = [sy.NOISE] + order  # "not a syllable": on the map only (so it can be undone), left out of the rest
    groups = []
    for c in order:
        g = t[t["type"] == c]
        g = g.iloc[rng.permutation(len(g))]  # random drawing order: no day hides another
        groups.append(g)
        idx = np.array([fidx.get(p, -1) for p in g["path"]], np.float64)
        # [file, syllable on, off, 2 = syllable, bout on, off, type, day number]: the page marks the
        # syllable in its type's colour and plays the syllable or its bout; a selected region is summed
        # up by type and day
        cd = np.column_stack([idx, g["onset"].to_numpy(np.float64), g["offset"].to_numpy(np.float64),
                              np.full(len(g), 2.0), g["bout_on"].to_numpy(np.float64),
                              g["bout_off"].to_numpy(np.float64), np.full(len(g), float(c)),
                              g["dayi"].to_numpy(np.float64)])
        text = [f"{sy.type_name(c)} · {tm:%Y-%m-%d %H:%M:%S} · {ms:.0f} ms · {f / 1000:.1f} kHz"
                + (f" · {HOW[h]}" if h in HOW else "")
                for tm, ms, f, h in zip(g["time"], g["ms"], g["freq"], g["how"].astype(int))]
        fig.add_scattergl(x=g["x"].to_numpy(np.float32), y=g["y"].to_numpy(np.float32), mode="markers",
                          name=f"{sy.type_name(c)} ({len(g):,})", customdata=cd if (idx >= 0).all() else None,
                          text=text, hovertemplate="%{text}<extra></extra>",
                          legendrank=c + 1 if c >= 0 else 100000 - c,
                          marker=dict(size=4, opacity=0.7, color=_type_colour(c), line=dict(width=0)))
    tick = sdays[::max(1, len(sdays) // 8)]
    cbar_day = dict(title="day", thickness=12, tickvals=[dpos[d] for d in tick], ticktext=[f"{d:%b %d}" for d in tick])
    buttons = [dict(method="update", label="type", args=[{"marker.color": [_type_colour(c) for c in order]},
                                                         {"coloraxis.showscale": False}]),
               dict(method="update", label="day",
                    args=[{"marker.color": [g["dayi"].tolist() for g in groups], "marker.coloraxis": "coloraxis"},
                          {"coloraxis": dict(colorscale="Viridis", cmin=0, cmax=max(1, len(sdays) - 1),
                                             showscale=True, colorbar=cbar_day)}]),
               dict(method="update", label="duration",
                    args=[{"marker.color": [np.log10(g["ms"].clip(lower=1)).round(3).tolist() for g in groups],
                           "marker.coloraxis": "coloraxis"},
                          {"coloraxis": dict(colorscale="Plasma", cmin=1, cmax=2.7, showscale=True,
                                             colorbar=dict(title="ms", thickness=12, tickvals=[1, 1.5, 2, 2.5],
                                                           ticktext=["10", "30", "100", "300"]))}])]
    drag = [dict(method="relayout", label=lab, args=[{"dragmode": m}])
            for lab, m in (("zoom", "zoom"), ("box select", "select"), ("lasso", "lasso"))]
    fig.update_layout(height=620, legend=dict(itemsizing="constant", font=dict(size=11)),
                      updatemenus=[dict(type="buttons", direction="right", x=0, y=1.01, xanchor="left",
                                        yanchor="bottom", showactive=True, active=0, pad=dict(r=2, t=2),
                                        font=dict(size=11), buttons=buttons),
                                   dict(type="buttons", direction="right", x=1, y=1.01, xanchor="right",
                                        yanchor="bottom", showactive=True, active=0, pad=dict(r=2, t=2),
                                        font=dict(size=11), buttons=drag)],
                      coloraxis=dict(showscale=False, colorscale="Viridis"),
                      xaxis=dict(showticklabels=False, title="", zeroline=False),
                      yaxis=dict(showticklabels=False, title="", zeroline=False), dragmode="zoom")

    t = t[t["type"] != sy.NOISE].reset_index(drop=True)  # sounds marked "not a syllable": map only

    # 2. per day: share of each type, its duration and its pitch
    per = t.groupby(["day", "type"]).agg(n=("ms", "size"), ms=("ms", "median"), f=("freq", "median")).reset_index()
    tot = t.groupby("day").size()
    per["share"] = 100 * per["n"] / per["day"].map(tot)
    f2 = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                       subplot_titles=("Share of each syllable type per day", "Duration per type (median)",
                                       "Mean frequency per type (median)"))
    # The stack's order (bottom to top) can be switched: song order, the most common types overall at the
    # bottom, or each day's most common at the bottom; unsorted always on top. Each bar starts at an explicit
    # base (bars overlaid, not stacked by plotly), so only the bases change.
    sh = per.pivot(index="day", columns="type", values="share").fillna(0.0)
    real = [c for c in types if c >= 0]
    tail = [-1] if -1 in types else []
    overall = sorted(real, key=lambda c: (-cnt[c], c)) + tail
    stacks = {"song": {d: types for d in sh.index}, "share": {d: overall for d in sh.index},
              "day": {d: sorted(real, key=lambda c: (-sh.at[d, c] if c in sh.columns else 0, c)) + tail
                      for d in sh.index}}

    def bases(how: str, c: int, ds) -> list:
        out = []
        for d in ds:
            o = stacks[how][d]
            out.append(round(float(sum(sh.at[d, x] for x in o[:o.index(c)] if x in sh.columns)), 3))
        return out
    bar_ix, base_by = [], {k: [] for k in stacks}
    for c in types:
        g = per[per["type"] == c].sort_values("day")
        name, col = sy.type_name(c), _type_colour(c)
        bar_ix.append(len(f2.data))
        for k in stacks:
            base_by[k].append(bases(k, c, g["day"]))
        f2.add_bar(x=_noon(g["day"]), y=g["share"], name=name, legendgroup=name, marker_color=col,
                   base=base_by["song"][-1], width=0.7 * 86400000, row=1, col=1, textposition="none",
                   text=[f"{name}: {s:.0f}% ({n} of {tot[d]})" for d, s, n in zip(g["day"], g["share"], g["n"])],
                   hovertemplate="%{text}<extra></extra>")
        if c < 0:
            continue
        g = g[g["n"] >= 5]
        for row, key, fmt in ((2, "ms", "{:.0f} ms"), (3, "f", "{:.2f} kHz")):
            vals = g[key] / (1000 if key == "f" else 1)
            f2.add_scatter(x=_noon(g["day"]), y=vals, mode="lines+markers", name=name, legendgroup=name,
                           showlegend=False, line=dict(color=col, width=1.5), marker=dict(size=5), row=row, col=1,
                           text=[f"{name} {d}: " + fmt.format(v) + f" ({n} syllables)"
                                 for d, v, n in zip(g["day"], vals, g["n"])], hovertemplate="%{text}<extra></extra>")
    x0, x1 = _day_range(days)
    ax = _day_axis(x0, x1, len(days))
    f2.update_xaxes(**{k: v for k, v in ax.items() if k != "title"})
    f2.update_xaxes(title="day", row=3, col=1)
    f2.update_yaxes(title_text="% of syllables", range=[0, 100], row=1, col=1)
    f2.update_yaxes(title_text="ms", type="log", tickvals=[5, 10, 20, 50, 100, 200, 500, 1000], row=2, col=1)
    f2.update_yaxes(title_text="kHz", row=3, col=1)
    order_btns = [dict(method="restyle", label=lab, args=[{"base": base_by[k]}, bar_ix])
                  for lab, k in (("song order", "song"), ("by share", "share"), ("by share, each day", "day"))]
    f2.update_layout(height=820, barmode="overlay", meta=dict(dayaxes=["xaxis", "xaxis2", "xaxis3"]),
                     legend=dict(font=dict(size=11), traceorder="normal"),
                     updatemenus=[dict(type="buttons", direction="right", x=0, y=1.0, xanchor="left",
                                       yanchor="bottom", showactive=True, active=0, pad=dict(r=2, t=2, b=2),
                                       font=dict(size=11), buttons=order_btns)])  # left: the plot's toolbar is right
    _add_events(f2, events, shift)

    # 3. table: one row per type with its average spectrogram
    last, first = sdays[-1], sdays[0]
    rows = []
    for c in types:
        g = t[t["type"] == c]
        ms = float(g["ms"].median())
        img = (f'<img src="{sy.patch_png(mean[c], int(min(240, max(14, ms))), 56)}" alt="" '
               f'title="average spectrogram, {sy.NF} frequency steps over the band">' if 0 <= c < len(mean) else "")
        share = lambda d: 100 * (g["day"] == d).sum() / max(1, int(tot.get(d, 0)))
        rows.append(f'<tr><td class="l"><span style="color:{_type_colour(c)}">&#9632;</span> {sy.type_name(c)}</td>'
                    f'<td class="l">{img}</td><td>{len(g):,}</td><td>{ms:.0f}</td>'
                    f"<td>{g['freq'].median() / 1000:.2f}</td><td>{g['entropy'].median():.2f}</td>"
                    f"<td>{g['day'].min():%b %d} &ndash; {g['day'].max():%b %d}</td>"
                    f"<td>{share(first):.0f}%</td><td>{share(last):.0f}%</td></tr>")
    table = ('<div class="tbl"><table><thead><tr><th class="l">type</th><th class="l">average spectrogram '
             '(width ~ length)</th><th>syllables</th><th>median ms</th><th>mean kHz</th><th>entropy</th>'
             f"<th>days</th><th>share {first:%b %d}</th><th>share {last:%b %d}</th></tr></thead>"
             f"<tbody>{''.join(rows)}</tbody></table></div>")
    asg = meta.get("assigned")
    how = (f" &middot; typed from your corrections: {asg.get('1', 0):,} labelled by you, {asg.get('2', 0):,} from "
           f"your labels" + (f", {asg.get('5', 0):,} by following the song" if asg.get("5") else "")
           + f", {asg.get('3', 0):,} unsure, {asg.get('4', 0):,} far from them"
           + (f" &middot; {noise:,} not syllables" if noise else "") if asg else "")
    sub = (f'<div class="sub">{len(t):,} syllables, {len([c for c in types if c >= 0])} types{how}</div>')
    pal = {int(c): {"name": sy.type_name(c), "color": _type_colour(c)} for c in types}
    corr = sy.read_corrections(cfg)
    files = {int(fidx[q]): q for q in set(t["path"]) | set(got[0]["path"]) if q in fidx}
    cdata = {"out": str(cfg.output_dir), "file": sy.CORRECTIONS, "built": str(meta.get("built", "")),
             "files": files, "palette": CLUSTER_COLORS,
             "slots": {sy.type_name(c): sy.colour_slot(int(c)) for c in types if c >= 0},
             "pending": str(corr.get("saved", "?")) if corr is not None and sy.corrections_pending(cfg) else ""}
    sdays_js = {"days": [f"{d:%b %d}" for d in sdays], "n": [int(tot.get(d, 0)) for d in sdays]}
    script = (f"<script>window.CW_SYL = {json.dumps(pal)};window.CW_SYLDAYS = {json.dumps(sdays_js)};"
              f"window.CW_CORR = {json.dumps(cdata)};</script><script>{CORR_JS}</script>")
    mg = ('<label class="note" style="display:block;margin:2px 0 4px"><input type="checkbox" id="cwmapgraph"> '
          'show the main transitions on the map (the arrows the syntax graph below shows, with its cut-offs; '
          'from the middle of each type&#39;s island)</label>')
    corr_bar = f"<style>{CORR_CSS}</style>{CORR_HTML}"
    review, rdata, drift = _syllable_review(cfg, got[0], t, meta, mean, fidx, sdays, days)
    script += (f"<style>{REVIEW_CSS}</style><script>window.CW_REVIEW = {json.dumps(rdata)};</script>"
               f"<script>{REVIEW_JS}</script>")
    return (head + sub + note + review + corr_bar + mg + _anchor("syl-map", "Syllable map", 2) + _fig_html(fig, top=60)
            + drift
            + _anchor("syl-days", "Types per day", 2) + _fig_html(f2) + _anchor("syl-types", "Type table", 2) + table
            + _syntax_section(t, sdays, days, cfg, shift, events, fidx, mean) + script)


def _cd(x, fidx: dict, c: int) -> list | None:
    """A syllable as the map's dots carry it: [file, on, off, 2, bout on, off, type, day number]."""
    f = fidx.get(x["path"], -1)
    if f < 0:
        return None
    return [f, round(float(x["onset"]), 4), round(float(x["offset"]), 4), 2, round(float(x["bout_on"]), 4),
            round(float(x["bout_off"]), 4), int(c), float(x.get("dayi", 0))]


def _syllable_review(cfg, tall: pd.DataFrame, t: pd.DataFrame, meta: dict, mean, fidx: dict, sdays: list,
                     days: list) -> tuple[str, dict, str]:
    """Two boxes above the syllable map, (html, data for the page, the drift plot's html):
    *Suggested merges* (types that sound alike and sit in the same places in the song, from
    `syllables.merge_suggestions`) and, once there are corrections, *Since your last correction*
    (the days after the latest one you labelled: how their syllables were typed, new types, islands
    of the map without any of your labels, and how far each type has moved from your examples)."""
    from chirpwatcher import syllables as sy
    fidx = fidx or {}
    play, sel = {}, {}
    rng = np.random.default_rng(1)
    reps = sy.representatives(t)
    img = lambda c, h=40: (f'<img src="{sy.patch_png(mean[c], int(min(160, max(12, ms_of(c)))), h)}" alt="" '
                           f'title="average spectrogram of {html.escape(sy.type_name(c))}">'
                           if mean is not None and 0 <= c < len(mean) else "")
    med = t.groupby("type")["dur"].median()
    ms_of = lambda c: float(med.get(c, 0.05)) * 1000
    chip = lambda c: (f'<span style="color:{_type_colour(c)}">&#9632;</span> <b>{html.escape(sy.type_name(c))}</b>')

    def cds(rows, c):
        return [r for r in (_cd(t.iloc[i], fidx, c) for i in rows) if r]
    out = []
    # 1. suggested merges
    sugg = sy.merge_suggestions(tall, sy.neighbours(cfg))
    present = set(t["type"].unique())
    sugg = [r for r in sugg if r["a"] in present and r["b"] in present]
    if sy.neighbours(cfg) is None:
        body = ('<p class="note">Redo the syllables (GUI: Tools, <i>Redo syllables now</i>, or '
                '<code>chirpwatcher development --syllables</code>) to see suggestions.</p>')
    elif not sugg:
        body = '<p class="note">No two types both sound alike and sit in the same places in the song.</p>'
    else:
        trs = []
        for i, r in enumerate(sugg):
            a, b = r["a"], r["b"]
            small, big = (a, b) if r["na"] <= r["nb"] else (b, a)
            ra, rb = cds(reps.get(a, []), a), cds(reps.get(b, []), b)
            play[f"m{i}"] = [x for pair in zip(ra[:3], rb[:3]) for x in pair]
            trs.append(f"<tr><td>{img(a)}{chip(a)} <span class=n>({r['na']:,})</span></td>"
                       f"<td>{img(b)}{chip(b)} <span class=n>({r['nb']:,})</span></td>"
                       f'<td class="num">{100 * r["sound"]:.0f}%</td><td class="num">{100 * r["context"]:.0f}%</td>'
                       f'<td><button type="button" data-play="m{i}" title="their most typical renditions, in turn: '
                       f'{html.escape(sy.type_name(a))} {html.escape(sy.type_name(b))} ...">&#9654; in turn</button> '
                       f"<button type=\"button\" data-merge='{html.escape(json.dumps([sy.type_name(small), sy.type_name(big)]))}'>"
                       f"merge {html.escape(sy.type_name(small))} into {html.escape(sy.type_name(big))}</button></td></tr>")
        body = ('<p class="note">Over-splitting leaves a trace: the two halves of one syllable <b>sound alike</b> (share '
                'of one type&#39;s nearest syllables by sound that are of the other) and sit in <b>the same places in '
                'the song</b> (how alike what comes before and after them is; 100% = the same). Listen, then merge: '
                'the merge goes into <i>Correct the types</i> below, to be saved there.</p>'
                '<table><thead><tr><th>type</th><th>type</th><th>sound alike</th><th>same place</th><th></th></tr>'
                f"</thead><tbody>{''.join(trs)}</tbody></table>")
    n_s = f' <span class="n">({len(sugg)})</span>' if sugg else ""
    out.append(f'<details class="cwrev"{" open" if sugg else ""}><summary>Suggested merges{n_s}</summary>{body}'
               '<span class="rs"></span></details>')

    # 2. since your last correction (with corrections only)
    drift = ""
    if meta.get("names"):
        lab_days = sorted(tall.loc[tall["how"] == 1, "day"].unique())
        last_lab = lab_days[-1] if lab_days else None
        new_days = [d for d in sdays if last_lab is None or d > last_lab]
        scope = t[t["day"].isin(new_days)] if new_days else t
        hc = scope["how"].value_counts()
        when = (f"Your labels cover {len(lab_days)} day{'s' if len(lab_days) != 1 else ''} "
                f"(to {last_lab:%b %d}); " if last_lab else "")
        if new_days:
            lead = (f"{when}<b>{len(new_days)} new day{'s' if len(new_days) != 1 else ''}</b> since "
                    f"({new_days[0]:%b %d} &ndash; {new_days[-1]:%b %d}), {len(scope):,} syllables: ")
        else:
            lead = f"{when}no new days since, so this is about all {len(t):,} syllables: "
        parts = [f"{int(hc.get(2, 0)):,} typed from your labels"]
        if hc.get(5):
            parts.append(f"{int(hc.get(5, 0)):,} by following the song")
        parts += [f"{int(hc.get(3, 0)):,} unsure", f"{int(hc.get(4, 0)):,} far from your examples"]
        items = []
        # new types waiting for a name
        for c in sorted(c for c in present if c >= 0 and sy.type_name(c).startswith("new ")):
            rows = np.flatnonzero(t["type"].to_numpy() == c)
            key = f"t{c}"
            sel[key] = [[x[0], x[1]] for x in cds(rows, c)]
            play[key] = cds(rng.permutation(rows)[:6].tolist(), c)
            items.append(f"<tr><td>{img(c)}{chip(c)}</td><td class=num>{len(rows):,}</td>"
                         f"<td>{t.loc[t['type'] == c, 'day'].min():%b %d} &ndash; {t.loc[t['type'] == c, 'day'].max():%b %d}</td>"
                         "<td>a new type: far from all your examples, but grouped on the map. Name it, merge it or "
                         "mark it <i>not a syllable</i>.</td>"
                         f'<td><button type="button" data-play="{key}">&#9654; 6</button> <button type="button" '
                         f'data-sel="{key}" data-what="{html.escape(sy.type_name(c))}">select on the map</button></td></tr>')
        # islands of the map with none of your labels
        lab_cl = set(tall.loc[tall["how"] == 1, "cluster"].unique())
        min_n = max(15, len(tall) // 100)
        isl = t[(t["cluster"] >= 0) & ~t["cluster"].isin(lab_cl)]
        for cl, g in sorted(isl.groupby("cluster"), key=lambda kv: -len(kv[1])):
            if len(g) < min_n:
                continue
            rows = [t.index.get_loc(i) for i in g.index]
            tc = g["type"].value_counts()
            mix = ", ".join(f"{html.escape(sy.type_name(int(c)))} {n:,}" for c, n in tc.head(3).items())
            key = f"i{int(cl)}"
            sel[key] = [[x[0], x[1]] for x in (_cd(t.iloc[r], fidx, int(t.iloc[r]["type"])) for r in rows) if x]
            play[key] = [x for x in (_cd(t.iloc[r], fidx, int(t.iloc[r]["type"])) for r in rng.permutation(rows)[:6]) if x]
            items.append(f"<tr><td>an island of the map</td><td class=num>{len(g):,}</td>"
                         f"<td>{g['day'].min():%b %d} &ndash; {g['day'].max():%b %d}</td>"
                         f"<td>none of your labels in it; typed now as {mix}. Check it is what they say.</td>"
                         f'<td><button type="button" data-play="{key}">&#9654; 6</button> <button type="button" '
                         f'data-sel="{key}" data-what="this island">select on the map</button></td></tr>')
        look = (('<p><b>To look at</b></p><table><thead><tr><th></th><th>syllables</th><th>days</th><th></th><th></th>'
                 f"</tr></thead><tbody>{''.join(items)}</tbody></table>") if items else
                '<p>Nothing new to look at: no new types, and every island of the map holds some of your labels.</p>')
        # drift: how far each type's syllables are from your examples, per day
        d = t[(t["type"] >= 0) & (t["how"] != 1) & t["refd"].notna()]
        moved = []
        if not d.empty:
            per = d.groupby(["type", "day"])["refd"].agg(["median", "size"]).reset_index()
            per = per[per["size"] >= 5]
            fig = go.Figure()
            for c, g in per.groupby("type"):
                if len(g) < 2:
                    continue
                g = g.sort_values("day")
                nm = sy.type_name(int(c))
                fig.add_scatter(x=_noon(g["day"]), y=g["median"], mode="lines+markers", name=nm,
                                line=dict(color=_type_colour(int(c)), width=1.5), marker=dict(size=5),
                                text=[f"{nm} {dd}: {v:.2f} ({n} syllables)" for dd, v, n in zip(g["day"], g["median"], g["size"])],
                                hovertemplate="%{text}<extra></extra>")
                lab = g[g["day"] <= last_lab] if last_lab else g.iloc[:0]
                if len(lab) and g["day"].iloc[-1] > (last_lab or g["day"].iloc[0]):
                    moved.append((float(g["median"].iloc[-1] - lab["median"].median()), int(c), float(g["median"].iloc[-1])))
            x0, x1 = _day_range(days)
            fig.add_hline(y=sy.NEAR, line=dict(color="#d1495b", dash="dash", width=1),
                          annotation_text="far", annotation_position="top left")
            if last_lab:
                fig.add_vline(x=_noon([last_lab])[0], line=dict(color="#888", dash="dot", width=1))
            fig.update_layout(height=340, title="Distance of each type from your examples (median per day)",
                              yaxis=dict(title="usual spacings", rangemode="tozero"),
                              xaxis={k: v for k, v in _day_axis(x0, x1, len(days)).items()},
                              legend=dict(font=dict(size=11)))
            drift = (_anchor("syl-drift", "Distance from your examples", 2) + _fig_html(fig)
                     + '<p class="note">For each type, how far its syllables (not those you labelled) are from your '
                       'nearest example, in units of the usual spacing between your examples of that type: up to 1 is '
                       'as close as your examples are to each other, 2 (dashed) is where &ldquo;far&rdquo; starts. A '
                       'type that rises over the days is changing as the song develops; following the song (types '
                       'typed surely become extra examples) keeps it typed, but it is worth a listen and, now and then, '
                       'a new round of corrections. Dotted: the last day you labelled.</p>')
        mv = sorted([m for m in moved if m[0] > 0.25], reverse=True)[:5]
        mtxt = ("<p><b>Moved most</b> since your labels (distance from your examples, in usual spacings): "
                + ", ".join(f"{chip(c)} +{dv:.1f} (now {now:.1f})" for dv, c, now in mv)
                + ' &middot; <a href="#syl-drift">see the plot</a></p>') if mv else ""
        open_ = " open" if (new_days or items) else ""
        out.append(f'<details class="cwrev"{open_}><summary>Since your last correction '
                   f'<span class="n">({len(items)} to look at)</span></summary><p>{lead}{", ".join(parts)}.</p>{look}'
                   f'{mtxt}<span class="rs"></span></details>')
    return "".join(out), {"play": play, "sel": sel}, drift


GRAPH_CSS = """
.cwgraph .gctl { display:flex; flex-wrap:wrap; gap:6px 16px; align-items:center; font-size:12px; color:var(--muted);
                 padding:4px 6px 6px; }
.cwgraph .gctl input[type=range] { width:140px; vertical-align:middle; }
.cwgraph .gctl output { display:inline-block; min-width:3.2em; color:var(--fg); font-weight:600; }
.cwgraph svg { display:block; width:100%; height:auto; touch-action:none; user-select:none; }
.cwgraph .nd { cursor:grab; }
.cwgraph .nd text { font:600 12px system-ui, sans-serif; fill:#fff; pointer-events:none; }
.cwgraph .nd.term text { fill:var(--fg); font-weight:500; }
.cwgraph .el { font:10px system-ui, sans-serif; fill:var(--muted); pointer-events:none; }
.cwgraph svg.hl .ed:not(.on), .cwgraph svg.hl .el:not(.on) { opacity:.07; }
.cwgraph svg.hl .nd:not(.on) { opacity:.35; }
.cwgraph { position:relative; }
.cwgraph .gsnd { border-top:1px solid var(--line); padding-top:6px; }
.cwgraph .gsnd button { font-size:12px; cursor:pointer; }
.cwgraph .gsnd input[data-g=seq] { font:12px ui-monospace, monospace; width:16em; }
.cwgraph [data-g=ss] { color:var(--fg); }
.cwgraph .gchips { display:flex; flex-wrap:wrap; gap:2px; padding:0 6px 4px; }
.cwgraph .gchips span { font:600 11px/1.2 system-ui, sans-serif; color:#fff; border-radius:3px; padding:1px 4px; opacity:.8; }
.cwgraph .gchips span.on { outline:2px solid #1e88e5; outline-offset:1px; opacity:1; }
.cwgraph .gtip { position:absolute; display:none; z-index:5; pointer-events:none; background:var(--card); max-width:280px;
                 border:1px solid var(--line); border-radius:6px; padding:4px 6px; font-size:11px; color:var(--muted);
                 box-shadow:0 4px 14px rgba(0,0,0,.25); }
.cwgraph .gtip img { display:block; height:56px; background:var(--spec-bg); margin-bottom:3px; }
"""

# The transition graph: nodes = syllable types (size = how common), arrows = transitions (width and
# colour strength = the chosen probability). Edges below the cut-offs are hidden; nodes can be dragged.
GRAPH_JS = r"""
window.cwGraph = function (el, D) {
  const svg = el.querySelector('svg'), q = s => el.querySelector(s), NS = 'http://www.w3.org/2000/svg';
  const W = 960, H = 560, M = 46, K = D.k;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const base = {};
  for (const lay of Object.keys(D.layouts)) base[lay] = D.layouts[lay].map(([x, y]) => [M + x * (W - 2 * M), M + y * (H - 2 * M)]);
  let lay = 'flow', pos = base.flow.map(p => p.slice()), hl = -1, shownEdges = [], play = null, rad = () => 10;
  const st = () => ({dir: q('[data-g=dir]').value, cut: q('[data-g=cut]').value, p: +q('[data-g=p]').value,
                     n: +q('[data-g=n]').value, day: +q('[data-g=day]').value, lab: q('[data-g=lab]').checked});
  // Otsu's threshold: the cut that best splits the values into a weak and a strong group
  const otsu = v => {
    if (v.length < 3) return 0;
    const B = 64, h = new Array(B).fill(0); v.forEach(x => h[Math.min(B - 1, Math.floor(x * B))]++);
    let tot = 0; h.forEach((c, i) => tot += c * (i + .5) / B);
    let w0 = 0, s0 = 0, best = -1, cut = 0;
    for (let i = 0; i < B - 1; i++) {
      w0 += h[i]; s0 += h[i] * (i + .5) / B; const w1 = v.length - w0;
      if (!w0 || !w1) continue;
      const m0 = s0 / w0, m1 = (tot - s0) / w1, b = w0 * w1 * (m0 - m1) ** 2;
      if (b > best) { best = b; cut = (i + 1) / B; }
    }
    return cut;
  };
  const keep = {fix: 10, rel: 30, lift: 20};  // the slider's value in each mode
  const mk = (tag, at, parent) => { const e = document.createElementNS(NS, tag); for (const k in at) e.setAttribute(k, at[k]); (parent || svg).appendChild(e); return e; };
  const name = i => i === K ? 'start' : i === K + 1 ? 'end' : D.names[i];
  // an arrow from a to b: a curve bending to its right (so A->B and B->A do not overlap), or a loop
  function geom(a, b, w) {
    const [x1, y1] = pos[a], [x2, y2] = pos[b];
    if (a === b) {
      const r = rad(a);
      return {d: `M${x1 - r * .5},${y1 - r * .85} C${x1 - r * 1.6},${y1 - r * 3} ${x1 + r * 1.6},${y1 - r * 3} ${x1 + r * .5},${y1 - r * .85}`,
              ax: x1 + r * .5, ay: y1 - r * .85, ang: Math.atan2(r * 2.15, -r * 1.1), lx: x1, ly: y1 - r * 2.5};
    }
    const dx = x2 - x1, dy = y2 - y1, L = Math.hypot(dx, dy) || 1, bend = Math.min(60, .18 * L);
    const cx = (x1 + x2) / 2 - dy / L * bend, cy = (y1 + y2) / 2 + dx / L * bend;
    const tl = Math.hypot(x2 - cx, y2 - cy) || 1, rb = rad(b) + 2;
    const ax = x2 - (x2 - cx) / tl * rb, ay = y2 - (y2 - cy) / tl * rb, ang = Math.atan2(y2 - cy, x2 - cx);
    return {d: `M${x1},${y1} Q${cx},${cy} ${ax - Math.cos(ang) * (4 + w)},${ay - Math.sin(ang) * (4 + w)}`, ax, ay, ang,
            lx: .25 * x1 + .5 * cx + .25 * x2, ly: .25 * y1 + .5 * cy + .25 * y2};
  }
  function arrow(g, G, col, w, op) {
    mk('path', {d: G.d, fill: 'none', stroke: col, 'stroke-width': w, 'stroke-opacity': op, 'stroke-linecap': 'round'}, g);
    const h = 6 + 1.6 * w, s = .45, {ax, ay, ang} = G;
    mk('path', {d: `M${ax},${ay} L${ax - h * Math.cos(ang - s)},${ay - h * Math.sin(ang - s)} L${ax - h * Math.cos(ang + s)},${ay - h * Math.sin(ang + s)}Z`,
                fill: col, 'fill-opacity': Math.min(1, op + .1)}, g);
  }
  function draw() {
    const o = st(), C = D.mats[o.day];
    q('[data-g=no]').textContent = o.n;
    svg.innerHTML = ''; svg.classList.toggle('hl', hl >= 0);
    const rows = C.map(r => r.reduce((a, b) => a + b, 0)), cols = C[0].map((_, j) => C.reduce((a, r) => a + r[j], 0));
    const cnt = i => i === K ? rows[K] : i === K + 1 ? cols[K] : Math.max(rows[i], cols[i]);
    const nmax = Math.max(1, ...D.names.map((_, i) => cnt(i)));
    rad = i => i >= K ? 13 : (cnt(i) ? 9 + 15 * Math.sqrt(cnt(i) / nmax) : 6);
    const all = [], tot = rows.reduce((a, b) => a + b, 0) || 1;
    for (let i = 0; i <= K; i++) for (let j = 0; j <= K; j++) {
      const c = C[i][j]; if (!c || c < o.n) continue;
      const pn = c / rows[i], pp = c / cols[j], v = o.dir === 'prev' ? pp : pn;
      // lift: how many times more often than if the next (previous) syllable were picked by how common it is
      const lift = o.dir === 'prev' ? pp / (rows[i] / tot) : pn / (cols[j] / tot);
      all.push({a: i, b: j === K ? K + 1 : j, c, pn, pp, v, lift});
    }
    // each arrow's probability against the strongest from (P next) or into (P previous) the same syllable
    const grp = e => o.dir === 'prev' ? 'b' + e.b : 'a' + e.a, top = {};
    all.forEach(e => { top[grp(e)] = Math.max(top[grp(e)] || 0, e.v); });
    let edges, say;
    if (o.cut === 'auto') {
      const tau = otsu(all.map(e => e.v));
      edges = all.filter(e => e.v >= tau);
      say = `cut at ${Math.round(100 * tau)}%`;
    } else if (o.cut === 'rel') {
      edges = all.filter(e => 100 * e.v / top[grp(e)] + 1e-9 >= o.p);
      say = `${o.p}% of the strongest`;
    } else if (o.cut === 'lift') {
      edges = all.filter(e => e.lift + 1e-9 >= o.p / 10);
      say = `${(o.p / 10).toFixed(1)}× chance`;
    } else {
      edges = all.filter(e => 100 * e.v + 1e-9 >= o.p);
      say = `${o.p}%`;
    }
    q('[data-g=po]').textContent = say;
    q('[data-g=p]').disabled = o.cut === 'auto';
    edges.sort((x, y) => x.v - y.v);  // strongest on top
    shownEdges = edges;
    const shown = new Set(); edges.forEach(e => { shown.add(e.a); shown.add(e.b); });
    for (const e of edges) {
      const col = e.a === K ? '#8a9097' : D.colors[e.a], w = 1 + 7 * e.v, op = 0.25 + 0.7 * e.v;
      const on = hl >= 0 && (e.a === hl || e.b === hl) ? ' on' : '', g = mk('g', {class: 'ed' + on}), G = geom(e.a, e.b, w);
      arrow(g, G, col, w, op);
      mk('title', {}, g).textContent = `${name(e.a)} → ${name(e.b)}: ${e.c} times · ` +
        `${Math.round(100 * e.pn)}% of what follows ${name(e.a)} · ${Math.round(100 * e.pp)}% of what comes before ${name(e.b)}` +
        ` · ${e.lift.toFixed(1)}× chance`;
      if (o.lab && e.v >= .05) {
        const t = mk('text', {x: G.lx, y: G.ly, 'text-anchor': 'middle', 'dominant-baseline': 'middle', class: 'el' + on});
        t.textContent = Math.round(100 * e.v) + '%';
      }
    }
    // the step playing: its arrow in blue (shown or not)
    if (play && play.from >= 0 && play.i >= 0) arrow(mk('g', {class: 'ed on pl'}), geom(play.from, play.i, 3), '#1e88e5', 3, 1);
    for (let i = 0; i < K + 2; i++) {
      if (i < K && !cnt(i)) continue;
      const [x, y] = pos[i], r = rad(i), term = i >= K, on = hl === i || (play && play.i === i) ||
        (hl >= 0 && edges.some(e => (e.a === hl && e.b === i) || (e.b === hl && e.a === i)));
      const g = mk('g', {class: 'nd' + (term ? ' term' : '') + (on ? ' on' : ''), 'data-i': i});
      if (term) mk('rect', {x: x - 22, y: y - 11, width: 44, height: 22, rx: 11, fill: 'var(--card)', stroke: '#8a9097', 'stroke-width': 1.5}, g);
      else mk('circle', {cx: x, cy: y, r, fill: D.colors[i], stroke: shown.has(i) ? '#fff' : 'transparent', 'stroke-width': 1.5,
                         'fill-opacity': shown.has(i) ? 1 : .45}, g);
      if (play && play.i === i) mk('circle', {cx: x, cy: y, r: (term ? 16 : r) + 4, fill: 'none', stroke: '#1e88e5', 'stroke-width': 3}, g);
      const t = mk('text', {x, y: y + .5, 'text-anchor': 'middle', 'dominant-baseline': 'middle'}, g);
      t.textContent = name(i);
      if (term) mk('title', {}, g).textContent = `${name(i)} of a bout (${cnt(i)} bouts)`;
    }
    q('[data-g=info]').textContent = `${edges.length} of ${C.flat().filter(Boolean).length} transitions shown`;
    overlay();
  }

  // ---- the main transitions on the syllable map (a checkbox above the map): arrows between the
  // middles of the types' islands, the same arrows the graph shows
  const mcb = document.getElementById('cwmapgraph');
  const mapGd = () => { const a = document.getElementById('syl-map'), f = a && a.nextElementSibling; return f && f.querySelector('.js-plotly-plot'); };
  let drawn = '';
  function overlay(force) {
    const gd = mapGd();
    if (!gd || !window.Plotly || !gd.layout) return;
    const on = mcb && mcb.checked, P = D.cen;
    const es = on ? shownEdges.filter(e => e.a < K && e.b < K && P[e.a] && P[e.b]) : [];
    const sig = es.map(e => `${e.a}-${e.b}-${e.v.toFixed(3)}`).join();
    if (sig === drawn && !force) return;
    drawn = sig;
    const sh = (gd.layout.shapes || []).filter(z => z.name !== 'cwgr');
    if (es.length) {
      const xs = P.filter(Boolean).map(p => p[0]), ys = P.filter(Boolean).map(p => p[1]);
      const u = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 1e-6) / 100;
      const S = (path, line, fill) => Object.assign({type: 'path', name: 'cwgr', xref: 'x', yref: 'y', layer: 'above', path, line},
                                                    fill ? {fillcolor: fill} : {});
      for (const e of es) {
        const w = 1.2 + 5 * e.v, col = D.colors[e.a], [x1, y1] = P[e.a], [x2, y2] = P[e.b];
        let d, tx, ty, ang;
        if (e.a === e.b) {  // repeated: a loop above the island's middle
          const r = 3 * u;
          tx = x1 + r * .5; ty = y1 + r * .6; ang = Math.atan2(-2.4, -1.3);
          d = `M${x1 - r * .5},${y1 + r * .6} C${x1 - r * 1.8},${y1 + r * 3} ${x1 + r * 1.8},${y1 + r * 3} `;
        } else {
          const dx = x2 - x1, dy = y2 - y1, L = Math.hypot(dx, dy) || 1, bend = .15 * L;
          const cx = (x1 + x2) / 2 + dy / L * bend, cy = (y1 + y2) / 2 - dx / L * bend, tl = Math.hypot(x2 - cx, y2 - cy) || 1;
          tx = x2 - (x2 - cx) / tl * 2.5 * u; ty = y2 - (y2 - cy) / tl * 2.5 * u; ang = Math.atan2(y2 - cy, x2 - cx);
          d = `M${x1},${y1} Q${cx},${cy} `;
        }
        const h = (2.2 + 2.5 * e.v) * u, s = .45, ex = tx - Math.cos(ang) * h * .7, ey = ty - Math.sin(ang) * h * .7;
        d += `${ex},${ey}`;
        sh.push(S(d, {color: 'rgba(255,255,255,.7)', width: w + 2.5}), S(d, {color: col, width: w}));
        sh.push(S(`M${tx},${ty} L${tx - h * Math.cos(ang - s)},${ty - h * Math.sin(ang - s)} L${tx - h * Math.cos(ang + s)},${ty - h * Math.sin(ang + s)}Z`,
                  {color: 'rgba(255,255,255,.85)', width: 1}, col));
      }
      const used = new Set(); es.forEach(e => { used.add(e.a); used.add(e.b); });
      used.forEach(i => sh.push({type: 'circle', name: 'cwgr', xref: 'x', yref: 'y', layer: 'above', xsizemode: 'pixel', ysizemode: 'pixel',
        xanchor: P[i][0], yanchor: P[i][1], x0: -9, x1: 9, y0: -9, y1: 9, fillcolor: D.colors[i], line: {color: '#fff', width: 1.5},
        label: {text: D.names[i], font: {color: '#fff', size: 10}, textposition: 'middle center'}}));
    }
    Plotly.relayout(gd, {shapes: sh});
  }
  if (mcb) mcb.addEventListener('change', () => overlay(true));

  // ---- hearing the syllables: a node's typical rendition (pointing shows it, clicking plays it),
  // and sequences of them: typed, built by clicking, or generated by a walk along the arrows
  const S = () => window.cwSpec, tip = q('.gtip'), ss = q('[data-g=ss]'), seqIn = q('[data-g=seq]'), chips = q('[data-g=chips]');
  const status = t => { ss.textContent = t; };
  const repOf = i => { const r = D.reps[i] || []; return !r.length ? null : q('[data-g=ren]').value === 'vary' ? r[Math.floor(Math.random() * r.length)] : r[0]; };
  function tipOn(i, ev) {
    if (i < 0 || i >= K) { tipOff(); return; }
    const sp = S();
    status(`syllable ${D.names[i]}: ${D.n[i]} times · click: hear it` + (q('[data-g=cmp]').checked ? ' and add it to the sequence' : '') +
           ' · double-click: open it in its bout');
    if (sp && sp.on() && D.reps[i] && D.reps[i].length) { tip.style.display = 'none'; sp.show(D.reps[i][0]); return; }
    tip.innerHTML = (D.img[i] ? `<img src="${D.img[i]}" alt="">` : '') + `<div>${D.names[i]}: average spectrogram. ` +
      'Tick &ldquo;Show spectrograms&rdquo; at the top of the page to see and hear a real one.</div>';
    tip.style.display = 'block'; tipMove(ev);
  }
  function tipMove(ev) {
    if (tip.style.display !== 'block' || !ev) return;
    const r = el.getBoundingClientRect();
    tip.style.left = Math.min(r.width - tip.offsetWidth - 4, ev.clientX - r.left + 16) + 'px';
    tip.style.top = (ev.clientY - r.top + 16) + 'px';
  }
  function tipOff() { tip.style.display = 'none'; const sp = S(); if (sp) sp.hide(); }
  const idx = {}; D.names.forEach((n, i) => { idx[n] = i; });
  const names = D.names.slice().sort((a, b) => b.length - a.length);
  function parse(s) {
    const out = [], bad = [];
    for (const tok of s.toUpperCase().split(/[\s,;>\u2192-]+/).filter(Boolean)) {
      if (idx[tok] !== undefined) { out.push(idx[tok]); continue; }
      let r = tok;
      while (r) {
        const n = names.find(m => r.startsWith(m));
        if (!n) { bad.push(r[0]); r = r.slice(1); continue; }
        out.push(idx[n]); r = r.slice(n.length);
      }
    }
    return {out, bad};
  }
  let seq = [];
  function setSeq(s, write) {
    seq = s;
    if (write) seqIn.value = s.map(i => D.names[i]).join(' ');
    chips.innerHTML = s.map((i, k) => `<span data-k="${k}" style="background:${D.colors[i]}">${D.names[i]}</span>`).join('');
  }
  seqIn.addEventListener('input', () => { const p = parse(seqIn.value); setSeq(p.out, false); status(p.bad.length ? 'not a type: ' + p.bad.join(' ') : ''); });
  const chip = k => chips.querySelectorAll('span').forEach(c => c.classList.toggle('on', +c.dataset.k === k));
  const gapOf = (a, b) => {
    const m = q('[data-g=tim]').value;
    if (m !== 'nat') return +m;
    const g = a >= 0 && b >= 0 && D.gaps[a] ? D.gaps[a][b] : null;
    return g === null || g === undefined ? D.gap0 : g;
  };
  // the recordings are read once; a clip is just the syllable
  const clips = new Map();
  const clipOf = cd => { const key = cd.slice(0, 3).join(','); if (!clips.has(key)) clips.set(key, S().clip(cd).catch(e => { clips.delete(key); throw e; })); return clips.get(key); };
  let srcs = [], timers = [], ptok = 0;
  const pbtn = q('[data-g=play]');
  const playing = v => { pbtn.innerHTML = v ? '&#9632; stop' : '&#9654; play the sequence'; pbtn.dataset.on = v ? '1' : ''; };
  function stopPlay() {
    ptok++;
    srcs.forEach(s => { try { s.stop(); } catch (e) {} }); srcs = [];
    timers.forEach(clearTimeout); timers = [];
    if (play) { play = null; draw(); }
    chip(-1); playing(false);
  }
  async function playSeq(list, fromStart, oneOff) {
    stopPlay();
    const sp = S();
    if (!sp || !sp.on()) { status('Tick \u201cShow spectrograms\u201d at the top of the page to hear the syllables.'); return; }
    if (!list.length) { status('No sequence yet: type one, click syllables with \u201cclicks add\u201d on, or \u2684 generate one.'); return; }
    const t = ++ptok;
    if (!oneOff) playing(true);
    const cds = list.map(repOf), got = [];
    for (let k = 0; k < cds.length; k++) {
      if (cds.length > 1) status(`reading the recordings: ${k + 1} of ${cds.length}\u2026`);
      try { got.push(cds[k] ? await clipOf(cds[k]) : null); } catch (e) { status(e.message); got.push(null); }
      if (t !== ptok) return;
    }
    const ctx = sp.ctx();
    if (ctx.state === 'suspended') await ctx.resume();
    if (t !== ptok) return;
    const spd = +q('[data-g=spd]').value;
    let at = ctx.currentTime + 0.08;
    const t0 = at;
    list.forEach((i, k) => {
      if (k > 0) at += gapOf(list[k - 1], i) / spd;
      const when = at, c = got[k];
      if (c) {
        const b = ctx.createBuffer(1, c.x.length, c.sr); b.copyToChannel(c.x, 0);
        const s = ctx.createBufferSource(); s.buffer = b; s.playbackRate.value = spd; s.connect(ctx.destination);
        s.start(when); srcs.push(s); at += c.x.length / c.sr / spd;
      } else at += 0.1;
      timers.push(setTimeout(() => {
        if (t !== ptok) return;
        play = {i, from: k ? list[k - 1] : (fromStart ? K : -1)}; draw(); if (!oneOff) chip(k);
      }, Math.max(0, (when - ctx.currentTime) * 1000)));
    });
    if (fromStart) timers.push(setTimeout(() => { if (t === ptok) { play = {i: K + 1, from: list[list.length - 1]}; draw(); } }, (at - ctx.currentTime) * 1000 + 60));
    timers.push(setTimeout(() => { if (t === ptok) { play = null; draw(); chip(-1); playing(false); } }, (at - ctx.currentTime) * 1000 + 450));
    if (!oneOff) status(`${list.length} syllable${list.length === 1 ? '' : 's'}, ${(at - t0).toFixed(1)} s`);
  }
  // a song from the graph: from start, each next syllable drawn by how often it follows the last one
  // (only along the arrows shown, unless chosen otherwise or there are none; ending is always allowed,
  // as often as the bird ends there), until end or as long as the bird's longest bouts
  function generate() {
    const C = D.mats[st().day], only = q('[data-g=fol]').value === 'shown', out = [];
    let cur = K;
    for (let n = 0; n < D.maxlen; n++) {
      let opts = [];
      const add = test => { for (let j = 0; j <= K; j++) { const c = C[cur][j], b = j === K ? K + 1 : j; if (c && test(b)) opts.push([b, c]); } };
      if (only) add(b => b === K + 1 || shownEdges.some(e => e.a === cur && e.b === b));
      if (!opts.length) add(() => true);
      if (!opts.length) break;
      let r = Math.random() * opts.reduce((a, x) => a + x[1], 0), nx = opts[opts.length - 1][0];
      for (const [b, c] of opts) { r -= c; if (r <= 0) { nx = b; break; } }
      if (nx === K + 1) break;
      out.push(nx); cur = nx;
    }
    return out;
  }
  pbtn.addEventListener('click', () => { if (pbtn.dataset.on) stopPlay(); else playSeq(seq, false); });
  q('[data-g=gen]').addEventListener('click', () => { const s = generate(); setSeq(s, true); playSeq(s, true); });
  q('[data-g=clr]').addEventListener('click', () => { stopPlay(); setSeq([], true); status(''); });
  q('[data-g=bk]').addEventListener('click', () => { setSeq(seq.slice(0, -1), true); });
  playing(false);

  // ---- pointer: drag a node; point at one to see only its arrows (and its syllable); click to hear it
  let drag = -1, moved = false, down = null, lastClick = {i: -1, t: 0};
  const at = ev => { const r = svg.getBoundingClientRect(); return [(ev.clientX - r.left) * W / r.width, (ev.clientY - r.top) * H / r.height]; };
  svg.addEventListener('pointerdown', ev => {
    const g = ev.target.closest('.nd'); if (!g) return;
    drag = +g.dataset.i; moved = false; down = [ev.clientX, ev.clientY]; svg.setPointerCapture(ev.pointerId); ev.preventDefault();
  });
  svg.addEventListener('pointermove', ev => {
    if (drag >= 0) {
      if (!moved && Math.hypot(ev.clientX - down[0], ev.clientY - down[1]) < 4) return;
      if (!moved) tipOff();
      pos[drag] = at(ev); moved = true; draw(); return;
    }
    const g = ev.target.closest && ev.target.closest('.nd'), i = g ? +g.dataset.i : -1;
    if (i !== hl) { hl = i; draw(); tipOn(i, ev); } else tipMove(ev);
  });
  svg.addEventListener('pointerup', () => {
    const i = drag; drag = -1;
    if (i < 0 || i >= K || moved) return;
    const now = performance.now();
    if (lastClick.i === i && now - lastClick.t < 350) {  // double-click: its player, with its bout
      lastClick = {i: -1, t: 0}; const sp = S(), r = D.reps[i] || [];
      if (sp && sp.on() && r.length) { stopPlay(); tipOff(); sp.open(r[0]); }
      return;
    }
    lastClick = {i, t: now};
    if (q('[data-g=cmp]').checked) setSeq(seq.concat([i]), true);
    playSeq([i], false, true);
  });
  svg.addEventListener('pointerleave', () => { if (drag < 0 && hl >= 0) { hl = -1; draw(); } tipOff(); });
  let mode = 'fix';
  q('[data-g=p]').addEventListener('input', e => { keep[mode] = +e.target.value; });
  q('[data-g=cut]').addEventListener('input', e => { mode = e.target.value; if (keep[mode] !== undefined) q('[data-g=p]').value = keep[mode]; });
  el.querySelectorAll('.gcut [data-g]').forEach(c => c.addEventListener('input', draw));
  q('[data-g=lay]').addEventListener('change', e => { lay = e.target.value; pos = base[lay].map(p => p.slice()); draw(); });
  q('[data-g=reset]').addEventListener('click', () => { pos = base[lay].map(p => p.slice()); draw(); });
  draw();
};
"""


SYNTAX_NOTE = ("The order of the syllable types within each bout, looked at both ways. <b>Next syllable</b>: for "
               "each syllable (row), how often each type comes next (column); <i>end</i> = last of a bout. "
               "<b>Previous syllable</b>: for each syllable (row), how often each type came just before it; "
               "<i>start</i> = first of a bout. The two differ where the song branches (one syllable, several "
               "ways on: a spread-out row on the left) or where branches meet (one syllable reached from "
               "several: a spread-out row on the right). Types are ordered by where they usually come in the "
               "bout, so a fixed song shows as a diagonal; the slider shows one day at a time. <b>Entropy</b>: "
               "bits of uncertainty about the next (solid) or previous (dotted) syllable (0 = always the same "
               "order; it falls as the song crystallises). <b>Consistency</b>: share of transitions that are "
               "each syllable&#39;s usual one. <b>Change</b>: how differently the syllables are followed "
               "(or preceded) than the day before (grey), and than in the last {n} days (purple) "
               "(Jensen-Shannon divergence of each syllable&#39;s distribution, weighted by how common it "
               "is; 0 = the same, 1 = nothing in common).")


def _type_label(c: int) -> str:
    from chirpwatcher import syllables as sy
    return f'<b style="color:{_type_colour(c)}">{sy.type_name(c)}</b>'


def _syntax_graph(t: pd.DataFrame, total: np.ndarray, per: dict, sdays: list, order: list, k: int,
                  fidx: dict | None = None, mean: np.ndarray | None = None) -> str:
    """The transition matrix as a directed graph, drawn in the page (GRAPH_JS) with cut-offs for
    weak or rare transitions, a day picker and two layouts: song flow, or each type at its place
    on the syllable map."""
    from chirpwatcher import syllables as sy
    flow = sy.graph_layout(total, order)
    u = t[t["type"] >= 0]
    cen = u.groupby("type")[["x", "y"]].median().reindex(range(k))
    xy = cen.to_numpy(dtype=float)
    lo, hi = np.nanmin(xy, axis=0), np.nanmax(xy, axis=0)
    xy = (xy - lo) / np.maximum(hi - lo, 1e-9)
    xy = np.nan_to_num(xy, nan=0.5)
    xy[:, 0] = 0.08 + 0.84 * xy[:, 0]
    xy[:, 1] = 1 - xy[:, 1]  # map y points up, the page's down
    for _ in range(200):  # types that sit close on the map: nudged apart just enough to read
        d = xy[:, None, :] - xy[None, :, :]
        dist = np.linalg.norm(d, axis=2) + np.eye(k)
        push = np.clip(0.075 - dist, 0, None) / dist / 2
        if not push.any():
            break
        xy = np.clip(xy + (push[..., None] * d).sum(axis=1), 0.05, 0.95)
    umap = np.vstack([xy, [[0.0, 0.5], [1.0, 0.5]]])
    mats = [total.astype(int).tolist()] + [per[d].astype(int).tolist() for d in sdays]
    # to hear them: each type's most typical syllables (as the map's dots: file, on, off, 2, bout on, off,
    # type, day), the usual silence between two types, and each type's average spectrogram
    fidx = fidx or {}
    reps = []
    rp = sy.representatives(t)
    for c in range(k):
        rows = []
        for r in rp.get(c, []):
            x = t.iloc[r]
            f = fidx.get(x["path"], -1)
            if f >= 0:
                rows.append([f, round(float(x["onset"]), 4), round(float(x["offset"]), 4), 2, round(float(x["bout_on"]), 4),
                             round(float(x["bout_off"]), 4), c, float(x.get("dayi", 0))])
        reps.append(rows)
    G, gap0 = sy.transition_gaps(t, k)
    lens = t.groupby("bout").size()
    maxlen = int(max(10, np.percentile(lens, 95))) if len(lens) else 40  # a generated song: no longer than this
    gaps = [[None if np.isnan(v) else round(float(v), 4) for v in row] for row in G]
    nn = u["type"].value_counts()
    img = []
    for c in range(k):
        ms = float(u.loc[u["type"] == c, "dur"].median() * 1000) if c in nn.index else 50.0
        img.append(sy.patch_png(mean[c], int(min(240, max(14, ms))), 56) if mean is not None and c < len(mean) else "")
    cen_raw = [None if np.isnan(a).any() else [round(float(a[0]), 4), round(float(a[1]), 4)] for a in cen.to_numpy(dtype=float)]
    data = {"k": k, "names": [sy.type_name(c) for c in range(k)], "colors": [_type_colour(c) for c in range(k)],
            "mats": mats, "layouts": {"flow": np.round(flow, 4).tolist(), "map": np.round(umap, 4).tolist()},
            "n": [int(nn.get(c, 0)) for c in range(k)], "reps": reps, "gaps": gaps, "gap0": round(gap0, 4),
            "img": img, "cen": cen_raw, "maxlen": maxlen}
    days = '<option value="0">all days</option>' + "".join(
        f'<option value="{i + 1}">{d:%b %d}</option>' for i, d in enumerate(sdays))
    gid = "cwgraph"
    top = int(max(5, min(200, np.percentile(total[total > 0], 90)))) if (total > 0).any() else 50
    ctl = ('<div class="gctl gcut">'
           '<label>arrows show <select data-g="dir"><option value="next">P(next): share of what follows</option>'
           '<option value="prev">P(previous): share of what comes before</option></select></label>'
           '<label>hide arrows <select data-g="cut">'
           '<option value="fix">below a probability</option>'
           '<option value="auto">automatically (split of the probabilities)</option>'
           '<option value="rel">below a share of the syllable&#39;s strongest</option>'
           '<option value="lift">not above chance</option></select></label>'
           '<label><input type="range" data-g="p" min="0" max="100" step="1" value="10"> '
           '<output data-g="po">10%</output></label>'
           f'<label>or seen fewer than <input type="range" data-g="n" min="1" max="{top}" step="1" value="3"> '
           '<output data-g="no">3</output> times</label>'
           f'<label>day <select data-g="day">{days}</select></label>'
           '<label>layout <select data-g="lay"><option value="flow">song flow</option>'
           '<option value="map">as on the syllable map</option></select></label>'
           '<label><input type="checkbox" data-g="lab" checked> labels</label>'
           '<button type="button" data-g="reset">reset positions</button>'
           '<span data-g="info"></span></div>')
    snd = ('<div class="gctl gsnd"><b>Hear it</b>'
           '<button type="button" data-g="gen" title="a walk through the graph from start to end, each next syllable '
           'drawn by how often it follows the last one">&#9860; generate a song</button>'
           '<label>along <select data-g="fol"><option value="shown">the arrows shown</option>'
           '<option value="all">all transitions</option></select></label>'
           '<input type="text" data-g="seq" placeholder="or type a sequence, e.g. A B C D" spellcheck="false">'
           '<button type="button" data-g="play"></button>'
           '<button type="button" data-g="bk" title="remove the last syllable">&#9003;</button>'
           '<button type="button" data-g="clr">clear</button>'
           '<label title="clicking a syllable in the graph adds it to the end of the sequence">'
           '<input type="checkbox" data-g="cmp"> clicks add to it</label>'
           '<label>silences <select data-g="tim"><option value="nat">the bird&#39;s usual</option>'
           '<option value="0.03">30 ms</option><option value="0.1">0.1 s</option><option value="0.3">0.3 s</option>'
           '</select></label>'
           '<label>renditions <select data-g="ren"><option value="typ">the most typical</option>'
           '<option value="vary">varied (one of 8 typical)</option></select></label>'
           '<label>speed <select data-g="spd"><option value="1">1&times;</option><option value="0.5">&frac12;&times;</option>'
           '<option value="0.25">&frac14;&times;</option></select></label>'
           '<span data-g="ss"></span></div><div class="gchips" data-g="chips"></div><div class="gtip"></div>')
    note = ('<p class="note">The transitions as a directed graph: a circle per syllable type (size = how '
            'common), an arrow per transition, as wide and strong as its probability. <i>P(next)</i> weighs '
            'each arrow by the share of what follows its syllable (the left matrix), <i>P(previous)</i> by '
            'the share of what comes before the syllable it points to (the right matrix). Raise the cut-offs '
            'to keep only the main paths: <i>below a probability</i> is a fixed cut; <i>automatically</i> '
            'splits the probabilities of all the arrows into a weak and a strong group (Otsu&#39;s '
            'threshold) and keeps the strong; <i>a share of the syllable&#39;s strongest</i> compares each '
            'arrow with the strongest from (or into) the same syllable, so every syllable keeps its main '
            'path; <i>not above chance</i> keeps arrows more common than if the next (previous) syllable '
            'were picked only by how common it is (slider: how many times more). Point at a syllable to see just its arrows; drag to move it. '
            '<i>Song flow</i> places the syllables left to right in song order (by where each usually first '
            'appears in a bout, tidied so that few transitions go backwards; also the order of the letters and '
            'of the matrices), from start to end, and '
            'up or down so that linked syllables sit close; <i>as on the '
            'syllable map</i> places each type where its syllables are on the map above (tick <i>show the main '
            'transitions</i> above the map to draw these arrows on the map itself). <b>Hear it</b> (with '
            '&ldquo;Show spectrograms&rdquo; on): point at a syllable to see its most typical rendition (the one '
            'nearest the middle of its island on the map, of about the usual length), click it to hear it, '
            'double-click to open it in its bout. <i>Generate a song</i> walks from start to end, drawing each '
            'next syllable by how often it follows the last (along the arrows shown, so raising the cut-offs '
            'gives a more stereotyped song), and plays it with each pair&#39;s usual silence between them; or '
            'type a sequence (or click syllables with <i>clicks add to it</i>) and play it. A generated song can '
            'always end where the bird ends (as often as it does), and stops at the length of the bird&#39;s '
            'longest bouts. The step playing is '
            'drawn in blue.</p>')
    return (f'<div class="fig cwgraph" id="{gid}"><style>{GRAPH_CSS}</style>{ctl}{snd}<svg></svg></div>{note}'
            f"<script>{GRAPH_JS}</script>"
            f"<script>cwGraph(document.getElementById('{gid}'), {json.dumps(data)});</script>")


def _syntax_section(t: pd.DataFrame, sdays: list, days: list, cfg, shift: int, events=(), fidx=None,
                    mean=None) -> str:
    """Syllable order: transition matrix (all days, or one day by slider), entropy, consistency and
    change of the syntax over the days, and the most common sequences."""
    from chirpwatcher import syllables as sy
    ntd = int(cfg["development"]["target_days"])
    st, per = sy.day_syntax(t, ntd)
    if st.empty or not (t["type"] >= 0).any():
        return ""
    k = int(t["type"].max()) + 1
    present = set(int(c) for c in t["type"].unique())
    order = [c for c in range(k) if c in present]  # the letters are in song order already (sy.song_letters)
    ri, ci = [k] + order, order + [k]
    rlab = ["start"] + [sy.type_name(c) for c in order]
    clab = [sy.type_name(c) for c in order] + ["end"]

    pri, pci = order, [k] + order  # previous: rows = syllable, columns = what came before
    plab_r = [sy.type_name(c) for c in order]
    plab_c = ["start"] + [sy.type_name(c) for c in order]

    def mat(c, rr, cc):
        sub = c[np.ix_(rr, cc)]
        n = sub.sum(axis=1, keepdims=True)
        pct = np.where(n > 0, 100 * sub / np.maximum(n, 1), np.nan)
        lab = [["" if not (v >= 5) else f"{v:.0f}" for v in row] for row in pct]
        cnt = np.column_stack([sub.ravel(), np.repeat(n.ravel(), sub.shape[1])]).reshape(sub.shape + (2,))
        return np.round(pct, 1), lab, cnt

    def both(c):
        z1, l1, c1 = mat(c, ri, ci)
        z2, l2, c2 = mat(c.T, pri, pci)
        return {"z": [z1, z2], "text": [l1, l2], "customdata": [c1, c2]}
    total = sum(per.values())
    a0 = both(total)
    h = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                      subplot_titles=("Next syllable: what follows each syllable",
                                      "Previous syllable: what comes before each syllable"))
    for i, (xl, yl, hv) in enumerate([(clab, rlab, "%{y} → %{x}: %{z:.0f}% of what follows %{y} "),
                                      (plab_c, plab_r, "%{x} → %{y}: %{z:.0f}% of what comes before %{y} ")]):
        h.add_trace(go.Heatmap(z=a0["z"][i], x=xl, y=yl, text=a0["text"][i], texttemplate="%{text}",
                               customdata=a0["customdata"][i], coloraxis="coloraxis", xgap=1, ygap=1,
                               hovertemplate=hv + "(%{customdata[0]} of %{customdata[1]})<extra></extra>"),
                    row=1, col=i + 1)
    steps = [dict(method="restyle", label="all days", args=[a0])]
    for d in sdays:
        steps.append(dict(method="restyle", label=f"{d:%b %d}", args=[both(per[d])]))
    side = max(420, 26 * len(rlab) + 180)
    h.update_layout(height=side, width=None,
                    coloraxis=dict(colorscale=[[0, "rgba(209,73,91,0)"], [1, "rgba(209,73,91,1)"]],  # rare = faint
                                   cmin=0, cmax=100, colorbar=dict(title="%", thickness=12)),
                    sliders=[dict(active=0, steps=steps, pad=dict(t=30), currentvalue=dict(prefix="Transitions: "),
                                  len=1.0)] if len(sdays) > 1 else [],
                    margin=dict(t=90))
    h.update_xaxes(side="top", type="category", tickangle=0)
    h.update_yaxes(title="syllable", autorange="reversed", type="category")
    h.update_annotations(yshift=28)

    graph = _syntax_graph(t, total, per, sdays, order, k, fidx, mean)

    x = _noon(st["day"])
    f = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                      subplot_titles=("Entropy (lower = more fixed order)", "Consistency (usual transitions)",
                                      f"Change of syntax (grey: from the day before; purple: from the last {ntd} days)"))
    hov = [f"{r.day}: next syllable: entropy {r.entropy:.2f} bits, consistency {100 * r.consistency:.0f}% · "
           f"previous syllable: entropy {r.entropy_prev:.2f} bits, consistency {100 * r.consistency_prev:.0f}% · "
           f"linearity {r.linearity:.2f} · {r.bouts} bouts, {r.syllables_per_bout:.1f} syllables per bout"
           for r in st.itertuples()]
    for g, suf, dash, sym in (("next syllable", "", "solid", "circle"), ("previous syllable", "_prev", "dot", "diamond")):
        kw = dict(mode="lines+markers", legendgroup=g, marker=dict(symbol=sym, size=6))
        f.add_scatter(x=x, y=st["entropy" + suf], line=dict(color=SONG_C, width=2, dash=dash), name=g,
                      text=hov, hovertemplate="%{text}<extra></extra>", row=1, col=1, **kw)
        f.add_scatter(x=x, y=100 * st["consistency" + suf], line=dict(color="#4f8fc0", width=2, dash=dash),
                      showlegend=False, text=hov, hovertemplate="%{text}<extra></extra>", row=2, col=1, **kw)
        f.add_scatter(x=x, y=st["change" + suf], line=dict(color="#8a9097", width=2, dash=dash), showlegend=False,
                      hovertemplate=f"%{{x|%b %d}}: %{{y:.3f}} from the day before ({g})<extra></extra>",
                      row=3, col=1, **kw)
        f.add_scatter(x=x, y=st["from_last" + suf], line=dict(color=EVENT_C, width=2, dash=dash), showlegend=False,
                      hovertemplate=f"%{{x|%b %d}}: %{{y:.3f}} from the last days ({g})<extra></extra>",
                      row=3, col=1, **kw)
    x0, x1 = _day_range(days)
    ax = _day_axis(x0, x1, len(days))
    f.update_xaxes(**{kk: v for kk, v in ax.items() if kk != "title"})
    f.update_xaxes(title="day", row=3, col=1)
    f.update_yaxes(title_text="bits", rangemode="tozero", row=1, col=1)
    f.update_yaxes(title_text="%", range=[0, 100], row=2, col=1)
    f.update_yaxes(title_text="divergence", rangemode="tozero", row=3, col=1)
    f.update_layout(height=720, meta=dict(dayaxes=["xaxis", "xaxis2", "xaxis3"]),
                    legend=dict(orientation="h", y=-0.08, x=0))
    _add_events(f, events, shift)

    ts = sy.type_syntax(total)
    trows = []
    for r in ts.sort_values("type", key=lambda v: v.map({c: i for i, c in enumerate(order)})).itertuples():
        nm = "end" if r.next == k else (_type_label(r.next) if r.next >= 0 else "")
        pm = "start" if r.prev == k else (_type_label(r.prev) if r.prev >= 0 else "")
        dh = r.entropy_next - r.entropy_prev
        role = ("branch point" if dh >= 0.5 else "meeting point" if dh <= -0.5 else "") if np.isfinite(dh) else ""
        trows.append(f'<tr><td class="l">{_type_label(r.type)}</td><td>{r.n:,}</td>'
                     f'<td class="l">{pm} {100 * r.prev_share:.0f}%</td><td class="l">{nm} {100 * r.next_share:.0f}%</td>'
                     f"<td>{r.entropy_prev:.2f}</td><td>{r.entropy_next:.2f}</td><td class=\"l\">{role}</td></tr>")
    ttable = ('<div class="tbl"><table><thead><tr><th class="l">syllable</th><th>times</th>'
              '<th class="l">usual previous</th><th class="l">usual next</th><th>entropy of previous (bits)</th>'
              '<th>entropy of next (bits)</th><th class="l">role</th></tr></thead>'
              f"<tbody>{''.join(trows)}</tbody></table></div>"
              '<p class="note">All days together. <i>branch point</i>: what follows it is less certain than what '
              'comes before it (by half a bit or more), so the song goes on from it in more ways than it is '
              'reached; <i>meeting point</i>: the other way round, several paths lead into it.</p>') if trows else ""

    sq = sy.sequences(t)
    first, last = sdays[0], sdays[-1]
    n = 4
    allg = sy.ngrams(sq["seq"], n)
    tot = sum(allg.values())
    by_day = {d: sy.ngrams(sq.loc[sq["day"] == d, "seq"], n) for d in (first, last)}
    tot_d = {d: max(1, sum(v.values())) for d, v in by_day.items()}
    rows = [f'<tr><td class="l">{" ".join(_type_label(c) for c in w)}</td><td>{m:,}</td>'
            f"<td>{100 * m / max(1, tot):.1f}%</td><td>{100 * by_day[first][w] / tot_d[first]:.1f}%</td>"
            f"<td>{100 * by_day[last][w] / tot_d[last]:.1f}%</td></tr>" for w, m in allg.most_common(12)]
    table = ('<div class="tbl"><table><thead><tr><th class="l">most common runs of 4 syllables</th><th>times</th>'
             f"<th>share</th><th>share {first:%b %d}</th><th>share {last:%b %d}</th></tr></thead>"
             f"<tbody>{''.join(rows)}</tbody></table></div>") if rows else ""
    note = '<p class="note">' + SYNTAX_NOTE.format(n=ntd) + "</p>"
    return ('<h3 id="syntax" data-toc="Syntax" data-lv="1">Syntax (syllable order)</h3>' + note
            + _anchor("syn-matrix", "Transitions", 2) + _fig_html(h, top=60)
            + _anchor("syn-graph", "Transition graph", 2) + graph
            + (_anchor("syn-types", "Per syllable", 2) + ttable if ttable else "")
            + _anchor("syn-days", "Syntax over days", 2) + _fig_html(f)
            + (_anchor("syn-runs", "Common sequences", 2) + table if table else ""))


# ------------------------------------------------------------------ write --
STATE = ".reports_state.json"


def report_key(cfg) -> str:
    """The settings the report pages depend on: when they change, every page is rewritten."""
    return json.dumps({k: cfg[k] for k in ("song", "report", "development", "map")}
                      | {"window": cfg["perch"]["window_seconds"], "roots": cfg["watch"]["roots"]},
                      sort_keys=True, default=str)


def reports_state(cfg) -> dict:
    """When the bird's reports were last brought up to date (database time), by which version and
    with which settings; {} if never (or unreadable)."""
    try:
        s = json.loads((cfg.output_dir / "reports" / STATE).read_text(encoding="utf-8"))
        return s if isinstance(s, dict) and s.get("since") else {}
    except (OSError, ValueError):
        return {}


def mark_reports(cfg, since: str):
    """Remember that every result up to `since` (database time) is in the reports."""
    from chirpwatcher import __version__
    p = cfg.output_dir / "reports" / STATE
    try:
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"since": since, "version": __version__, "key": report_key(cfg)}),
                       encoding="utf-8")
        tmp.replace(p)
    except OSError:
        pass


def write_reports(cfg, store, only_days: set | None = None, overview: bool = True) -> Path:
    out = cfg.output_dir / "reports"
    from chirpwatcher import guard
    guard.refuse(out, cfg, "write reports in")
    out.mkdir(parents=True, exist_ok=True)
    js = out / "plotly.min.js"
    if not js.exists():
        from plotly.offline import get_plotlyjs
        js.write_text(get_plotlyjs(), encoding="utf-8")
    for old in (out / "examples").glob("*.png"):  # bout-only images from before whole-file examples
        if "_file" not in old.stem:
            old.unlink(missing_ok=True)

    t0 = store.con.execute("SELECT datetime('now','localtime')").fetchone()[0]
    df = store.files_df()
    if df.empty:
        print("[report] no files in the database yet")
        return out
    from chirpwatcher import joins
    if joins.link(cfg, store):  # the settings changed since the bouts were linked: counts first
        df = store.files_df()
    shift = int(cfg["report"]["day_start_hour"])
    df = _prepare(df, shift)
    bouts = _prepare_bouts(store.bouts_df(joined=True), set(df.loc[df["status"] == "song", "path"]), shift)
    tags = ", ".join(sorted(t for t in df["t2_model"].dropna().unique())) or "none"
    days = sorted(df["day"].unique())
    ref = day_ref(cfg, df)
    for day in days:
        if only_days is not None and day not in only_days:
            continue
        page = daily_page(df[df["day"] == day], bouts[bouts["day"] == day], day, days, cfg, tags, out, ref)
        (out / f"{day}.html").write_text(page, encoding="utf-8")
    if overview or not (out / "index.html").exists():
        from chirpwatcher import locate
        locate.check(cfg, store)  # recordings whose folder moved: found where they are now
        m = _sound_map(cfg, store)
        bm = _bout_map(cfg, store)
        paths = (_overview_paths(df, bouts) | (set(m["path"]) if m is not None else set())
                 | (set(bm["path"]) if bm is not None else set()))
        if cfg["development"].get("enabled"):
            _update_syllables(cfg, store, bouts)
            paths |= _syllable_paths(cfg)
        fidx = write_recordings(out, sorted(paths), cfg["watch"]["roots"])
        (out / "map.html").unlink(missing_ok=True)  # the map was a page of its own before 0.4.1
        try:
            from chirpwatcher.exports import write_tables
            write_tables(cfg, df, bouts, out / "data")
        except Exception as err:  # tables must not cost the reports
            print(f"[export] tables not written: {type(err).__name__}: {err}")
        dev = (development_section(cfg, store, days, shift, parse_events(cfg), fidx)
               if cfg["development"].get("enabled") else "")
        (out / "index.html").write_text(overview_page(df, bouts, cfg, tags, out, ref, fidx, m=m, dev=dev, bm=bm),
                                        encoding="utf-8")
    if only_days is None:  # every page: all results up to the start are in
        mark_reports(cfg, t0)
    return out


def _update_syllables(cfg, store, bouts: pd.DataFrame):
    """Redo the syllable analysis when a new day of song came in (or the bouts grew by a quarter)."""
    from chirpwatcher import syllables as sy
    try:
        if sy.needs_build(cfg, store, bouts):
            sy.build(cfg, store, bouts=bouts)
    except Exception as err:  # an analysis problem must not cost the reports
        print(f"[syllables] not updated: {type(err).__name__}: {err}")


def _syllable_paths(cfg) -> set:
    """Recordings of the syllable sample (for hover spectrograms on the syllable map)."""
    from chirpwatcher import syllables as sy
    got = sy.load(cfg)
    return set(got[0]["path"]) if got is not None else set()


def _bout_map(cfg, store) -> pd.DataFrame | None:
    """The bout map, if one was built (it is built on request only: it needs Perch), or None."""
    from chirpwatcher import boutmap
    try:
        m = boutmap.load(cfg, store)
    except Exception as err:  # a map problem must not cost the reports
        print(f"[bout-map] not shown: {type(err).__name__}: {err}")
        return None
    return m if m is not None and len(m) else None


def _sound_map(cfg, store) -> pd.DataFrame | None:
    """The sound map (rebuilt first when the data has grown enough), or None."""
    if not cfg["map"].get("enabled", True):
        return None
    from chirpwatcher import embedmap
    try:
        if embedmap.needs_build(cfg, store):
            embedmap.build(cfg, store)
        m = embedmap.load(cfg, store)
    except Exception as err:  # a map problem must not cost the reports
        print(f"[map] not updated: {type(err).__name__}: {err}")
        return None
    return m if m is not None and len(m) else None
