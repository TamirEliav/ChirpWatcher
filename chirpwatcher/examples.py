"""Song examples for the reports: spectrogram images of chosen song bouts.

Images are cached in <reports>/examples/ (named after file and onset), so a
page rewrite only renders bouts it has not drawn before.
"""
from __future__ import annotations

import hashlib
import html
from pathlib import Path

import numpy as np
import pandas as pd

MAX_SECONDS = 60.0   # whole file when it is at most this long, else this much around the bout
PX_PER_S = 90
HEIGHT = 140
FMAX = 12000


def pick_examples(bouts: pd.DataFrame, k: int = 8) -> pd.DataFrame:
    """Up to k bouts spread over the day: the best-scoring bout of each time slice.
    Very short bouts are avoided when longer ones exist."""
    bouts = _one_file(bouts)
    if bouts.empty:
        return bouts
    b = bouts.sort_values("time").reset_index(drop=True)
    long_enough = b["dur"] >= min(1.0, float(b["dur"].median()))
    picks = []
    for part in np.array_split(np.arange(len(b)), min(k, len(b))):
        g = b.iloc[part]
        g2 = g[long_enough.iloc[part].to_numpy()]
        g = g2 if len(g2) else g
        picks.append(g["score"].astype(float).idxmax())
    return b.loc[picks]


def _one_file(bouts: pd.DataFrame) -> pd.DataFrame:
    """Bouts inside one recording (an example image shows one file; a bout running into the next
    recording is seen whole in the page's player)."""
    return bouts[bouts["n_files"] == 1] if "n_files" in bouts else bouts


def best_per_day(bouts: pd.DataFrame, n_days: int = 40) -> pd.DataFrame:
    """The best bout of each day (score, preferring bouts of at least 1 s), newest days first."""
    bouts = _one_file(bouts)
    if bouts.empty:
        return bouts
    b = bouts.assign(_ok=bouts["dur"] >= 1.0)
    b = b.sort_values(["day", "_ok", "score"], ascending=[False, False, False])
    return b.groupby("day", sort=False).head(1).head(n_days).drop(columns="_ok")


def _name(path: str, a: float) -> str:
    h = hashlib.sha1(path.encode()).hexdigest()[:8]
    return f"{Path(path).stem[:60]}_{h}_file{a:.0f}.png"


def _window(duration: float, onset: float, offset: float) -> tuple[float, float]:
    """The part of the file drawn: all of it, or MAX_SECONDS centred on the bout."""
    if duration <= MAX_SECONDS:
        return 0.0, duration
    a = min(max(0.0, (onset + offset) / 2 - MAX_SECONDS / 2), duration - MAX_SECONDS)
    a = float(np.floor(a))
    return a, min(duration, a + MAX_SECONDS)


def spectrogram_image(path: str, a: float, b: float, pps: int = PX_PER_S, height: int = HEIGHT):
    """Greyscale spectrogram (PIL image, 0-FMAX Hz) of [a, b] seconds of the file, `pps` pixels per second."""
    from PIL import Image
    from scipy.signal import spectrogram

    from chirpwatcher import audio

    info = audio.info(path)
    sr = info["samplerate"]
    a, b = max(0.0, a), min(float(info["duration"]), b)
    x, _ = audio.read(path, start=int(a * sr), stop=max(int(a * sr) + 1, int(b * sr)), always_2d=True, dtype="float32")
    x = x.mean(axis=1)
    hop = max(32, int(sr / pps / 2))  # two frames per pixel, resized below
    nper = 512 if sr <= 50000 else 1024
    if len(x) < nper:
        x = np.pad(x, (0, nper - len(x)))
    f, t, S = spectrogram(x, fs=sr, nperseg=nper, noverlap=max(0, nper - hop), mode="magnitude")
    S = 20 * np.log10(S[f <= min(FMAX, sr / 2)] + 1e-10)
    # Black = loudest, white = the recording's own noise floor (so faint noise stays white).
    hi = np.percentile(S, 99.7)
    lo = min(np.percentile(S, 65) + 3, hi - 20)
    img = np.clip((S - lo) / (hi - lo), 0, 1) ** 0.8
    grey = (255 * (1 - img[::-1])).astype(np.uint8)  # low frequencies at the bottom
    w = max(40, int(round((b - a) * pps)))
    return Image.fromarray(grey, "L").resize((w, height), Image.BILINEAR)


def render(path: str, a: float, b: float, out_png: Path):
    """Write a greyscale spectrogram PNG of [a, b] seconds of the file (PX_PER_S wide per second)."""
    if out_png.exists():
        return
    from chirpwatcher import guard
    guard.refuse(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_suffix(".tmp.png")
    spectrogram_image(path, a, b).save(tmp, optimize=True)
    tmp.replace(out_png)


def _href(path: str, reports_dir: Path) -> str:
    """Link to the recording relative to the reports folder (works from file:// and from a web server
    that serves both); absolute file:// URI when they are on different drives."""
    import os
    from urllib.parse import quote
    try:
        return quote(Path(os.path.relpath(path, reports_dir)).as_posix())
    except ValueError:
        return Path(path).as_uri()


def _ruler(a: float, b: float) -> str:
    """Seconds under the spectrogram: a tick every second, a label every 5 s (file time)."""
    labels = "".join(f'<span style="left:{(t - a) * PX_PER_S:.0f}px">{t:.0f}s</span>'
                     for t in np.arange(np.ceil(a / 5) * 5, b + 1e-9, 5))
    return f'<div class="exr" style="background-position:{-(a % 1) * PX_PER_S:.0f}px 0">{labels}</div>'


def bout_marks(bouts, chosen, a: float, b: float, pps: float) -> tuple[str, str]:
    """The song bouts of a spectrogram from a to b s (the same marks as the report player draws):
    over it, what is not a bout dimmed and each bout's edges as lines (solid for the chosen bout,
    dashed for the others); under it, a lane with a bar per bout, labelled. Returns (over, lane)."""
    bouts = sorted((float(on), float(off)) for on, off in bouts)
    x = lambda t: (t - a) * pps
    over, bars, t, n = [], [], a, len(bouts)
    for k, (on, off) in enumerate(bouts, 1):
        if off <= a or on >= b:
            continue
        if on > t:
            over.append(f'<div class="exdim" style="left:{x(t):.0f}px;width:{x(on) - x(t):.0f}px"></div>')
        t = max(t, off)
        me = chosen(on, off)
        cls = "" if me else " o"
        over += [f'<div class="exe{cls}" style="left:{x(e):.0f}px"></div>' for e in (on, off) if a <= e <= b]
        lo, hi = max(a, on), min(b, off)
        name = (f"bout {k} of {n}" if n > 1 else "song bout") + f" &middot; {off - on:.1f} s"
        bars.append(f'<div class="exbar{cls}" style="left:{x(lo):.0f}px;width:{max(3.0, x(hi) - x(lo)):.0f}px" '
                    f'title="song {name}: {on:.2f}&ndash;{off:.2f} s"><span>{name}</span></div>')
    if t < b:
        over.append(f'<div class="exdim" style="left:{x(t):.0f}px;width:{x(b) - x(t):.0f}px"></div>')
    return "".join(over), f'<div class="exlane">{"".join(bars)}</div>'


def gallery(bouts: pd.DataFrame, reports_dir: Path, caption=None, all_bouts: pd.DataFrame | None = None,
            file_index: dict | None = None) -> str:
    """One row per bout: spectrogram of its whole file with every bout of the file marked (this one
    solid, see bout_marks) and a player whose position is shown as a moving line; click to play from there.
    `all_bouts` holds the files' other bouts (default: only the given ones). `file_index` (path -> number
    in the page's recordings list) lets the page play a recording from a folder the user picked."""
    from chirpwatcher import audio
    by_file = {p: g.sort_values("onset") for p, g in (all_bouts if all_bouts is not None else bouts).groupby("path")}
    rows = []
    for r in bouts.itertuples():
        name = Path(r.path).name
        try:
            dur = audio.info(r.path)["duration"]
            a, b = _window(dur, float(r.onset), float(r.offset))
            png = _name(r.path, a)
            render(r.path, a, b, reports_dir / "examples" / png)
        except Exception as err:  # moved/unreadable file: skip the example, keep the page
            rows.append(f'<div class="ex"><div class="note">{html.escape(name)}: '
                        f"cannot draw ({html.escape(type(err).__name__)})</div></div>")
            continue
        from chirpwatcher import archives
        from chirpwatcher.locate import here
        href = _href(here(r.path), reports_dir)  # where it is now (its folder may have moved)
        # A recording inside an archive has no link of its own: the page reads it from the archive.
        link = (html.escape(name) if archives.split(here(r.path)) is not None
                else f'<a href="{href}">{html.escape(name)}</a>')
        head = caption(r) if caption else f"{r.time:%H:%M:%S}"   # caption() returns HTML
        w = int(round((b - a) * PX_PER_S))
        x0 = (float(r.onset) - a) * PX_PER_S
        fb = by_file.get(r.path)
        if fb is None or not len(fb):
            fb = pd.DataFrame({"onset": [float(r.onset)], "offset": [float(r.offset)]})
        k = int((fb["onset"] < float(r.onset) - 1e-6).sum()) + 1
        over, lane = bout_marks(list(zip(fb["onset"].astype(float), fb["offset"].astype(float))),
                                lambda on, off: abs(on - float(r.onset)) <= 1e-6, a, b, PX_PER_S)
        which = f"bout {k} of {len(fb)}" if len(fb) > 1 else "the only bout"
        rows.append(
            f'<div class="ex" data-a="{a:.3f}" data-on="{float(r.onset):.3f}" data-pps="{PX_PER_S}"'
            + (f' data-fi="{file_index[r.path]}"' if file_index and r.path in file_index else "") + '>'
            f'<div class="exh">{head} &middot; {which} in the file ({r.dur:.1f} s at {float(r.onset):.1f} s) &middot; '
            f'score {r.score:.2f} &middot; {link} ({dur:.0f} s)</div>'
            f'<div class="exs"><div class="exw" style="width:{w}px">'
            f'<img src="examples/{png}" width="{w}" height="{HEIGHT}" alt="song spectrogram" loading="lazy" '
            f'title="0-{FMAX // 1000} kHz; click to play from here, drag to play a part (space: again)">'
            f'{over}<div class="exp" style="left:{x0:.0f}px"></div>{lane}{_ruler(a, b)}</div></div>'
            f'<audio controls preload="none" src="{href}"></audio></div>')
    return '<div class="gallery">' + "".join(rows) + "</div>"


GALLERY_CSS = """
.gallery { display:flex; flex-direction:column; gap:10px; margin:10px 0; }
.ex { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:6px 8px; }
.exh { font-size:12px; color:var(--muted); margin-bottom:4px; }
.exh a { color:var(--muted); }
.exs { overflow-x:auto; overflow-y:hidden; border-radius:4px; }
.exw { position:relative; cursor:pointer; }
.exw img { display:block; background:#fff; }
.exdim { position:absolute; top:0; height:%dpx; background:rgba(96,106,118,.30); pointer-events:none; }
.exe { position:absolute; top:0; height:%dpx; width:0; margin-left:-1px; border-left:2px solid #c62839; pointer-events:none; }
.exe.o { margin-left:0; border-left:1px dashed rgba(198,40,57,.75); }
.exlane { position:relative; height:15px; margin-top:2px; }
.exbar, .exwin { position:absolute; top:0; height:14px; box-sizing:border-box; padding:0 4px; border-radius:2px;
                 font-size:10px; line-height:14px; white-space:nowrap; overflow:clip; }
.exbar span, .exwin span { position:sticky; left:2px; }  /* the label stays in view while the bar is */
.exbar { background:#c62839; color:#fff; font-weight:600; }
.exbar.o { background:rgba(217,72,91,.16); border:1px solid #d9485b; color:#d9485b; line-height:12px; font-weight:400; }
.exwin { background:#f2b33d; color:#2b2000; font-weight:600; }
.exj { position:absolute; top:0; bottom:16px; border-left:2px dashed rgba(60,60,60,.75); pointer-events:none; }
.exj span { position:absolute; top:3px; left:4px; font-size:10px; white-space:nowrap; color:#333;
            background:rgba(255,255,255,.85); padding:0 3px; border-radius:3px; }
.exp { position:absolute; top:0; height:%dpx; width:2px; margin-left:-1px; background:#1e88e5;
       box-shadow:0 0 3px #1e88e5; pointer-events:none; display:none; }
.ex.on .exp { display:block; }
.exw.drag { cursor:col-resize; }
.exsel { position:absolute; top:0; bottom:0; background:rgba(30,136,229,.16); pointer-events:none; display:none;
         border-left:1px solid #1e88e5; border-right:1px solid #1e88e5; }
.exr { position:relative; height:16px; font-size:10px; color:var(--muted);
       background-image:linear-gradient(to right, var(--muted) 1px, transparent 1px);
       background-size:%dpx 4px; background-repeat:repeat-x; }
.exr span { position:absolute; top:3px; transform:translateX(-50%%); }
.ex audio { height:30px; width:100%%; max-width:520px; margin-top:4px; }
""" % (HEIGHT, HEIGHT, HEIGHT, PX_PER_S)

# Playhead: a line that follows the audio; click the spectrogram to play from that point.
# The first play starts just before the bout. One example plays at a time.
# Drag over the spectrogram: that interval plays (and stays marked); space plays it again (or stops
# it while it plays). A plain click plays on from the point and drops the interval.
GALLERY_JS = r"""
window.cwInitEx = function (ex) {
  const au = ex.querySelector('audio'), sc = ex.querySelector('.exs'), wr = ex.querySelector('.exw'),
        ph = ex.querySelector('.exp'), a = +ex.dataset.a, on = +ex.dataset.on, pps = +ex.dataset.pps,
        pre = ex.dataset.pre !== undefined ? +ex.dataset.pre : 0.3;  // the first play starts this much early
  let started = false, raf = 0;
  sc.scrollLeft = Math.max(0, (on - a) * pps - 60);
  // A seek before the audio has loaded (preload="none"), or past what a server without range
  // requests has sent, is dropped: keep the target and re-apply it as data arrives (for 6 s).
  let target = null, tt = 0;
  const retry = () => {
    if (target !== null && Math.abs(au.currentTime - target) > 0.3 && au.readyState >= 1) au.currentTime = target;
  };
  const seek = t => {
    target = t; clearTimeout(tt); tt = setTimeout(() => { target = null; }, 6000);
    retry(); draw();
  };
  ['loadedmetadata', 'progress', 'canplay'].forEach(n => au.addEventListener(n, retry));
  const draw = () => {
    const x = (au.currentTime - a) * pps;
    ph.style.left = x + 'px';
    if (x < sc.scrollLeft + 20 || x > sc.scrollLeft + sc.clientWidth - 40) sc.scrollLeft = Math.max(0, x - 60);
    if (!au.paused) raf = requestAnimationFrame(draw);
  };
  au.addEventListener('play', () => {
    if (!started) { started = true; seek(Math.max(a, on - pre)); }
    document.querySelectorAll('.ex audio').forEach(o => { if (o !== au) o.pause(); });
    ex.classList.add('on'); cancelAnimationFrame(raf); raf = requestAnimationFrame(draw);
  });
  au.addEventListener('seeked', () => {
    if (target !== null && Math.abs(au.currentTime - target) <= 0.3) target = null;
    draw();
  });
  au.addEventListener('pause', () => cancelAnimationFrame(raf));
  // ---- an interval: [s, e] marked on the spectrogram; playing it stops at its end, back at its start
  let sel = null, stopAt = null, sTimer = 0, sRaf = 0, since = 0;
  const box = document.createElement('div'); box.className = 'exsel'; wr.appendChild(box);
  const mark = (s, e) => {
    box.style.left = ((s - a) * pps).toFixed(0) + 'px'; box.style.width = Math.max(1, (e - s) * pps).toFixed(0) + 'px';
    box.style.display = 'block';
  };
  const check = () => {  // every frame while visible, a timer aimed at the end (background tabs), timeupdate
    clearTimeout(sTimer); cancelAnimationFrame(sRaf);
    if (stopAt === null || au.paused) return;
    const left = stopAt - au.currentTime;
    if (left <= 0.004 && target === null) {
      au.pause(); stopAt = null;
      if (sel) { au.currentTime = sel[0]; seek(sel[0]); }
      return;
    }
    sTimer = setTimeout(check, Math.max(4, Math.min(250, 1000 * left / (au.playbackRate || 1) - 8)));
    sRaf = requestAnimationFrame(check);
  };
  ['playing', 'seeked', 'timeupdate', 'ratechange'].forEach(n => au.addEventListener(n, check));
  // paused by the user inside the interval: play then goes on freely
  au.addEventListener('pause', e => { if (stopAt !== null && e.timeStamp > since && au.currentTime < stopAt - 0.004) stopAt = null; });
  au.addEventListener('play', () => { window.cwActiveEx = ex; });
  const playFrom = t => {  // seek after play(): play() on an ended clip rewinds
    stopAt = null; started = true; ex.classList.add('on'); window.cwActiveEx = ex; au.play().catch(() => {}); seek(t);
  };
  const playSel = () => {
    if (!sel) return;
    ex.dispatchEvent(new Event('cwsel'));  // the page's own players drop their stops
    since = performance.now(); au.currentTime = sel[0]; playFrom(sel[0]); stopAt = sel[1]; check();
  };
  const toggleSel = () => {
    if (!sel) return false;
    if (stopAt !== null && !au.paused) { stopAt = null; au.pause(); au.currentTime = sel[0]; seek(sel[0]); }
    else playSel();
    return true;
  };
  const clearSel = () => { sel = null; box.style.display = 'none'; };
  const timeAt = x => {
    const r = wr.getBoundingClientRect(), end = isFinite(au.duration) && au.duration > 0 ? au.duration : Infinity;
    return Math.min(Math.max(a, a + (x - r.left) / pps), a + r.width / pps, end);
  };
  let down = null;
  wr.addEventListener('dragstart', e => e.preventDefault());
  wr.addEventListener('mousedown', e => {
    if (e.button !== 0) return;
    e.preventDefault();  // no text selection or image drag; let a focused player or button go, so space comes here
    if (document.activeElement && document.activeElement !== document.body) document.activeElement.blur();
    down = {x: e.clientX, t: timeAt(e.clientX), drag: false};
    const move = ev => {
      if (!down.drag && Math.abs(ev.clientX - down.x) < 4) return;
      down.drag = true; wr.classList.add('drag');
      const t = timeAt(ev.clientX);
      mark(Math.min(down.t, t), Math.max(down.t, t));
      const sr = ex.querySelector('.exs'), r = sr.getBoundingClientRect();  // scroll on past the edges
      if (ev.clientX > r.right - 20) sr.scrollLeft += 20; else if (ev.clientX < r.left + 20) sr.scrollLeft -= 20;
    };
    const up = ev => {
      window.removeEventListener('mousemove', move); window.removeEventListener('mouseup', up);
      wr.classList.remove('drag');
      if (!down.drag) { down = null; return; }  // a click: the click handlers play on from the point
      const t = timeAt(ev.clientX), s = Math.min(down.t, t), e2 = Math.max(down.t, t);
      down = null;
      // the click that follows this mouseup (wherever it lands) is not a click on the page
      const kill = c => { c.stopPropagation(); c.preventDefault(); };
      window.addEventListener('click', kill, {capture: true, once: true});
      setTimeout(() => window.removeEventListener('click', kill, true), 0);
      if (e2 - s < 0.02) { clearSel(); return; }
      sel = [s, e2]; mark(s, e2); playSel();
    };
    window.addEventListener('mousemove', move); window.addEventListener('mouseup', up);
  });
  wr.addEventListener('click', e => { clearSel(); playFrom(timeAt(e.clientX)); });
  ex.cwSeek = seek; ex.cwPlay = playFrom; ex.cwToggleSel = toggleSel; ex.cwHasSel = () => !!sel;
};
document.querySelectorAll('.gallery .ex[data-a]').forEach(window.cwInitEx);
// space: play the interval dragged on the spectrogram last used again (or stop it)
document.addEventListener('keydown', e => {
  if (e.key !== ' ' || e.defaultPrevented || e.ctrlKey || e.altKey || e.metaKey) return;
  const t = e.target;
  if (t && (/^(SELECT|INPUT|TEXTAREA|BUTTON|AUDIO)$/.test(t.tagName) || t.isContentEditable)) return;
  const ex = window.cwActiveEx, m = document.getElementById('cwmodal');
  if (m && m.style.display === 'flex' && ex && !m.contains(ex)) return;  // the pop-up player is in front
  if (ex && ex.isConnected && ex.offsetParent !== null && ex.cwToggleSel && ex.cwToggleSel()) e.preventDefault();
});
"""
