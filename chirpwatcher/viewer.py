"""Report viewer: a small local web server for the HTML reports.

The reports are static pages; opened straight from disk they work as before. Served
by the viewer they can also show the spectrogram of any dot in the raster and song-score
plots (pointer over a dot) and play it (click), straight from the original recordings:

* nothing is written to disk: spectrograms are drawn on request and kept in memory
  only, and sound is streamed from the recording itself;
* recordings that moved are found again (see Locator), e.g. after the data folder was
  copied to another drive or the bird's recordings folder was changed;
* only recordings listed in a bird's database are served, and only to this computer
  (127.0.0.1, Host header checked).

Start it with ``chirpwatcher view`` (or the GUI's "Open reports" buttons).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

DEFAULT_PORT = 8780
HOVER_SECONDS = 12.0          # longest stretch drawn in the pointer pop-up
AUDIO_TYPES = {".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".ogg": "audio/ogg"}
STATIC_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                ".png": "image/png", ".css": "text/css; charset=utf-8", ".json": "application/json"}


def file_id(path: str) -> str:
    """Short stable id of a recording (its path as stored in the database); used in the reports."""
    return hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:10]


def _key(p) -> str:
    return os.path.normcase(os.path.normpath(str(p)))


class Locator:
    """Find a recording that is no longer where it was analysed.

    Tried in order: the stored path; folder moves learned from earlier finds and given
    with ``remaps`` (old prefix -> new prefix); then the path's tail (at least its last
    folder and the file name) under each ``bases`` folder: the bird's current recordings
    folder(s) and the folders above its output folder. So both "I changed the bird's
    recordings folder" and "the whole data folder (recordings and ChirpWatcher output
    together) moved" work without any setting.
    """

    def __init__(self, bases: list[Path], remaps: list[tuple[str, str]] | None = None):
        self.bases = []
        for b in bases:
            if b and _key(b) not in {_key(x) for x in self.bases}:
                self.bases.append(Path(b))
        self.moves: list[tuple[str, Path]] = [(_key(o), Path(n)) for o, n in (remaps or [])]
        self.lock = threading.Lock()

    def find(self, path: str) -> Path | None:
        p = Path(path)
        if p.is_file():
            return p
        k = _key(p)
        with self.lock:
            moves = list(self.moves)
        for old, new in moves:
            if k.startswith(old.rstrip("\\/") + os.sep):
                cand = new / k[len(old.rstrip("\\/")) + 1:]
                if cand.is_file():
                    return cand
        parts = p.parts
        for base in self.bases:
            for i in range(1, len(parts) - 1):  # longest tail first; keep >= 1 folder + the name
                cand = base.joinpath(*parts[i:])
                if cand.is_file():
                    with self.lock:
                        self.moves.insert(0, (_key(Path(*parts[:i])), base))
                    return cand
        return None


def _ancestors(p: Path, n: int = 4) -> list[Path]:
    out = []
    for a in list(p.resolve().parents)[:n]:
        out.append(a)
    return out


class Bird:
    def __init__(self, name: str, cfg, remaps):
        self.name = name
        self.cfg = cfg
        self.db = cfg.db_path
        roots = [Path(r) for r in cfg["watch"]["roots"]]
        self.locator = Locator(roots + _ancestors(cfg.output_dir), remaps)
        self.ids: dict[str, str] = {}
        self.lock = threading.Lock()

    def con(self):
        return sqlite3.connect(f"file:{Path(self.db).as_posix()}?mode=ro", uri=True, timeout=10)

    def path_of(self, fid: str) -> str | None:
        with self.lock:
            if fid not in self.ids:      # new files since the map was made: rebuild it
                with self.con() as c:
                    self.ids = {file_id(p): p for (p,) in c.execute("SELECT path FROM files")}
            return self.ids.get(fid)

    def info(self, fid: str) -> dict | None:
        from chirpwatcher.examples import MAX_SECONDS, _window
        path = self.path_of(fid)
        if path is None:
            return None
        with self.con() as c:
            row = c.execute("SELECT rec_time, duration, song_score_max, is_song, source FROM files WHERE path=?",
                            (path,)).fetchone()
            bouts = c.execute("SELECT onset, offset, score FROM bouts WHERE path=? ORDER BY onset",
                              (path,)).fetchall()
            best = c.execute("SELECT start FROM windows WHERE path=? AND score IS NOT NULL "
                             "ORDER BY score DESC LIMIT 1", (path,)).fetchone()
        real = self.locator.find(path)
        rec_time, dur, smax, is_song, source = row
        dur = float(dur or 0)
        if real is not None and not dur:
            import soundfile as sf
            dur = sf.info(str(real)).duration
        win_s = float(self.cfg["perch"]["window_seconds"])
        if bouts:
            on, off = max(bouts, key=lambda b: b[2] if b[2] is not None else -1)[:2]
        elif best:
            on, off = float(best[0]), min(dur, float(best[0]) + win_s)
        else:
            on, off = 0.0, min(dur, win_s)
        return {"id": fid, "name": Path(path).name, "path": path, "found": real is not None,
                "moved": real is not None and _key(real) != _key(path), "rec_time": rec_time,
                "duration": dur, "score": smax, "song": is_song, "source": source,
                "bouts": [[float(a), float(b), None if s is None else float(s)] for a, b, s in bouts],
                "focus": [float(on), float(off)], "window": list(_window(dur, float(on), float(off))),
                "max_seconds": MAX_SECONDS}


class _Cache:
    """Spectrogram PNGs in memory only (least recently used dropped)."""

    def __init__(self, max_bytes: int = 64 << 20):
        self.d: OrderedDict = OrderedDict()
        self.size = 0
        self.max = max_bytes
        self.lock = threading.Lock()

    def get(self, k):
        with self.lock:
            v = self.d.get(k)
            if v is not None:
                self.d.move_to_end(k)
            return v

    def put(self, k, v: bytes):
        with self.lock:
            self.d[k] = v
            self.size += len(v)
            while self.size > self.max and self.d:
                _, old = self.d.popitem(last=False)
                self.size -= len(old)


def _report_dirs(station) -> list[Path]:
    dirs = [Path(station.root_dir)]
    for b in station.select(include_disabled=True) if station.legacy is None else [None]:
        cfg = station.config_for(b) if b is not None else station.legacy
        dirs.append(cfg.output_dir / "reports")
    return [d.resolve() for d in dirs]


def serve_root(station) -> Path:
    """The folder the viewer serves: the deepest one holding the station page and every bird's reports."""
    try:
        return Path(os.path.commonpath([str(d) for d in _report_dirs(station)]))
    except ValueError:  # bird outputs on several drives: serve the station's drive only
        return Path(station.root_dir).resolve()


def page_url(base: str, station, page: Path) -> str:
    rel = Path(page).resolve().relative_to(serve_root(station)).as_posix()
    return base + "/" + "/".join(map(_quote, rel.split("/")))


class Viewer:
    def __init__(self, station, remaps: list[tuple[str, str]] | None = None):
        self.cache = _Cache()
        self.remaps = remaps
        self.load(station)

    def load(self, station):
        """(Re)read the station: birds, their recordings folders and report folders."""
        birds = {}
        for b in station.select(include_disabled=True) if station.legacy is None else [None]:
            cfg = station.config_for(b) if b is not None else station.legacy
            birds[cfg.bird or "_"] = Bird(cfg.bird or "_", cfg, self.remaps)
        self.station, self.birds = station, birds
        self.root = serve_root(station)
        self.allowed = _report_dirs(station)

    def static_file(self, url_path: str) -> Path | None:
        rel = unquote(url_path).lstrip("/")
        p = (self.root / rel).resolve()
        if p.is_dir():
            p = p / "index.html"
        # Only report pages and their images/scripts: the station page's own folder (not its
        # subfolders, which may hold the birds' databases) and every bird's reports folder.
        station_dir, report_dirs = self.allowed[0], self.allowed[1:]
        if p.suffix.lower() not in STATIC_TYPES:
            return None
        if not (p.parent == station_dir or any(a == p.parent or a in p.parents for a in report_dirs)):
            return None
        return p if p.is_file() else None

    def spectrogram(self, bird: Bird, fid: str, a: float, b: float, pps: int, height: int) -> bytes | None:
        from chirpwatcher.examples import spectrogram_image
        key = (bird.name, fid, round(a, 2), round(b, 2), pps, height)
        png = self.cache.get(key)
        if png is None:
            path = bird.path_of(fid)
            real = bird.locator.find(path) if path else None
            if real is None:
                return None
            buf = io.BytesIO()
            spectrogram_image(str(real), a, b, pps, height).save(buf, "PNG", optimize=False)
            png = buf.getvalue()
            self.cache.put(key, png)
        return png


def _quote(s: str) -> str:
    from urllib.parse import quote
    return quote(s)


class Handler(BaseHTTPRequestHandler):
    viewer: Viewer = None  # set by make_server
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        return host in ("127.0.0.1", "localhost", "::1")

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):  # noqa: C901
        if not self._host_ok():
            return self._send(403, b"forbidden", "text/plain")
        v = self.viewer
        u = urlparse(self.path)
        q = {k: x[0] for k, x in parse_qs(u.query).items()}
        try:
            if u.path == "/api/ping":
                return self._json({"viewer": "chirpwatcher", "station": str(v.station.path),
                                   "birds": sorted(v.birds)})
            if u.path.startswith("/api/"):
                bird = v.birds.get(q.get("bird", "_"))
                if bird is None:
                    return self._json({"error": "unknown bird"}, 404)
                fid = q.get("id", "")
                if u.path == "/api/file":
                    info = bird.info(fid)
                    return self._json(info if info else {"error": "not in this bird's database "
                                                                  "(rebuild the report?)"}, 200 if info else 404)
                if u.path == "/api/spec":
                    a, b = float(q.get("a", 0)), float(q.get("b", 0))
                    if not (b > a) or b - a > 600:
                        return self._json({"error": "bad range"}, 400)
                    png = v.spectrogram(bird, fid, a, b, int(q.get("pps", 90)), int(q.get("h", 140)))
                    if png is None:
                        return self._json({"error": "recording not found"}, 404)
                    return self._send(200, png, "image/png")
                if u.path == "/api/audio":
                    path = bird.path_of(fid)
                    real = bird.locator.find(path) if path else None
                    if real is None:
                        return self._json({"error": "recording not found"}, 404)
                    return self._file(real, AUDIO_TYPES.get(real.suffix.lower(), "application/octet-stream"))
                return self._json({"error": "unknown"}, 404)
            if u.path == "/":  # the station page (single-config: the overview)
                home = v.station.index_path if v.station.legacy is None else                     v.station.legacy.output_dir / "reports" / "index.html"
                self.send_response(302)
                self.send_header("Location", page_url("", v.station, home))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            p = v.static_file(u.path)
            if p is None:
                return self._send(404, b"not found", "text/plain")
            return self._file(p, STATIC_TYPES.get(p.suffix.lower(), "application/octet-stream"))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as err:  # keep serving; report the problem to the page
            try:
                self._json({"error": f"{type(err).__name__}: {err}"}, 500)
            except OSError:
                pass

    def _file(self, p: Path, ctype: str):
        """Send a file, honouring a byte Range (audio players need it to seek)."""
        size = p.stat().st_size
        a, b, code = 0, size - 1, 200
        rng = self.headers.get("Range", "")
        if rng.startswith("bytes="):
            s, _, e = rng[6:].split(",")[0].partition("-")
            if s:
                a, b = int(s), int(e) if e else size - 1
            elif e:
                a = max(0, size - int(e))
            b = min(b, size - 1)
            if a > b:
                return self._send(416, b"", ctype, {"Content-Range": f"bytes */{size}"})
            code = 206
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(b - a + 1))
        self.send_header("Cache-Control", "no-store")
        if code == 206:
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(p, "rb") as f:
            f.seek(a)
            left = b - a + 1
            while left > 0:
                chunk = f.read(min(1 << 16, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)


class _Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"  # on Windows it would let two servers share a port


def make_server(station, port: int = DEFAULT_PORT, remaps=None) -> tuple[ThreadingHTTPServer, Viewer]:
    viewer = Viewer(station, remaps)
    handler = type("H", (Handler,), {"viewer": viewer})
    srv = _Server(("127.0.0.1", port), handler)
    srv.daemon_threads = True
    return srv, viewer


def running_viewer(station_path, port: int = DEFAULT_PORT) -> bool:
    """True when a viewer for this station already answers on the port."""
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ping", timeout=0.5) as r:
            return _key(json.load(r).get("station", "")) == _key(station_path)
    except Exception:
        return False


def _listening(port: int) -> bool:
    import socket
    with socket.socket() as so:
        so.settimeout(0.3)
        return so.connect_ex(("127.0.0.1", port)) == 0


def start_background(station, port: int = DEFAULT_PORT, remaps=None) -> tuple[str, Viewer | None]:
    """Serve in a daemon thread (the GUI's way). Reuses a viewer of the same station that is
    already running; otherwise takes the first free port from `port` on. Returns (base URL, viewer)."""
    for p in range(port, port + 20):
        if running_viewer(station.path, p):
            return f"http://127.0.0.1:{p}", None
        if _listening(p):
            continue
        try:
            srv, viewer = make_server(station, p, remaps)
        except OSError:
            continue
        threading.Thread(target=srv.serve_forever, daemon=True, name="chirpwatcher-viewer").start()
        return f"http://127.0.0.1:{p}", viewer
    raise OSError(f"no free port in {port}-{port + 19}")


def parse_remaps(items: list[str] | None) -> list[tuple[str, str]]:
    out = []
    for it in items or []:
        old, sep, new = it.partition("=")
        if not sep or not old or not new:
            raise SystemExit(f"--remap needs OLD=NEW, got {it!r}")
        out.append((old, new))
    return out
