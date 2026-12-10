"""Recordings for the report pages: a small web server on this computer (127.0.0.1 only).

A report opened from disk may play a recording by its path but not read it, so on its own it can
draw no spectrogram until the user allows the recordings folder in the page. With this server
running, the page reads each recording from where it was analysed (folder or .7z/.zip archive),
with nothing to pick. ChirpWatcher's control panel starts it (it keeps running after the panel
closes, and exits after a day unused); `chirpwatcher serve` runs it by hand.

Only audio files and archives are served, and only to a page that shows the token kept in
<home>/serve.json (written into the reports' recordings.js): another web site cannot read them.
"""
from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

DEFAULT_PORT = 8790
IDLE_HOURS = 24.0
EXTS = {".wav", ".flac", ".mp3", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".aif", ".aiff", ".7z", ".zip"}
TYPES = {".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".ogg": "audio/ogg", ".oga": "audio/ogg",
         ".opus": "audio/ogg", ".m4a": "audio/mp4", ".aac": "audio/aac", ".aif": "audio/aiff", ".aiff": "audio/aiff",
         ".7z": "application/x-7z-compressed", ".zip": "application/zip"}
_lock = threading.Lock()


def home() -> Path:
    """Per-user ChirpWatcher folder (CHIRPWATCHER_HOME overrides it)."""
    return Path(os.environ.get("CHIRPWATCHER_HOME") or Path.home() / ".chirpwatcher")


def settings() -> dict:
    """{"port", "token"} from <home>/serve.json; created (random token) the first time."""
    p = home() / "serve.json"
    with _lock:
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(s.get("token"), str) and len(s["token"]) >= 16 and int(s.get("port", 0)) > 0:
                return {"port": int(s["port"]), "token": s["token"]}
        except (OSError, ValueError, TypeError):
            pass
        s = {"port": DEFAULT_PORT, "token": secrets.token_urlsafe(24)}
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(s, indent=1), encoding="utf-8")
        except OSError:
            pass
        return s


class _Handler(BaseHTTPRequestHandler):
    server_version = "ChirpWatcher"
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Expose-Headers", "Content-Range, Content-Length, Accept-Ranges")
        self.send_header("Vary", "Origin")

    def _plain(self, code: int, text: str):
        b = text.encode()
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(b)

    def do_OPTIONS(self):  # preflight (a Range header, or a page that is not on this computer's network)
        self.send_response(204)
        self._cors()
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD")
        self.send_header("Access-Control-Allow-Headers", "Range")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Access-Control-Max-Age", "86400")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        self.server.last_used = time.time()
        u = urlparse(self.path)
        if u.path == "/ping":
            return self._plain(200, json.dumps({"app": "chirpwatcher", "pid": os.getpid()}))
        if u.path != "/f":
            return self._plain(404, "not here")
        q = parse_qs(u.query)
        tok, p = (q.get("t") or [""])[0], (q.get("p") or [""])[0]
        if not hmac.compare_digest(tok.encode(), self.server.token.encode()):
            return self._plain(403, "wrong token")
        path = Path(p)
        if not p or not path.is_absolute() or path.suffix.lower() not in EXTS or ".." in path.parts:
            return self._plain(403, "not a recording")
        try:
            size = path.stat().st_size
            f = open(path, "rb")
        except OSError:
            return self._plain(404, "not found")
        with f:
            a, b, code = 0, size - 1, 200
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    a = int(m.group(1))
                    b = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
                else:  # the last n bytes
                    a = max(0, size - int(m.group(2)))
                if a >= size or a > b:
                    self.send_response(416)
                    self._cors()
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                code = 206
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", TYPES.get(path.suffix.lower(), "application/octet-stream"))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(b - a + 1))
            self.send_header("Cache-Control", "no-store")
            if code == 206:
                self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            f.seek(a)
            left = b - a + 1
            try:
                while left > 0:
                    chunk = f.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (ConnectionError, OSError):
                pass  # the page stopped reading (a seek, or closed)


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # a second server on the same port must fail, not share it


def serve(port: int | None = None, idle_hours: float = IDLE_HOURS, quiet: bool = False):
    """Run the server (blocks). Exits after `idle_hours` without a request (0: never)."""
    s = settings()
    port = int(port or s["port"])
    srv = _Server(("127.0.0.1", port), _Handler)
    srv.token, srv.last_used = s["token"], time.time()
    if idle_hours > 0:
        def idle():
            while True:
                time.sleep(60)
                if time.time() - srv.last_used > idle_hours * 3600:
                    srv.shutdown()
                    return
        threading.Thread(target=idle, daemon=True).start()
    if not quiet:
        print(f"[serve] recordings for the report pages on http://127.0.0.1:{port} (Ctrl+C stops)", flush=True)
    try:
        srv.serve_forever(poll_interval=1.0)
    finally:
        srv.server_close()


def running(port: int | None = None, timeout: float = 0.5) -> bool:
    """Is ChirpWatcher's recordings server answering on this computer?"""
    from urllib.request import urlopen
    port = int(port or settings()["port"])
    try:
        with urlopen(f"http://127.0.0.1:{port}/ping", timeout=timeout) as r:
            return json.loads(r.read().decode()).get("app") == "chirpwatcher"
    except Exception:
        return False


def ensure_running(python: str | None = None) -> bool:
    """Start the server in the background (it outlives the caller) unless it already runs."""
    if running():
        return True
    exe = Path(python or sys.executable)
    if exe.name.lower() == "pythonw.exe":
        exe = exe.with_name("python.exe")
    kw = {}
    if sys.platform == "win32":
        kw["creationflags"] = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                               | subprocess.CREATE_NO_WINDOW)
    else:
        kw["start_new_session"] = True
    try:
        safe = ["-P"] if sys.version_info >= (3, 11) else []  # a "chirpwatcher" folder here must not shadow us
        subprocess.Popen([str(exe), *safe, "-m", "chirpwatcher.recserve", "--quiet"], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True, **kw)
    except OSError:
        return False
    for _ in range(20):
        time.sleep(0.1)
        if running():
            return True
    return False


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(prog="python -m chirpwatcher.recserve", description=__doc__)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--idle-hours", type=float, default=IDLE_HOURS)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    try:
        serve(a.port, a.idle_hours, a.quiet)
    except OSError as e:  # the port is taken (another server already runs)
        if not a.quiet:
            print(f"[serve] cannot listen on the port: {e}", file=sys.stderr)
        sys.exit(1)
