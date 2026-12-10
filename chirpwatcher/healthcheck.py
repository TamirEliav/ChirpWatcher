"""The one healthchecks.io check, and the watchdog that pings it.

Everything ChirpWatcher says off the PC goes to ONE healthchecks.io check (or anything with the
same URL convention, self-hosted Healthchecks included). Where you are told -- e-mail, phone app,
ntfy, Slack, Teams, Telegram, SMS -- is set up there, as the check's integrations, not here.

Three verbs, and the state of the check is the sum of them (:class:`Check`):

``ok``    the bare ping URL: "alive, and nothing critical is standing". **Only the watchdog
          (:class:`Pinger`) sends it**, and only while the watcher is still publishing its status
          AND no critical alert stands. Not the test button, not the digest, not a clean stop.
``fail``  ``/fail``: the check goes down and healthchecks.io notifies. Sent the moment a critical
          alert starts, and again every ``alerts.refail_minutes`` while one stands.
``log``   ``/log``: an entry in the check's timeline; its state is left alone and nothing
          notifies. Every alert that is not critical, every "ok again", the digest, the test.

Why the watchdog exists: every alert needs ChirpWatcher to be running to be sent, so none of them
can report the failure that loses the most: the PC restarted by a forced update, switched off, or
the watcher crashed or frozen. So the judging is moved off the PC: if the pings stop for longer
than the grace period set *on healthchecks.io*, healthchecks.io tells you.

**Liveness is "the watcher is still publishing", not "a timer fired".** A pinger that pinged on its
own schedule would report a frozen watcher as healthy, which is worse than no watchdog: it would
be believed. When the watcher's status has not moved for ``alerts.stale_minutes`` the ping is
withheld, and the silence becomes a notification on the far side.

**One URL means one state.** While anything critical stands the check is down, and the watcher
dying in that window is invisible. So ``critical`` is kept for "go and look now" (see
``alerts.rules``), and what can be true for a whole day is ``log``.

The URL is the check's only credential: it is never printed, logged or written to status.json;
https only; no redirect is followed; only the status code of the answer is read.
"""
from __future__ import annotations

import os
import queue
import threading
import time
import urllib.error
import urllib.request

#: healthchecks.io keeps the first 100 kB of a ping body; this keeps a ping from becoming an upload.
BODY_LIMIT = 10_000
TIMEOUT = 10.0
SUFFIX_OK, SUFFIX_FAIL, SUFFIX_LOG = "", "/fail", "/log"
#: Consecutive failed posts before saying (locally) that the check cannot be reached.
FAILURES_BEFORE_ALERT = 3


def normalize_url(url) -> str:
    """Strip whitespace and invisible characters (a URL copied from a web page can carry them)."""
    return "".join(ch for ch in str(url or "") if ch.isprintable() or ch.isspace()).strip().rstrip("/")


def url_problem(url) -> str:
    """Why `url` cannot be pinged, in words; '' if it can."""
    u = normalize_url(url)
    if not u:
        return "no ping URL is set"
    if any(ch.isspace() for ch in u):
        return "the ping URL contains spaces"
    if not u.lower().startswith("https://"):
        return "the ping URL must start with https://" + (" (not http://)" if u.lower().startswith("http://") else "")
    if len(u) <= len("https://") + 3:
        return "the ping URL is incomplete"
    return ""


def resolve_url(alerts_cfg: dict) -> str:
    """The check's URL: the environment variable named by ``alerts.url_env`` wins over ``alerts.url``."""
    a = alerts_cfg or {}
    env = str(a.get("url_env") or "").strip()
    if env and os.environ.get(env):
        return normalize_url(os.environ[env])
    return normalize_url(a.get("url"))


def describe_failure(err: BaseException) -> str:
    """The exception's type, never its text: urllib puts the URL (the credential) into it."""
    if isinstance(err, urllib.error.HTTPError):
        return f"HTTP {err.code}"
    if isinstance(err, urllib.error.URLError):
        reason = getattr(err, "reason", None)
        return f"URLError ({type(reason).__name__})" if reason is not None else "URLError"
    return type(err).__name__


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect must not carry the body (or the request) to a host nobody configured."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect())


def post_text(url: str, body: str, timeout: float = TIMEOUT) -> int:
    """POST `body` as text; return the HTTP status code. Nothing else of the answer is read."""
    from chirpwatcher import __version__
    req = urllib.request.Request(url, data=body.encode("utf-8"), method="POST",
                                 headers={"Content-Type": "text/plain; charset=utf-8",
                                          "User-Agent": f"ChirpWatcher/{__version__}"})
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            return int(r.status)
    except urllib.error.HTTPError as err:  # 3xx (not followed), 4xx, 5xx
        return int(err.code)


class Check:
    """One healthchecks.io check, and the only thing that posts to it. Never raises."""

    def __init__(self, url: str | None, clock=time.time, post=None):
        self._url = normalize_url(url)
        self._clock = clock
        self._post = post or post_text
        self._lock = threading.Lock()
        self.stats = {"ok": 0, "fail": 0, "log": 0, "errors": 0}
        self.last_ok: bool | None = None       # did the last post of any kind arrive
        self.last_detail = ""
        self.last_at: float | None = None
        self.last_kind = ""
        self.last_fail_at: float | None = None  # the pinger spaces its repeated /fail off this
        self.last_ping_at: float | None = None
        self.consecutive_failures = 0
        self._q: queue.Queue | None = None

    @property
    def available(self) -> bool:
        return not url_problem(self._url)

    def ok(self, body: str) -> bool:
        """"All is well." Only the watchdog calls this."""
        return self._send(SUFFIX_OK, body)

    def fail(self, body: str) -> bool:
        return self._send(SUFFIX_FAIL, body)

    def log(self, body: str) -> bool:
        return self._send(SUFFIX_LOG, body)

    def send_later(self, kind: str, body: str) -> bool:
        """Queue a ``fail`` or ``log`` for a background thread, so the watcher never waits on the
        network. Returns whether it was queued (False: not configured, or the queue is full)."""
        if not self.available:
            return False
        with self._lock:
            if self._q is None:
                self._q = queue.Queue(maxsize=256)
                threading.Thread(target=self._drain, name="chirpwatcher-check", daemon=True).start()
        try:
            self._q.put_nowait((kind, body))
            return True
        except queue.Full:
            print("[alerts] the healthchecks queue is full; a message was dropped")
            return False

    def flush(self, timeout: float = 15.0):
        """Wait (bounded) until the queued posts are out. For a clean stop and the tests."""
        q = self._q
        if q is None:
            return
        t_end = time.monotonic() + timeout
        while q.unfinished_tasks and time.monotonic() < t_end:
            time.sleep(0.05)

    def _drain(self):
        while True:
            kind, body = self._q.get()
            try:
                (self.fail if kind == "fail" else self.log)(body)
            except Exception:  # never let a post stop the thread
                pass
            finally:
                self._q.task_done()

    def _send(self, suffix: str, body: str) -> bool:
        if not self.available:
            return False
        with self._lock:  # one post at a time: an alert and a ping can never interleave
            code, detail = None, "sent"
            try:
                code = self._post(self._url + suffix, (body or "")[:BODY_LIMIT])
            except Exception as err:
                detail = describe_failure(err)
            ok = code is not None and 200 <= code < 300
            if code is not None and not ok:
                detail = f"HTTP {code}"
            now = self._clock()
            kind = {SUFFIX_OK: "ok", SUFFIX_FAIL: "fail"}.get(suffix, "log")
            if ok:
                self.consecutive_failures = 0
                self.stats[kind] += 1
                if kind == "ok":
                    self.last_ping_at = now
            else:
                self.stats["errors"] += 1
                self.consecutive_failures += 1
                print(f"[alerts] healthchecks {kind} not delivered: {detail}")
            if kind == "fail":
                # Recorded even when it did not arrive: the repeats are spaced off it, and the check
                # goes down anyway, because the success ping is withheld while this stands.
                self.last_fail_at = now
            self.last_ok, self.last_detail, self.last_at, self.last_kind = ok, detail, now, kind
        return ok


class Pinger:
    """The watchdog thread: pings the check while the watcher is alive and nothing critical stands.

    `health()` -> (alive, summary, reasons): alive = the watcher is still publishing; summary = the
    ping body. `critical()` -> {condition: onset epoch}: the critical alerts standing now.
    `on_unreachable(text | None)` is told when posts keep failing (text) and when they work again.
    """

    def __init__(self, check: Check, health, critical, interval_sec: float = 300.0,
                 refail_sec: float = 3600.0, on_unreachable=None, clock=time.time):
        self.check = check
        self._health, self._critical = health, critical
        self.interval = max(5.0, float(interval_sec))
        self.refail = max(0.0, float(refail_sec))
        self._on_unreachable = on_unreachable
        self._clock = clock
        self._thread: threading.Thread | None = None
        self._stopping = threading.Event()
        self._wake = threading.Event()
        self._unreachable_said = False
        self.stats = {"ok": 0, "withheld": 0, "failed": 0, "quiet": 0}
        self.last = ""  # what the last tick did, in words (for status.json and the GUI)

    @property
    def available(self) -> bool:
        return self.check is not None and self.check.available

    def start(self) -> "Pinger":
        if self._thread is None and self.available:
            self._stopping.clear()
            self._thread = threading.Thread(target=self._run, name="chirpwatcher-watchdog", daemon=True)
            self._thread.start()
            self._wake.set()  # one tick now: a wrong URL is found at start, not after an interval
        return self

    def wake(self):
        """Tick now (a critical alert started or cleared): /fail at once, or the ping that brings the
        check back up. Only sets an event, so it is safe from any thread."""
        self._wake.set()

    def stop(self, farewell: str = ""):
        if self._thread is None:
            return
        self._stopping.set()
        self._wake.set()
        self._thread.join(timeout=TIMEOUT + 2)
        self._thread = None
        # A /log line, and only when the check is known reachable: a stop with the network down must
        # not wait for a timeout. The check still goes down after its grace: a stopped watcher is a
        # reason to look (pause the check on healthchecks.io for a planned stop).
        if farewell and self.check.last_ok:
            self.check.log(farewell)

    def _run(self):
        while not self._stopping.is_set():
            self._wake.wait(self.interval)
            self._wake.clear()
            if self._stopping.is_set():
                break
            try:
                self.tick()
            except Exception as err:  # the watchdog never takes the watcher down
                print(f"[alerts] watchdog tick failed: {type(err).__name__}")

    def tick(self):
        """One round: ping, re-fail, or stay silent."""
        try:
            alive, summary, reasons = self._health()
        except Exception as err:  # not knowing is not a reason to say "healthy"
            alive, summary, reasons = False, "", (f"the health verdict failed ({type(err).__name__})",)
        if not alive:
            self.stats["withheld"] += 1
            self.last = "withheld: " + "; ".join(reasons)
            print(f"[alerts] watchdog: ping withheld -- {'; '.join(reasons)}")
            return
        try:
            standing = dict(self._critical() or {})
        except Exception:
            standing = {"(the standing alerts could not be read)": None}
        if standing:
            names = ", ".join(sorted(standing))
            if not self._refail_due(standing):
                # Already down and told so recently; healthchecks.io notifies on a change of state,
                # so a repeat now would only fill the timeline.
                self.stats["quiet"] += 1
                self.last = f"down (critical: {names})"
                return
            self.stats["failed"] += 1
            self.last = f"down (critical: {names})"
            self.check.fail(f"STILL FAILING: {names}\n{summary}")
        else:
            self.stats["ok"] += 1
            self.check.ok(summary)
            self.last = "ok" if self.check.last_ok else f"ping not delivered ({self.check.last_detail})"
        self._note_reachability()

    def _refail_due(self, standing: dict) -> bool:
        last = self.check.last_fail_at
        if last is None:
            return True  # nothing has failed the check yet (the alert's own post was capped or lost)
        onsets = [t for t in standing.values() if t is not None]
        if onsets and max(onsets) > last:
            return True  # a new reason to be down
        return self._clock() - last >= self.refail

    def _note_reachability(self):
        if self._on_unreachable is None:
            return
        n = self.check.consecutive_failures
        if n == 0 and self._unreachable_said:
            self._unreachable_said = False
            self._on_unreachable(None)
        elif n >= FAILURES_BEFORE_ALERT and not self._unreachable_said:
            self._unreachable_said = True
            self._on_unreachable(
                f"cannot reach the healthchecks.io check ({n} posts in a row failed, last: "
                f"{self.check.last_detail}). Watching and analysis go on, but until this works nothing "
                f"reaches anybody, and no news from this PC means nothing.")
