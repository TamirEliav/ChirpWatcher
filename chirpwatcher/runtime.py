"""Files the watcher shares with the GUI (or anything else).

In the station folder (output_root; for a single config, its output_dir):
status.json      what the watcher is doing right now (rewritten every few seconds)
watcher.lock     PID of the running watcher; one watcher per station
watch.stop       created by the GUI to ask the watcher to stop gracefully
chirpwatcher.log everything the CLI prints, with timestamps

In each bird's output folder:
busy.lock        PID + command of whoever is working on this bird's database right
                 now (the watcher for one batch, or a tool such as rescore). The
                 watcher skips a bird a tool holds; a tool waits for the watcher's batch.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
from pathlib import Path


def _w(output_dir: Path) -> Path:
    from chirpwatcher import guard
    return guard.refuse(output_dir, what="write status and lock files in")


def _paths(output_dir: Path) -> dict[str, Path]:
    return {
        "status": output_dir / "status.json",
        "lock": output_dir / "watcher.lock",
        "stop": output_dir / "watch.stop",
        "log": output_dir / "chirpwatcher.log",
        "busy": output_dir / "busy.lock",
    }


# ------------------------------------------------------------------ status --
class Status:
    """Atomic, throttled writer of status.json."""

    def __init__(self, output_dir: Path, min_interval: float = 1.0):
        self.path = _paths(_w(output_dir))["status"]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.min_interval = min_interval
        self.data: dict = {"pid": os.getpid(), "started": _now()}
        self._last = 0.0
        #: monotonic time of the last update() (written or not): the watchdog's "still publishing"
        self.touched = time.monotonic()

    def update(self, force: bool = False, **fields):
        self.touched = time.monotonic()
        self.data.update(fields)
        if not force and time.time() - self._last < self.min_interval:
            return
        self.data["updated"] = _now()
        tmp = self.path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(self.data, default=str, indent=1), encoding="utf-8")
            os.replace(tmp, self.path)
            self._last = time.time()
        except OSError:
            pass  # a reader holding the file open on Windows; try again next time


def read_status(output_dir: Path) -> dict:
    try:
        return json.loads(_paths(output_dir)["status"].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _now() -> str:
    return dt.datetime.now().isoformat(sep=" ", timespec="seconds")


# -------------------------------------------------------------------- lock --
def pid_alive(pid: int) -> bool:
    try:
        import psutil
        p = psutil.Process(pid)
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE and "python" in p.name().lower()
    except Exception:
        return False


def running_watcher(output_dir: Path) -> int | None:
    """PID of the watcher using this output folder, if one is alive."""
    lock = _paths(output_dir)["lock"]
    try:
        pid = int(lock.read_text().strip())
    except (OSError, ValueError):
        return None
    return pid if pid_alive(pid) else None


def acquire_lock(output_dir: Path):
    other = running_watcher(output_dir)
    if other and other != os.getpid():
        sys.exit(f"Another watcher (PID {other}) is already using {output_dir}.")
    _paths(_w(output_dir))["lock"].write_text(str(os.getpid()))
    clear_stop(output_dir)


def release_lock(output_dir: Path):
    lock = _paths(output_dir)["lock"]
    try:
        if lock.read_text().strip() == str(os.getpid()):
            lock.unlink()
    except OSError:
        pass


# ---------------------------------------------------------- per-bird lock --
def bird_holder(bird_dir: Path) -> tuple[int, str] | None:
    """(pid, what) of a live process holding this bird, if any."""
    try:
        pid_s, _, what = _paths(bird_dir)["busy"].read_text().partition(" ")
        pid = int(pid_s)
    except (OSError, ValueError):
        return None
    return (pid, what.strip()) if pid_alive(pid) else None


def try_hold_bird(bird_dir: Path, what: str) -> bool:
    """Take the bird's busy lock without waiting. Re-entrant for the same process."""
    p = _paths(_w(bird_dir))["busy"]
    p.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            h = bird_holder(bird_dir)
            if h is None:  # stale: its process is gone
                try:
                    p.unlink()
                except OSError:
                    pass
                continue
            return h[0] == os.getpid()
        with os.fdopen(fd, "w") as f:
            f.write(f"{os.getpid()} {what}")
        return True
    return False


def release_bird(bird_dir: Path):
    p = _paths(_w(bird_dir))["busy"]
    try:
        if p.read_text().split(" ")[0] == str(os.getpid()):
            p.unlink()
    except OSError:
        pass


class hold_bird:
    """``with hold_bird(dir, "rescore"):`` waits (printing why) until the bird is free."""

    def __init__(self, bird_dir: Path, what: str, poll: float = 2.0):
        self.dir, self.what, self.poll = bird_dir, what, poll
        self.mine = False

    def __enter__(self):
        said = False
        while True:
            h = bird_holder(self.dir)
            if h and h[0] == os.getpid():
                return self  # already ours (nested)
            if try_hold_bird(self.dir, self.what):
                self.mine = True
                return self
            h = bird_holder(self.dir)
            if h and not said:
                print(f"[lock] {self.dir.name} is busy ({h[1]}, PID {h[0]}); waiting for it to finish "
                      f"(the watcher pauses this bird once its current batch is done)...", flush=True)
                said = True
            time.sleep(self.poll)

    def __exit__(self, *exc):
        if self.mine:
            release_bird(self.dir)
        return False


# -------------------------------------------------------------------- stop --
def request_stop(output_dir: Path, reports: bool = True):
    """Ask the watcher to stop; `reports`: bring out-of-date reports up to date first."""
    _paths(_w(output_dir))["stop"].write_text(_now() + ("" if reports else " now"))


def stop_requested(output_dir: Path) -> bool:
    return _paths(output_dir)["stop"].exists()


def stop_wants_reports(output_dir: Path) -> bool:
    """Whether the stop request asks for reports first (yes unless it says 'now')."""
    try:
        return not _paths(output_dir)["stop"].read_text().strip().endswith(" now")
    except OSError:
        return True


def reports_behind(status: dict) -> dict[str, str]:
    """Birds of a watcher's status with files analysed after their reports were last written:
    name -> when it last analysed files."""
    out = {}
    for name, b in (status.get("birds") or {}).items():
        done, rep = b.get("last_processed"), b.get("last_report")
        if done and (not rep or str(done) > str(rep)):
            out[name] = str(done)
    return out


def clear_stop(output_dir: Path):
    try:
        _paths(output_dir)["stop"].unlink()
    except OSError:
        pass


# --------------------------------------------------------------------- log --
class _Tee:
    """Copy writes to a log file, prefixing each line with a timestamp."""

    def __init__(self, stream, logf):
        self.stream, self.logf, self._bol = stream, logf, True

    def write(self, s):
        if self.stream is not None:
            try:
                self.stream.write(s)
            except Exception:
                pass
        out = []
        for part in s.splitlines(keepends=True):
            if self._bol and part.strip():
                out.append(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} ")
            out.append(part)
            self._bol = part.endswith("\n")
        self.logf.write("".join(out))
        self.logf.flush()
        return len(s)

    def flush(self):
        if self.stream is not None:
            try:
                self.stream.flush()
            except Exception:
                pass

    def isatty(self):
        return False


def tee_to_log(output_dir: Path):
    path = _paths(_w(output_dir))["log"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 20 * 1024 * 1024:  # keep it bounded
        os.replace(path, path.with_suffix(".log.1"))
    logf = open(path, "a", encoding="utf-8", buffering=1)
    sys.stdout = _Tee(sys.stdout, logf)
    sys.stderr = _Tee(sys.stderr, logf)


def log_path(output_dir: Path) -> Path:
    return _paths(output_dir)["log"]
