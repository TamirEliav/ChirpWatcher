"""Files the watcher shares with the GUI (or anything else) in <output_dir>:

status.json      what the watcher is doing right now (rewritten every few seconds)
watcher.lock     PID of the running watcher; one watcher per output folder
watch.stop       created by the GUI to ask the watcher to stop gracefully
chirpwatcher.log everything the CLI prints, with timestamps
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
from pathlib import Path


def _paths(output_dir: Path) -> dict[str, Path]:
    return {
        "status": output_dir / "status.json",
        "lock": output_dir / "watcher.lock",
        "stop": output_dir / "watch.stop",
        "log": output_dir / "chirpwatcher.log",
    }


# ------------------------------------------------------------------ status --
class Status:
    """Atomic, throttled writer of status.json."""

    def __init__(self, output_dir: Path, min_interval: float = 1.0):
        self.path = _paths(output_dir)["status"]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.min_interval = min_interval
        self.data: dict = {"pid": os.getpid(), "started": _now()}
        self._last = 0.0

    def update(self, force: bool = False, **fields):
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
    _paths(output_dir)["lock"].write_text(str(os.getpid()))
    clear_stop(output_dir)


def release_lock(output_dir: Path):
    lock = _paths(output_dir)["lock"]
    try:
        if lock.read_text().strip() == str(os.getpid()):
            lock.unlink()
    except OSError:
        pass


# -------------------------------------------------------------------- stop --
def request_stop(output_dir: Path):
    _paths(output_dir)["stop"].write_text(_now())


def stop_requested(output_dir: Path) -> bool:
    return _paths(output_dir)["stop"].exists()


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
    path = _paths(output_dir)["log"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 20 * 1024 * 1024:  # keep it bounded
        os.replace(path, path.with_suffix(".log.1"))
    logf = open(path, "a", encoding="utf-8", buffering=1)
    sys.stdout = _Tee(sys.stdout, logf)
    sys.stderr = _Tee(sys.stderr, logf)


def log_path(output_dir: Path) -> Path:
    return _paths(output_dir)["log"]
