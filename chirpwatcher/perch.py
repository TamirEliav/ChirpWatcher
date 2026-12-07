"""Tier 2: Google Perch embeddings + species logits.

The model is the official Perch 2.0 TensorFlow SavedModel from Kaggle
(``google/bird-vocalization-classifier``), downloaded once by ``kagglehub`` and
cached under ``~/.cache/kagglehub``. Input: mono float32, 32 kHz, 5 s windows.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

SAMPLE_RATE = 32000
KAGGLE_HANDLES = {
    "perch_v2": "google/bird-vocalization-classifier/tensorFlow2/perch_v2",
    "perch_v2_cpu": "google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu",
}


def _resolve_model_dir(name: str) -> Path:
    if os.path.isdir(name):
        return Path(name)
    if name not in KAGGLE_HANDLES:
        raise ValueError(f"unknown perch.model {name!r}; use one of {list(KAGGLE_HANDLES)} or a folder path")
    import kagglehub
    return Path(kagglehub.model_download(KAGGLE_HANDLES[name]))


def _read_labels(model_dir: Path, n_classes: int) -> list[str]:
    """Class names (Perch 2.0: scientific names, e.g. 'Taeniopygia guttata')."""
    for cand in ("assets/labels.csv", "assets/label.csv", "labels.csv"):
        p = model_dir / cand
        if p.exists():
            with open(p, newline="", encoding="utf-8") as f:
                rows = [r[0] for r in csv.reader(f) if r]
            if len(rows) == n_classes + 1:  # first row is a header (e.g. 'inat2024_fsd50k')
                rows = rows[1:]
            if len(rows) != n_classes:
                print(f"[perch] warning: {len(rows)} labels for {n_classes} outputs in {p}")
            return rows
    return []


_SHARED: dict[tuple[str, str], "PerchModel"] = {}


def shared_model(name: str = "perch_v2", device: str = "auto", wsl: dict | None = None):
    """One loaded model per process: every bird of a station uses the same instance.
    device "wsl" runs Perch on the GPU through a server in WSL2 (see perch_server)."""
    key = (name, device)
    if key not in _SHARED:
        _SHARED[key] = RemotePerch(name, wsl) if device == "wsl" else PerchModel(name, device)
    return _SHARED[key]


WSL_DEFAULTS = {
    "distro": "Ubuntu-24.04",
    "python": "~/.chirpwatcher/gpu-env/bin/python",  # TensorFlow with CUDA, in WSL (`chirpwatcher setup-gpu`)
    "port": 8770,
    "batch": 64,
    "idle_minutes": 30,      # the server exits after this long unused (frees the GPU)
    "start_timeout": 300,    # seconds to wait for it to start (first start copies the model into WSL)
}


def to_wsl_path(p) -> str:
    """Windows path to its WSL path: D:/x/y -> /mnt/d/x/y."""
    p = Path(p).resolve()
    drive = p.drive.rstrip(":").lower()
    return f"/mnt/{drive}/" + "/".join(p.parts[1:])


class RemotePerch:
    """Same interface as PerchModel; inference runs in a perch_server inside WSL2 (GPU)."""

    def __init__(self, name: str = "perch_v2", opts: dict | None = None):
        import threading
        self.o = {**WSL_DEFAULTS, **(opts or {})}
        self.name = "perch_v2" if name == "perch_v2_cpu" else name  # the GPU export
        self.model_dir = _resolve_model_dir(self.name)
        self._lock = threading.Lock()
        self.sock = None
        hello = self._connect()
        self.labels = _read_labels(self.model_dir, int(hello["n_classes"]))
        self.window = int(hello["window"])
        self.device = f"WSL {hello['device']}"

    # ----------------------------------------------------------- server --
    def _try(self):
        import socket
        from chirpwatcher.perch_server import recv_msg
        try:
            s = socket.create_connection(("127.0.0.1", int(self.o["port"])), timeout=3)
        except OSError:
            return None
        try:
            s.settimeout(600)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            hello = recv_msg(s)
        except (OSError, ConnectionError, ValueError):
            s.close()
            return None
        self.sock = s
        return hello

    def _start_server(self):
        import shlex
        import subprocess
        import sys
        o = self.o
        repo = to_wsl_path(Path(__file__).resolve().parent.parent)
        src = to_wsl_path(self.model_dir)
        cache = f"~/.cache/chirpwatcher/{self.name}_{self.model_dir.name}"
        log = f"/tmp/chirpwatcher-perch-{int(o['port'])}.log"
        # Copy the model into WSL once (reading it from /mnt/c on every start is slow).
        cmd = (f"mkdir -p ~/.cache/chirpwatcher && {{ [ -d {cache} ] || {{ rm -rf {cache}.tmp && "
               f"cp -r {shlex.quote(src)} {cache}.tmp && mv {cache}.tmp {cache}; }}; }} && "
               f"cd {shlex.quote(repo)} && exec {o['python']} -m "
               f"chirpwatcher.perch_server --model {cache} --port {int(o['port'])} --batch {int(o['batch'])} "
               f"--idle-minutes {float(o['idle_minutes']):g} > {log} 2>&1")
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        args = ["wsl.exe", "-d", str(o["distro"]), "--", "bash", "-lc", cmd]
        kw = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
        try:  # outlive this process (the server is shared by every ChirpWatcher process)
            subprocess.Popen(args, creationflags=flags | getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0), **kw)
        except OSError:
            subprocess.Popen(args, creationflags=flags, **kw)
        print(f"[perch] starting the GPU server in WSL ({o['distro']}, port {o['port']}; log {log})", flush=True)

    def _connect(self) -> dict:
        import time
        hello = self._try()
        if hello:
            return hello
        self._start_server()
        t0 = time.time()
        while time.time() - t0 < float(self.o["start_timeout"]):
            time.sleep(2)
            hello = self._try()
            if hello:
                print(f"[perch] GPU server ready after {time.time() - t0:.0f}s", flush=True)
                return hello
        raise RuntimeError(f"the Perch GPU server in WSL did not start within {self.o['start_timeout']} s; "
                           f"see /tmp/chirpwatcher-perch-{self.o['port']}.log in {self.o['distro']}, "
                           f"or run `chirpwatcher setup-gpu`")

    # ------------------------------------------------------------ model --
    def label_indices(self, codes: list[str]) -> list[int]:
        return PerchModel.label_indices(self, codes)

    def infer(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from chirpwatcher.perch_server import HDR, REPLY, recv_exact
        x = np.ascontiguousarray(batch, dtype=np.float32)
        with self._lock:
            for attempt in (0, 1):
                try:
                    if self.sock is None:
                        self._connect()
                    self.sock.sendall(HDR.pack(len(x), x.shape[1]) + x.tobytes())
                    n, d, c = REPLY.unpack(recv_exact(self.sock, REPLY.size))
                    e = np.frombuffer(recv_exact(self.sock, n * d * 4), np.float32).reshape(n, d)
                    lg = np.frombuffer(recv_exact(self.sock, n * c * 4), np.float32).reshape(n, c)
                    return e, lg
                except (OSError, ConnectionError):
                    if self.sock is not None:
                        self.sock.close()
                    self.sock = None
                    if attempt:
                        raise


class PerchModel:
    def __init__(self, name: str = "perch_v2", device: str = "auto"):
        import tensorflow as tf

        self.tf = tf
        gpus = tf.config.list_physical_devices("GPU")
        if device == "gpu" and not gpus:
            print("[perch] device=gpu requested but TensorFlow sees no GPU "
                  "(native Windows TensorFlow is CPU-only); using CPU.")
        self.device = "/GPU:0" if gpus and device in ("auto", "gpu") else "/CPU:0"
        if name == "perch_v2" and self.device == "/CPU:0":
            name = "perch_v2_cpu"  # the CPU export avoids GPU-only XLA ops

        self.model_dir = _resolve_model_dir(name)
        self.name = name
        self._model = tf.saved_model.load(str(self.model_dir))
        self._fn = self._model.signatures["serving_default"]
        self.labels = _read_labels(self.model_dir, int(self._fn.structured_outputs["label"].shape[-1]))
        self.window = int(5 * SAMPLE_RATE)

    def label_indices(self, codes: list[str]) -> list[int]:
        idx = [self.labels.index(c) for c in codes if c in self.labels]
        missing = [c for c in codes if c not in self.labels]
        if missing:
            print(f"[perch] warning: labels not in model: {missing}")
        return idx

    def infer(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """batch: (n, 160000) float32 -> (embeddings (n, D), logits (n, C))."""
        tf = self.tf
        with tf.device(self.device):
            out = self._fn(inputs=tf.constant(batch, dtype=tf.float32))
        emb = out["embedding"].numpy()
        logits = out["label"].numpy()
        return emb, logits


def frame(x32: np.ndarray, window_s: float, hop_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Cut 32 kHz audio into fixed windows. Short files are zero-padded; a
    trailing remainder longer than 1 s gets an end-aligned window.
    Returns (windows (n, W), start_seconds (n,))."""
    W, H = int(window_s * SAMPLE_RATE), int(hop_s * SAMPLE_RATE)
    n = x32.size
    if n <= W:
        out = np.zeros((1, W), np.float32)
        out[0, :n] = x32
        return out, np.zeros(1, np.float32)
    starts = list(range(0, n - W + 1, H))
    if n - (starts[-1] + W) > SAMPLE_RATE:
        starts.append(n - W)
    out = np.stack([x32[s:s + W] for s in starts]).astype(np.float32)
    return out, np.asarray(starts, np.float32) / SAMPLE_RATE
