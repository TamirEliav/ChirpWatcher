"""Keep ChirpWatcher from competing with the recorder for CPU.

Must be called before numpy/TensorFlow spin up their thread pools.
"""
from __future__ import annotations

import os
import sys


def limit_threads(n: int):
    n = str(max(1, int(n)))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "TF_NUM_INTRAOP_THREADS"):
        os.environ.setdefault(var, n)
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def lower_priority(level: str):
    if level == "normal":
        return
    try:
        import psutil
    except ImportError:
        return
    p = psutil.Process()
    try:
        if sys.platform == "win32":
            p.nice(psutil.IDLE_PRIORITY_CLASS if level == "idle" else psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            p.nice(19 if level == "idle" else 10)
    except Exception as e:  # pragma: no cover - permissions
        print(f"[resources] could not lower priority: {e}")


def apply(cfg: dict):
    r = cfg["resources"]
    limit_threads(r.get("max_threads", 4))
    lower_priority(r.get("priority", "below_normal"))
    if r.get("device") == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
