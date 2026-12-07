"""Perch on the GPU through WSL2: a small inference server.

Native Windows TensorFlow cannot use the GPU, but TensorFlow in WSL2 can. This
module runs inside WSL (``resources.device: wsl``; ChirpWatcher starts it on
demand) and answers Perch requests from the Windows processes over localhost.
Everything else (files, database, reports) stays on Windows.

Run by hand (in WSL, from the repository folder)::

    python -m chirpwatcher.perch_server --model /mnt/c/.../perch_v2/2 --port 8770

Protocol (little-endian): on connect the server sends a 4-byte length and a JSON
hello ({"n_classes", "emb_dim", "window", "model", "device"}). Each request is
``uint32 n, uint32 samples`` followed by n*samples float32; the reply is
``uint32 n, uint32 emb_dim, uint32 n_classes`` then the float32 embeddings and logits.
Only stdlib, numpy and tensorflow are imported here.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import socketserver
import struct
import threading
import time

import numpy as np

HDR = struct.Struct("<II")
REPLY = struct.Struct("<III")


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if not k:
            raise ConnectionError("connection closed")
        got += k
    return bytes(buf)


def send_msg(sock: socket.socket, obj: dict):
    b = json.dumps(obj).encode()
    sock.sendall(struct.pack("<I", len(b)) + b)


def recv_msg(sock: socket.socket) -> dict:
    (n,) = struct.unpack("<I", recv_exact(sock, 4))
    return json.loads(recv_exact(sock, n))


class Model:
    def __init__(self, model_dir: str, batch: int):
        import tensorflow as tf
        for g in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(g, True)
        gpus = tf.config.list_physical_devices("GPU")
        self.device = "/GPU:0" if gpus else "/CPU:0"
        self.tf = tf
        t = time.time()
        self.m = tf.saved_model.load(model_dir)
        self.fn = self.m.signatures["serving_default"]
        self.window = 160000
        self.batch = batch
        e, l = self.infer(np.zeros((batch, self.window), np.float32))  # compile once for this shape
        self.emb_dim, self.n_classes = e.shape[1], l.shape[1]
        name = gpus[0].name if gpus else "CPU"
        try:
            name = tf.config.experimental.get_device_details(gpus[0]).get("device_name", name)
        except Exception:
            pass
        self.device_name = name
        print(f"[perch-server] {model_dir} on {name} in {time.time() - t:.1f}s "
              f"(emb {self.emb_dim}, {self.n_classes} classes, batch {batch})", flush=True)

    def infer(self, x: np.ndarray):
        tf = self.tf
        n = len(x)
        embs, logits = [], []
        for s in range(0, n, self.batch):
            chunk = x[s:s + self.batch]
            k = len(chunk)
            if k < self.batch:  # one input shape only, so XLA compiles once
                chunk = np.concatenate([chunk, np.zeros((self.batch - k, x.shape[1]), np.float32)])
            with tf.device(self.device):
                out = self.fn(inputs=tf.constant(chunk))
            embs.append(out["embedding"].numpy()[:k])
            logits.append(out["label"].numpy()[:k])
        return np.concatenate(embs).astype(np.float32), np.concatenate(logits).astype(np.float32)


def serve(model_dir: str, port: int, batch: int, idle_minutes: float):
    model = Model(model_dir, batch)
    state = {"last": time.time(), "active": 0}
    lock = threading.Lock()

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            sock = self.request
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with lock:
                state["active"] += 1
            try:
                send_msg(sock, {"n_classes": int(model.n_classes), "emb_dim": int(model.emb_dim),
                                "window": model.window, "model": os.path.basename(model_dir.rstrip("/")),
                                "device": model.device_name})
                while True:
                    n, samples = HDR.unpack(recv_exact(sock, HDR.size))
                    if n == 0:
                        return
                    x = np.frombuffer(recv_exact(sock, n * samples * 4), np.float32).reshape(n, samples)
                    e, l = model.infer(x)
                    sock.sendall(REPLY.pack(n, e.shape[1], l.shape[1]) + e.tobytes() + l.tobytes())
                    state["last"] = time.time()
            except ConnectionError:
                pass
            finally:
                with lock:
                    state["active"] -= 1
                    state["last"] = time.time()

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = Server(("0.0.0.0", port), Handler)

    def watchdog():
        while True:
            time.sleep(30)
            if state["active"] == 0 and time.time() - state["last"] > idle_minutes * 60:
                print(f"[perch-server] idle for {idle_minutes:g} min; exiting", flush=True)
                srv.shutdown()
                return

    if idle_minutes > 0:
        threading.Thread(target=watchdog, daemon=True).start()
    print(f"[perch-server] listening on port {port}", flush=True)
    srv.serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Perch SavedModel folder")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--idle-minutes", type=float, default=30, help="exit after this long unused (0: never)")
    a = ap.parse_args()
    serve(a.model, a.port, a.batch, a.idle_minutes)


if __name__ == "__main__":
    main()
