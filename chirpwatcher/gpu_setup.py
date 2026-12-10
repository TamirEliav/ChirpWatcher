"""`chirpwatcher setup-gpu`: make Perch run on the GPU through WSL2, in one step.

Native Windows TensorFlow is CPU-only, so Perch runs on the GPU inside WSL2
(see perch_server). This checks what is there, says exactly what is missing,
builds the TensorFlow environment inside WSL by itself (uv: no admin rights,
no conda), tests it against the CPU and only then saves ``resources.device: wsl``.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

ENV_DIR = "~/.chirpwatcher/gpu-env"
ENV_PYTHON = ENV_DIR + "/bin/python"
CANDIDATES = [ENV_PYTHON, "~/miniforge3/envs/chirpwatcher-gpu/bin/python",
              "~/anaconda3/envs/chirpwatcher-gpu/bin/python", "~/miniconda3/envs/chirpwatcher-gpu/bin/python"]
GPU_CHECK = ("import tensorflow as tf; g = tf.config.list_physical_devices('GPU'); "
             "print('GPUS', len(g), tf.__version__)")


class SetupError(RuntimeError):
    pass


def _flags() -> int:
    return subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def _wsl_env() -> dict:
    return {**os.environ, "WSL_UTF8": "1"}  # wsl.exe prints UTF-16 otherwise


def _decode(b: bytes) -> str:
    if b.count(b"\x00") > len(b) // 4:  # older wsl.exe ignores WSL_UTF8
        return b.decode("utf-16-le", errors="replace")
    return b.decode("utf-8", errors="replace")


def wsl(args: list[str], timeout: float = 60) -> tuple[int, str]:
    """Run wsl.exe with arguments; (exit code, output)."""
    try:
        p = subprocess.run(["wsl.exe"] + args, capture_output=True, timeout=timeout, env=_wsl_env(),
                           creationflags=_flags())
    except FileNotFoundError:
        return 127, "wsl.exe not found"
    except subprocess.TimeoutExpired:
        return 124, "timed out"
    return p.returncode, (_decode(p.stdout) + _decode(p.stderr)).replace("\r", "")


def bash(distro: str, script: str, timeout: float = 120, stream: bool = False) -> tuple[int, str]:
    """Run a bash script inside the distro (as the default user). stream=True prints output as it comes."""
    cmd = ["wsl.exe", "-d", distro, "--", "bash", "-l", "-s"]
    if not stream:
        p = subprocess.run(cmd, input=script.encode(), capture_output=True, timeout=timeout,
                           env=_wsl_env(), creationflags=_flags())
        return p.returncode, (p.stdout + p.stderr).decode("utf-8", errors="replace").replace("\r", "")
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env=_wsl_env(), creationflags=_flags())
    p.stdin.write(script.encode())
    p.stdin.close()
    out = []
    for line in iter(p.stdout.readline, b""):
        s = line.decode("utf-8", errors="replace").rstrip()
        out.append(s)
        print("    " + s, flush=True)
    return p.wait(), "\n".join(out)


def list_distros() -> tuple[list[str], str | None]:
    """Installed WSL distributions and the default one."""
    code, out = wsl(["-l", "-v"])
    if code != 0:
        return [], None
    return parse_distros(out)


def parse_distros(out: str) -> tuple[list[str], str | None]:
    """Parse `wsl -l -v` output: names (Docker's helper distros left out) and the default (*)."""
    names, default = [], None
    for line in out.splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        star = line.startswith("*")
        parts = line.lstrip("*").split()
        if not parts or parts[0].lower().startswith("docker-desktop"):
            continue
        names.append(parts[0])
        if star:
            default = parts[0]
    return names, default


def pick_distro(names: list[str], default: str | None, wanted: str | None) -> str:
    if wanted:
        if wanted not in names:
            raise SetupError(f"WSL has no distribution {wanted!r} (installed: {', '.join(names) or 'none'})")
        return wanted
    ubuntu = [n for n in names if n.lower().startswith("ubuntu")]
    if default and default in ubuntu:
        return default
    if ubuntu:
        return sorted(ubuntu)[-1]
    if names:
        return default or names[0]
    raise SetupError("no Linux distribution in WSL")


def windows_tf_version() -> str:
    """TensorFlow version on Windows (major.minor), so both sides use the same release."""
    from importlib.metadata import version
    for dist in ("tensorflow", "tensorflow-cpu", "tensorflow-intel"):
        try:
            v = version(dist)
            return ".".join(v.split(".")[:2])
        except Exception:
            continue
    return "2.22"


def find_env(distro: str, first: str | None) -> tuple[str, str] | None:
    """A Python in WSL with TensorFlow that sees the GPU: (path, TF version)."""
    seen = []
    for py in [first] + CANDIDATES if first else CANDIDATES:
        if py in seen:
            continue
        seen.append(py)
        code, out = bash(distro, f'[ -x {py} ] || exit 3\n{py} -c "{GPU_CHECK}" 2>/dev/null\n', timeout=180)
        for line in out.splitlines():
            if line.startswith("GPUS "):
                _, n, v = line.split()
                if int(n) > 0:
                    return py, v
    return None


def build_env(distro: str, tf_version: str):
    """uv (installed for this user) + Python 3.11 + TensorFlow with CUDA, in ~/.chirpwatcher/gpu-env."""
    script = f"""set -e
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "installing uv (Python package manager, for this user only)"
  if command -v curl >/dev/null 2>&1; then curl -LsSf https://astral.sh/uv/install.sh | sh
  else wget -qO- https://astral.sh/uv/install.sh | sh; fi
  export PATH="$HOME/.local/bin:$PATH"
fi
mkdir -p ~/.chirpwatcher
echo "creating {ENV_DIR} (Python 3.11)"
uv venv --python 3.11 --seed {ENV_DIR} >/dev/null
echo "installing TensorFlow {tf_version} with CUDA (about 3 GB; several minutes)"
uv pip install --python {ENV_PYTHON} "tensorflow[and-cuda]=={tf_version}.*" numpy 2>&1 | grep -vE "^ *[+-] |^Prepared|^Resolved|^Downloading|^ Downloaded|^Installed" || true
{ENV_PYTHON} -c "{GPU_CHECK}"
"""
    code, out = bash(distro, script, stream=True)
    if code != 0:
        raise SetupError("building the GPU environment failed (see the lines above)")


def speed_test(device_opts: dict) -> dict:
    """GPU (WSL server) vs CPU on the same windows: windows/s and agreement of the embeddings."""
    import numpy as np
    from chirpwatcher.perch import PerchModel, RemotePerch
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((128, 160000)) * 0.02).astype(np.float32)
    g = RemotePerch("perch_v2", device_opts)
    g.infer(x[:64])
    t = time.time()
    eg, _ = g.infer(x)
    gpu = len(x) / (time.time() - t)
    if g.sock is not None:
        g.sock.close()
    c = PerchModel("perch_v2_cpu", "cpu")
    c.infer(x[:16])
    t = time.time()
    ec, _ = c.infer(x[:32])
    cpu = 32 / (time.time() - t)
    cos = (eg[:32] * ec).sum(1) / np.linalg.norm(eg[:32], axis=1) / np.linalg.norm(ec, axis=1)
    return {"gpu": gpu, "cpu": cpu, "cos": float(cos.min()), "device": g.device}


def save_settings(cfg_path, distro: str, python: str):
    from chirpwatcher.station import load_station
    st = load_station(cfg_path)
    wsl_opts = {"distro": distro, "python": python}
    if st.legacy is not None:
        import yaml
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        r = raw.setdefault("resources", {})
        r["device"] = "wsl"
        r["wsl"] = {**(r.get("wsl") or {}), **wsl_opts}
        from chirpwatcher import guard
        guard.refuse(cfg_path, what="save the config file")
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(raw, f, sort_keys=False, allow_unicode=True)
        return
    r = st.defaults.setdefault("resources", {})
    r["device"] = "wsl"
    r["wsl"] = {**(r.get("wsl") or {}), **wsl_opts}
    st.save()


def run(cfg_path, cfg, distro: str | None = None, save: bool = True, rebuild: bool = False) -> int:
    """The whole setup; prints what it does. Returns a process exit code."""
    def step(s):
        print(f"\n== {s}", flush=True)

    def stop(msg: str, fix: str = "") -> int:
        print(f"\nNot set up: {msg}" + (f"\n\nWhat to do:\n{fix}" if fix else ""), flush=True)
        return 1

    if sys.platform != "win32":
        step("Linux: TensorFlow uses the GPU directly")
        try:
            import tensorflow as tf
            gpus = tf.config.list_physical_devices("GPU")
        except Exception as e:
            return stop(f"TensorFlow does not load ({e})")
        if not gpus:
            return stop("TensorFlow sees no GPU",
                        '  pip install "tensorflow[and-cuda]" in this environment (needs an NVIDIA driver).')
        print(f"TensorFlow sees {len(gpus)} GPU(s); keep resources.device: auto (or gpu). Nothing to set up.")
        return 0

    step("1/5 WSL")
    if shutil.which("wsl.exe") is None:
        return stop("WSL is not installed.",
                    "  1. Open PowerShell as administrator and run:  wsl --install -d Ubuntu-24.04\n"
                    "  2. Restart the PC; Ubuntu opens and asks for a user name and password.\n"
                    "  3. Run this setup again.")
    names, default = list_distros()
    if not names:
        return stop("WSL has no Linux distribution yet.",
                    "  1. Open PowerShell as administrator and run:  wsl --install -d Ubuntu-24.04\n"
                    "  2. Restart if asked; open Ubuntu once from the Start menu and create the user.\n"
                    "  3. Run this setup again.")
    o = dict(cfg["resources"].get("wsl") or {})
    try:
        d = pick_distro(names, default, distro or o.get("distro"))
    except SetupError as e:
        return stop(str(e), "  Install Ubuntu:  wsl --install -d Ubuntu-24.04  (PowerShell as administrator)")
    print(f"WSL distributions: {', '.join(names)}; using {d}")
    code, out = bash(d, "echo ok-$(id -u)\n", timeout=120)
    if "ok-" not in out:
        return stop(f"{d} does not start ({out.strip()[:300]})",
                    f"  Open {d} once from the Start menu (it finishes its first-time setup), then run this again.")
    if "ok-0" in out:
        print("note: the distribution logs in as root; the environment goes to /root")

    step("2/5 GPU visible inside WSL")
    code, out = bash(d, "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader\n",
                     timeout=60)
    if code != 0 or not out.strip():
        return stop("WSL does not see an NVIDIA GPU.",
                    "  Install or update the NVIDIA driver on Windows (nvidia.com/drivers; any recent\n"
                    "  Game Ready or Studio/RTX driver supports WSL). Do not install a driver inside Ubuntu.\n"
                    "  Then run:  wsl --shutdown  and this setup again.")
    print(out.strip())

    step("3/5 TensorFlow for the GPU inside WSL")
    tfv = windows_tf_version()
    found = None if rebuild else find_env(d, o.get("python"))
    if found:
        print(f"found {found[0]} (TensorFlow {found[1]}, sees the GPU)")
        py = found[0]
    else:
        print(f"no ready environment; building one (TensorFlow {tfv}, same as on Windows)")
        try:
            build_env(d, tfv)
        except SetupError as e:
            return stop(str(e), "  Check the internet connection and free disk space in WSL (about 5 GB),\n"
                                "  then run this setup again (it continues where it stopped).")
        found = find_env(d, ENV_PYTHON)
        if not found:
            return stop("the new environment does not see the GPU (see the lines above)",
                        "  Update the NVIDIA driver on Windows, run  wsl --shutdown, and run this again.")
        py = found[0]

    step("4/5 Speed test (Perch on the GPU in WSL vs. the CPU here)")
    opts = {**o, "distro": d, "python": py}
    port = int(opts.get("port", 8770))
    try:
        res = speed_test(opts)
    except Exception as e:
        return stop(f"the Perch server did not work: {type(e).__name__}: {e}",
                    f"  See /tmp/chirpwatcher-perch-{port}.log in {d}  (wsl -d {d} -- cat /tmp/chirpwatcher-perch-{port}.log)")
    print(f"{res['device']}: {res['gpu']:.0f} windows/s;  CPU ({cfg['resources']['max_threads']} threads): "
          f"{res['cpu']:.1f} windows/s  ->  {res['gpu'] / max(res['cpu'], 1e-9):.0f}x faster")
    print(f"same results as the CPU: embedding similarity {res['cos']:.5f} (1 = identical)")
    if res["cos"] < 0.999:
        return stop("the GPU embeddings differ from the CPU ones; not switching")

    step("5/5 Settings")
    if not save:
        print(f"not saved (--no-save). To use it, set in the station defaults:\n"
              f"  resources: {{device: wsl, wsl: {{distro: {d}, python: {py}}}}}")
        return 0
    save_settings(cfg_path, d, py)
    print(f"saved to {cfg_path}: resources.device = wsl  (distro {d}, python {py})")
    print("Perch now runs on the GPU. A running watcher picks this up after a restart (Stop, Start).")
    return 0
