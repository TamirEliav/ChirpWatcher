"""ChirpWatcher: first-pass triage of bird-song recordings."""
import os
import sys

__version__ = "0.14.3"

# Conda on Windows keeps numpy's BLAS/LAPACK DLLs in <env>\Library\bin, which is
# only on PATH after `conda activate`. Without it numpy.linalg crashes the
# process, so make running <env>\python.exe directly work too.
if sys.platform == "win32":
    _lib = os.path.join(sys.prefix, "Library", "bin")
    if os.path.isdir(_lib) and _lib not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _lib + os.pathsep + sys.prefix + os.pathsep + os.environ.get("PATH", "")
