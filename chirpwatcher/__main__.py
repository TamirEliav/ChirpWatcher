import os
import sys

# `python -m chirpwatcher` run from a folder that holds a folder named "chirpwatcher" (e.g. the outputs of a
# single-bird config) imports that folder as the package: an empty namespace package whose __init__ never
# ran (no __version__, no conda DLL path). Point the package at this folder and run its __init__.
_pkg = sys.modules.get("chirpwatcher")
if _pkg is not None and not hasattr(_pkg, "__version__"):
    _here = os.path.dirname(os.path.abspath(__file__))
    _pkg.__path__ = [_here]
    _pkg.__file__ = os.path.join(_here, "__init__.py")
    with open(_pkg.__file__, encoding="utf-8") as _f:
        exec(compile(_f.read(), _pkg.__file__, "exec"), _pkg.__dict__)

from chirpwatcher.cli import main  # noqa: E402

raise SystemExit(main())
