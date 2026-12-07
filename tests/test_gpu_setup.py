"""setup-gpu helpers that do not need WSL."""
import pytest

from chirpwatcher.gpu_setup import SetupError, _decode, parse_distros, pick_distro

WSL_LV = """  NAME                   STATE           VERSION
* Ubuntu-24.04           Running         2
  docker-desktop         Stopped         2
  Debian                 Stopped         2
"""


def test_parse_and_pick_distro():
    names, default = parse_distros(WSL_LV)
    assert names == ["Ubuntu-24.04", "Debian"] and default == "Ubuntu-24.04"
    assert pick_distro(names, default, None) == "Ubuntu-24.04"
    assert pick_distro(["Debian", "Ubuntu-22.04"], "Debian", None) == "Ubuntu-22.04"  # prefer Ubuntu
    assert pick_distro(["Debian"], "Debian", None) == "Debian"
    with pytest.raises(SetupError):
        pick_distro(names, default, "Fedora")
    with pytest.raises(SetupError):
        pick_distro([], None, None)


def test_decode_utf16_from_old_wsl():
    assert _decode("Ubuntu\r\n".encode("utf-16-le")) == "Ubuntu\r\n"
    assert _decode(b"Ubuntu\n") == "Ubuntu\n"
