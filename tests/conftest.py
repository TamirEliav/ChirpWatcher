import pytest


@pytest.fixture(autouse=True)
def _chirpwatcher_home(tmp_path_factory, monkeypatch):
    """Per-user files (the recordings server's token) go to a temporary folder, not the real home."""
    monkeypatch.setenv("CHIRPWATCHER_HOME", str(tmp_path_factory.mktemp("cwhome")))
