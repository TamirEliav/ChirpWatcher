import pytest


@pytest.fixture(autouse=True)
def _chirpwatcher_home(tmp_path_factory, monkeypatch):
    """Per-user files (the recordings server's token) go to a temporary folder, not the real home;
    no moved-recordings lookups carry over from one test to the next."""
    from chirpwatcher import locate
    monkeypatch.setenv("CHIRPWATCHER_HOME", str(tmp_path_factory.mktemp("cwhome")))
    locate.clear()
    yield
    locate.clear()
