import json
import threading
import urllib.error
import urllib.request
from urllib.parse import quote

import pytest

from chirpwatcher import recserve


@pytest.fixture
def server(tmp_path):
    s = recserve.settings()
    srv = recserve._Server(("127.0.0.1", 0), recserve._Handler)
    srv.token, srv.last_used = s["token"], 0
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", s["token"]
    srv.shutdown()
    srv.server_close()


def get(url, headers=None):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=5) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def test_settings_are_kept(tmp_path):
    a, b = recserve.settings(), recserve.settings()
    assert a == b and a["port"] == recserve.DEFAULT_PORT and len(a["token"]) >= 16
    assert (recserve.home() / "serve.json").exists()


def test_serves_recordings_with_token_and_ranges(server, tmp_path):
    base, tok = server
    wav = tmp_path / "a b.wav"
    wav.write_bytes(bytes(range(256)) * 4)
    url = f"{base}/f?t={quote(tok)}&p={quote(wav.as_posix())}"
    code, h, body = get(base + "/ping")
    assert code == 200 and json.loads(body)["app"] == "chirpwatcher" and h["Access-Control-Allow-Origin"] == "*"
    code, h, body = get(url)
    assert code == 200 and body == wav.read_bytes() and h["Content-Type"] == "audio/wav"
    code, h, body = get(url, {"Range": "bytes=10-19"})
    assert code == 206 and body == bytes(range(10, 20)) and h["Content-Range"] == "bytes 10-19/1024"
    code, _, body = get(url, {"Range": "bytes=-4"})
    assert code == 206 and body == bytes(range(252, 256))
    assert get(url, {"Range": "bytes=5000-"})[0] == 416
    assert get(f"{base}/f?t=wrong&p={quote(wav.as_posix())}")[0] == 403          # no token, no file
    secret = tmp_path / "notes.txt"
    secret.write_text("x")
    assert get(f"{base}/f?t={quote(tok)}&p={quote(secret.as_posix())}")[0] == 403  # only audio and archives
    assert get(f"{base}/f?t={quote(tok)}&p=a.wav")[0] == 403                       # absolute paths only
    assert get(f"{base}/f?t={quote(tok)}&p={quote((tmp_path / 'gone.wav').as_posix())}")[0] == 404


def test_recordings_list_holds_the_server(tmp_path):
    from chirpwatcher.report import write_recordings
    write_recordings(tmp_path, [str(tmp_path / "d" / "x.wav")], [str(tmp_path / "d")])
    text = (tmp_path / "recordings.js").read_text(encoding="utf-8")
    d = json.loads(text[text.index("=") + 1:].strip().rstrip(";"))
    assert d["serve"] == recserve.settings()
