"""Alerts through one healthchecks.io check: the rule table, the check's three verbs, the watchdog."""
import datetime as dt
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from chirpwatcher import alerts, healthcheck

URL = "https://hc-ping.com/0000-secret-uuid"


class Posts:
    """A stand-in for the network: records (suffix, body), answers with `code` (or raises)."""

    def __init__(self, code=200):
        self.code = code
        self.sent = []

    def __call__(self, url, body):
        assert url.startswith(URL)
        self.sent.append((url[len(URL):] or "ok", body))
        if isinstance(self.code, Exception):
            raise self.code
        return self.code

    def kinds(self):
        return [k for k, _ in self.sent]


def _check(code=200, clock=None):
    posts = Posts(code)
    return healthcheck.Check(URL, post=posts, **({"clock": clock} if clock else {})), posts


# ------------------------------------------------------------------ policy --
def test_policy_defaults_and_overrides():
    p = alerts.Policy()
    assert p("no_files") == "critical" and p("processing_stopped") == "critical"
    assert p("no_song") == p("low_song") == p("error_files") == "log"
    assert p("check_unreachable") == "local"
    assert set(p.table) == set(alerts.RULES)  # every rule has a decision
    p = alerts.Policy({"no_song": "Critical", "no_files": "log", "low_song": "ignore"})
    assert (p("no_song"), p("no_files"), p("low_song")) == ("critical", "log", "ignore")
    # mistakes keep the default (the watcher refuses them at start)
    p = alerts.Policy({"no_song": "loud", "nonsense": "log", "check_unreachable": "critical"})
    assert (p("no_song"), p("check_unreachable")) == ("log", "local")
    probs = alerts.rule_problems({"no_song": "loud", "nonsense": "log", "check_unreachable": "critical"})
    assert len(probs) == 3 and any("cannot be sent through the check" in x for x in probs)
    assert alerts.Policy({"check_unreachable": "ignore"})("check_unreachable") == "ignore"


def test_config_problems_refuse_the_old_channels_and_bad_rules():
    st = SimpleNamespace(legacy=None, defaults={"alerts": {"webhook_url": "https://ntfy.sh/x", "command": None}},
                         birds=[{"name": "ZF1", "overrides": {"alerts": {"rules": {"no_song": "loud"}}}},
                                {"name": "ZF2"}])
    probs = alerts.config_problems(st)
    assert len(probs) == 2
    assert "alerts.webhook_url is no longer used" in probs[0] and "healthchecks.io" in probs[0]
    assert "ZF1" in probs[1] and "loud" in probs[1]
    ok = SimpleNamespace(legacy=None, defaults={"alerts": {"webhook_url": None, "command": ""}}, birds=[])
    assert alerts.config_problems(ok) == []  # an example config's nulls are fine


def test_station_only_settings_stay_out_of_birds(tmp_path):
    from chirpwatcher.station import Station
    st = Station({
        "defaults": {"alerts": {"url": URL, "rules": {"no_song": "critical"}}},
        "birds": [{"name": "ZF1", "root": str(tmp_path),
                   "overrides": {"alerts": {"url": "https://elsewhere", "ping_minutes": 1,
                                            "rules": {"low_song": "critical", "check_unreachable": "ignore"}}}}]},
        tmp_path / "station.yaml")
    cfg = st.config_for(st.birds[0])
    a = cfg["alerts"]
    assert a["url"] == URL and a["ping_minutes"] == 5  # station-wide: a bird cannot change them
    assert a["rules"]["no_song"] == "critical" and a["rules"]["low_song"] == "critical"
    assert a["rules"]["check_unreachable"] == "local"


# ------------------------------------------------------------------- check --
def test_check_verbs_and_https_only(capsys):
    c, posts = _check()
    assert c.ok("fine") and c.fail("broken") and c.log("note")
    assert posts.kinds() == ["ok", "/fail", "/log"]
    assert c.stats == {"ok": 1, "fail": 1, "log": 1, "errors": 0}
    assert c.last_fail_at is not None and c.last_ping_at is not None
    for bad in ("", "http://hc-ping.com/x", "ftp://x", "https://", "https://a b"):
        assert not healthcheck.Check(bad).available
        assert healthcheck.url_problem(bad)
    assert healthcheck.Check(" ​https://hc-ping.com/abc/\n").available  # pasted with junk around it
    assert URL not in capsys.readouterr().out


def test_check_failures_never_print_the_url(capsys):
    import urllib.error
    c, posts = _check(urllib.error.URLError(OSError(f"cannot reach {URL}")))
    assert not c.fail("x")
    c2, _ = _check(503)
    assert not c2.log("x")
    out = capsys.readouterr().out
    assert URL not in out and "secret" not in out
    assert "URLError" in out and "HTTP 503" in out
    assert c.consecutive_failures == 1 and c.last_ok is False
    assert c.last_fail_at is not None  # a /fail that did not arrive still spaces the repeats


def test_resolve_url_environment_wins(monkeypatch):
    monkeypatch.delenv("CW_TEST_URL", raising=False)
    assert healthcheck.resolve_url({"url": URL, "url_env": "CW_TEST_URL"}) == URL
    monkeypatch.setenv("CW_TEST_URL", "https://hc-ping.com/from-env")
    assert healthcheck.resolve_url({"url": URL, "url_env": "CW_TEST_URL"}) == "https://hc-ping.com/from-env"


def test_post_text_does_not_follow_redirects():
    hits = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            hits.append(self.path)
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(302)
            self.send_header("Location", "/elsewhere")
            self.end_headers()

        do_GET = do_POST

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        code = healthcheck.post_text(f"http://127.0.0.1:{srv.server_port}/ping", "body")
    finally:
        srv.shutdown()
    assert code == 302 and hits == ["/ping"]


# ----------------------------------------------------------------- alerter --
def test_alerter_routes_by_disposition(tmp_path):
    c, posts = _check()
    woken = []
    a = alerts.Alerter(tmp_path, c, on_critical_change=lambda: woken.append(1))
    pol = alerts.Policy({"error_files": "local", "low_song": "ignore"})
    now = dt.datetime(2026, 7, 16, 12, 0)
    a.update("ZF1", {"no_files": "no new recording for 2 h", "no_song": "no song yet",
                     "error_files": "7 unreadable", "low_song": "little song"}, pol, now)
    c.flush()
    assert sorted(posts.kinds()) == ["/fail", "/log"]  # local and ignored never leave the PC
    fail = dict((k, b) for k, b in posts.sent)["/fail"]
    assert fail.startswith("CRITICAL ZF1: no new recording")
    assert woken == [1]
    assert list(a.critical()) == ["ZF1: no_files"]
    assert alerts.active(tmp_path)["ZF1"] == ["CRITICAL: no new recording for 2 h", "no song yet", "7 unreadable"]
    assert any("little song" in x for x in alerts.log_lines(tmp_path, now.date()))  # ignored: still logged
    assert a.standing() == ["ZF1: no song yet (since 12:00)", "ZF1: 7 unreadable (since 12:00)"]

    posts.sent.clear()
    a.update("ZF1", {"no_song": "no song yet"}, pol, now + dt.timedelta(hours=2))  # no_files is over
    c.flush()
    assert posts.kinds() == ["/log"]  # "ok again" is a /log: only the watchdog brings the check back up
    assert posts.sent[0][1].startswith("ok again ZF1: no new recording for 2 h (for 2.0 h)")
    assert woken == [1, 1] and a.critical() == {}


def test_alerter_rule_change_while_standing(tmp_path):
    c, posts = _check()
    a = alerts.Alerter(tmp_path, c)
    a.update("ZF1", {"no_song": "no song yet"}, alerts.Policy())
    a.update("ZF1", {"no_song": "no song yet"}, alerts.Policy({"no_song": "critical"}))
    c.flush()
    assert posts.kinds() == ["/log", "/fail"]
    assert list(a.critical()) == ["ZF1: no_song"]


def test_alerter_hourly_cap(tmp_path):
    c, posts = _check()
    a = alerts.Alerter(tmp_path, c, max_per_hour=2)
    for k in range(4):
        a.update(f"B{k}", {"no_song": "no song yet"}, alerts.Policy())
    c.flush()
    assert len(posts.sent) == 2 and a.stats["capped"] == 2
    assert len(alerts.active(tmp_path)) == 4  # capped means not sent, not not known


def test_alerter_takes_over_state_from_before(tmp_path):
    (tmp_path / alerts.STATE).write_text(json.dumps(
        {"ZF1": {"error": {"msg": "processing stopped: x", "since": "2026-07-16 11:00"}}}))
    c, posts = _check()
    a = alerts.Alerter(tmp_path, c)
    assert a.update("ZF1", {"processing_stopped": "processing stopped: x"}, alerts.Policy()) == []
    assert list(a.critical()) == ["ZF1: processing_stopped"]  # still critical after the restart
    c.flush()
    assert posts.sent == []  # not announced twice


def test_health_summary_has_no_paths():
    now = 1_800_000_000.0
    s = {"newest_mtime": now - 120, "files_today": 1234, "so_far": {"so_far": 600}, "usual": 1200, "pending": 5,
         "errors_today": 0}
    text = alerts.health_summary("0.15.0", 3 * 3600, [("ZF1", "idle", s)], {}, ["ZF2: little song (since 09:00)"],
                                 now=now)
    assert text.splitlines()[0] == "ChirpWatcher 0.15.0 - up 3.0 h - OK - 1 bird"
    assert "- ZF1: idle, newest file 2 min ago, 1,234 files today, song 10.0 min (50% of usual by now), " \
           "5 waiting" in text
    assert "Standing (not critical):" in text and "ZF2: little song" in text
    assert "\\" not in text and "/" not in text
    assert "PROBLEM" in alerts.health_summary("x", 60, [], {"ZF1: no_files": None}, [])


# ---------------------------------------------------------------- watchdog --
def _pinger(alive=True, critical=None, code=200, refail=3600.0):
    t = {"now": 1000.0}
    clock = lambda: t["now"]  # noqa: E731
    c, posts = _check(code, clock=clock)
    state = {"alive": alive, "critical": dict(critical or {})}
    said = []
    p = healthcheck.Pinger(c, lambda: (state["alive"], "body", () if state["alive"] else ("frozen",)),
                           lambda: state["critical"], refail_sec=refail, on_unreachable=said.append, clock=clock)
    return p, posts, state, t, said


def test_pinger_ok_only_when_alive_and_nothing_critical():
    p, posts, state, t, _ = _pinger()
    p.tick()
    assert posts.sent == [("ok", "body")]
    state["alive"] = False
    p.tick()  # frozen: say nothing, so the check goes down after its grace
    assert len(posts.sent) == 1 and p.stats["withheld"] == 1 and p.last.startswith("withheld")


def test_pinger_refails_while_critical_stands():
    p, posts, state, t, _ = _pinger(critical={"ZF1: no_files": 990.0}, refail=3600)
    p.tick()
    assert posts.kinds() == ["/fail"] and posts.sent[0][1].startswith("STILL FAILING: ZF1: no_files\nbody")
    t["now"] += 600
    p.tick()  # down and told recently: quiet
    assert posts.kinds() == ["/fail"] and p.stats["quiet"] == 1
    state["critical"]["ZF2: processing_stopped"] = t["now"]  # a new reason to be down
    p.tick()
    assert posts.kinds() == ["/fail", "/fail"]
    t["now"] += 3600
    p.tick()
    assert posts.kinds() == ["/fail"] * 3
    state["critical"].clear()  # over: the ping brings the check back up
    p.tick()
    assert posts.kinds()[-1] == "ok"


def test_pinger_unreachable_is_said_locally_once_and_cleared():
    import urllib.error
    p, posts, state, t, said = _pinger(code=urllib.error.URLError("down"))
    for _ in range(5):
        p.tick()
    assert len(said) == 1 and "cannot reach" in said[0] and URL not in said[0]
    posts.code = 200
    p.tick()
    assert said[-1] is None


def test_pinger_thread_farewell_is_a_log(tmp_path):
    p, posts, state, t, _ = _pinger()
    p.interval = 3600
    p.start()
    for _ in range(200):
        if posts.sent:
            break
        threading.Event().wait(0.01)
    p.stop(farewell="stopped cleanly")
    assert posts.kinds() == ["ok", "/log"] and posts.sent[-1][1] == "stopped cleanly"


def test_pinger_not_started_without_a_url():
    p = healthcheck.Pinger(healthcheck.Check(None), lambda: (True, "", ()), dict)
    assert not p.available
    assert p.start()._thread is None


# ----------------------------------------------------------------- watcher --
@pytest.fixture
def watcher(tmp_path):
    import yaml
    from chirpwatcher.watcher import Watcher
    (tmp_path / "data").mkdir()
    p = tmp_path / "station.yaml"
    p.write_text(yaml.safe_dump({"output_root": "out", "defaults": {"alerts": {"url": URL}},
                                 "birds": [{"name": "ZF1", "root": str(tmp_path / "data")}]}))
    return Watcher(p)


def test_watcher_health_needs_a_moving_status_and_a_recent_alert_check(watcher):
    import time
    assert watcher.pinger.available
    alive, _, why = watcher.health()
    assert not alive and "not been checked yet" in why[0]
    watcher.health_at, watcher.health_text = time.monotonic(), "ChirpWatcher ... OK"
    assert watcher.health() == (True, "ChirpWatcher ... OK", ())
    watcher.status.touched -= watcher.stale_sec + 1
    alive, _, why = watcher.health()
    assert not alive and "has not published its status" in why[0]
    st = watcher.healthcheck_state()
    assert st["configured"] and URL not in json.dumps(st)


def test_watcher_refuses_the_old_alert_settings(tmp_path):
    import yaml
    from chirpwatcher.watcher import Watcher
    p = tmp_path / "station.yaml"
    p.write_text(yaml.safe_dump({"output_root": "out", "defaults": {"alerts": {"command": "notify.bat"}},
                                 "birds": []}))
    with pytest.raises(SystemExit, match="alerts.command is no longer used"):
        Watcher(p)


def test_a_chirpwatcher_folder_in_the_working_folder_does_not_shadow_the_package(tmp_path):
    """The GUI starts the watcher in the station folder, which can hold a folder named chirpwatcher."""
    import subprocess
    import sys
    import yaml
    (tmp_path / "chirpwatcher").mkdir()  # e.g. outputs of an old single-bird config
    (tmp_path / "data").mkdir()
    (tmp_path / "station.yaml").write_text(yaml.safe_dump(
        {"output_root": "out", "birds": [{"name": "ZF1", "root": str(tmp_path / "data")}]}))
    for safe in ([], ["-P"]):  # a terminal user's `python -m`, and the GUI's launch
        r = subprocess.run([sys.executable, *safe, "-m", "chirpwatcher", "alerts", "--test", "-c", "station.yaml"],
                           cwd=tmp_path, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "no test sent: no ping URL is set" in r.stdout
