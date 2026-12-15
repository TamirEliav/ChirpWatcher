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


URL_A = "https://hc-ping.com/anna-uuid"


def _station(tmp_path, birds, defaults=None):
    from chirpwatcher.station import Station
    (tmp_path / "data").mkdir(exist_ok=True)
    return Station({"output_root": "out", "defaults": defaults or {"alerts": {"url": URL}},
                    "birds": [dict(b, root=str(tmp_path / "data")) for b in birds]}, tmp_path / "station.yaml")


def test_url_per_bird_timing_per_station(tmp_path):
    st = _station(tmp_path, [{"name": "ZF1", "overrides": {"alerts": {
        "url": URL_A, "ping_minutes": 1, "rules": {"low_song": "critical", "check_unreachable": "ignore"}}}}],
        {"alerts": {"url": URL, "rules": {"no_song": "critical"}}})
    a = st.config_for(st.birds[0])["alerts"]
    assert a["url"] == URL_A  # each bird its own check
    assert a["ping_minutes"] == 5  # station-wide: one watcher, one timing
    assert a["rules"]["no_song"] == "critical" and a["rules"]["low_song"] == "critical"
    assert a["rules"]["check_unreachable"] == "ignore"


def test_check_groups(tmp_path):
    st = _station(tmp_path, [
        {"name": "ZF1", "overrides": {"alerts": {"url": URL_A}}},
        {"name": "ZF2"},
        {"name": "ZF3", "enabled": False},                       # parked: still on its owner's check
        {"name": "NG1", "overrides": {"alerts": {"url": URL_A + "/"}}},  # the same check, pasted differently
        {"name": "NG2", "overrides": {"alerts": {"enabled": False}}},
        {"name": "NG3", "overrides": {"alerts": {"url": "http://hc-ping.com/x"}}}])
    groups, none = alerts.check_groups(st)
    assert groups == {URL_A: ["ZF1", "NG1"], URL: ["ZF2", "ZF3"]}
    assert none == {"NG2": "alerts are off", "NG3": "the ping URL must start with https:// (not http://)"}
    assert alerts.check_label(["a", "b", "c", "d", "e", "f"]) == "a, b, c, d +2"


def test_exported_bird_settings_leave_the_check_behind(tmp_path):
    import yaml
    from chirpwatcher import birdfile
    st = _station(tmp_path, [{"name": "ZF1", "overrides": {"alerts": {"url": URL_A, "url_env": "ANNA_HC"}}},
                             {"name": "ZF2", "overrides": {"alerts": {"url": URL_A, "no_song_by": "10:00"}}}])
    for name in ("ZF1", "ZF2"):
        p = birdfile.export_bird(st, name, tmp_path / f"{name}.yaml")
        text = p.read_text(encoding="utf-8")
        assert URL_A not in text and "ANNA_HC" not in text
    bird = yaml.safe_load((tmp_path / "ZF2.yaml").read_text(encoding="utf-8"))["bird"]
    assert bird["overrides"] == {"alerts": {"no_song_by": "10:00"}}
    assert "overrides" not in yaml.safe_load((tmp_path / "ZF1.yaml").read_text(encoding="utf-8"))["bird"]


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
    s = {"newest_mtime": now - 120, "files_today": 1234, "pending": 5, "errors_today": 0,
         "so_far": {"so_far": 600, "usual": 1200, "usual_day": 3720, "n_usual": 7}}
    text = alerts.health_summary("0.15.0", 3 * 3600, [("ZF1", "idle", s)], {}, ["ZF2: little song (since 09:00)"],
                                 now=now)
    assert text.splitlines()[0] == "ChirpWatcher 0.15.0 - up 3.0 h - OK - 1 bird"
    assert "- ZF1: idle, newest file 2 min ago, 1,234 files today, song today 10.0 min, usual by now 20.0 min " \
           "(50%, low); a whole day usually 62 min, 5 waiting" in text
    assert "Standing (not critical):" in text and "ZF2: little song" in text
    assert "\\" not in text and "/" not in text
    assert "PROBLEM" in alerts.health_summary("x", 60, [], {"ZF1: no_files": None}, [])


def test_song_text_against_the_usual():
    def t(today, usual, day=None, n=7):
        return alerts.song_text({"so_far": {"so_far": today, "usual": usual, "usual_day": day, "n_usual": n}})
    assert t(900, 1000, 3000) == "song today 15.0 min, usual by now 16.7 min (90%, normal); a whole day usually 50 min"
    assert t(1500, 1000).endswith("(150%, above usual)")
    assert t(500, 1000).endswith("(50%, low)") and t(100, 1000).endswith("(10%, very low)")
    assert t(30, 20) == "song today 0.5 min, usually quiet by now (0.3 min)"
    assert t(0, None, n=1) == "song today 0.0 min (no usual yet: 1 of the 3 recorded days it needs)"
    assert alerts.song_text({}).startswith("song today 0.0 min (no usual yet")


def test_alert_posts_carry_the_song(tmp_path):
    c, posts = _check()
    a = alerts.Alerter(tmp_path, c)
    a.update("ZF1", {"no_files": "no new recording for 2 h"}, alerts.Policy(), note="song today 3.0 min")
    a.update("ZF1", {}, alerts.Policy(), note="song today 4.0 min")
    c.flush()
    assert [b.splitlines()[:2] for _, b in posts.sent] == [
        ["CRITICAL ZF1: no new recording for 2 h", "ZF1: song today 3.0 min"],
        ["ok again ZF1: no new recording for 2 h", "ZF1: song today 4.0 min"]]
    assert all("song" not in x for x in alerts.log_lines(tmp_path, dt.date.today()))  # alerts.log stays short


def test_usual_whole_day(tmp_path):
    import sqlite3
    from chirpwatcher import station_report as sr
    con = sqlite3.connect(tmp_path / "x.db")
    con.execute("CREATE TABLE files (path TEXT, rec_time TEXT, is_song INT, error TEXT)")
    con.execute("CREATE TABLE bouts (path TEXT, onset REAL, offset REAL)")
    now = dt.datetime(2026, 7, 16, 12, 0)

    def rec(t, sec):
        con.execute("INSERT INTO files VALUES (?,?,1,NULL)", (str(t), str(t)))
        con.execute("INSERT INTO bouts VALUES (?,0,?)", (str(t), sec))
    for k, (morning, evening) in enumerate([(600, 1200), (300, 900), (900, 600)], start=1):
        d = now - dt.timedelta(days=k)
        rec(d.replace(hour=8), morning)
        rec(d.replace(hour=18), evening)
    rec(now.replace(hour=9), 120)
    sf = sr.song_so_far(con, 0, now=now)
    assert (sf["so_far"], sf["usual"], sf["usual_day"], sf["n_usual"]) == (120, 600, 1500, 3)  # day totals 30, 20, 25 min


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
    assert list(watcher.checks) == [URL] and watcher.checks[URL].pinger.available
    alive, _, why = watcher.health(URL)
    assert not alive and "not been checked yet" in why[0]
    watcher.health_at, watcher.health_texts = time.monotonic(), {URL: "ChirpWatcher ... OK"}
    assert watcher.health(URL) == (True, "ChirpWatcher ... OK", ())
    watcher.status.touched -= watcher.stale_sec + 1
    alive, _, why = watcher.health(URL)
    assert not alive and "has not published its status" in why[0]
    st = watcher.healthcheck_state()
    assert st["checks"][0]["birds"] == ["ZF1"] and URL not in json.dumps(st)


def test_watcher_one_check_per_person(tmp_path, monkeypatch):
    """Anna's bird goes to Anna's check; the rest to the station's. Each hears only of its birds."""
    import yaml
    from chirpwatcher.watcher import Watcher
    sent = []  # (which check, suffix, body)

    def post(url, body):
        who = "anna" if url.startswith(URL_A) else "station" if url.startswith(URL) else url
        sent.append((who, url[len(URL_A if who == "anna" else URL):] or "ok", body))
        return 200
    monkeypatch.setattr(healthcheck, "post_text", post)
    (tmp_path / "data").mkdir()
    p = tmp_path / "station.yaml"
    station = {"output_root": "out", "defaults": {"alerts": {"url": URL}},
               "birds": [{"name": "ZF1", "root": str(tmp_path / "data"), "overrides": {"alerts": {"url": URL_A}}},
                         {"name": "ZF2", "root": str(tmp_path / "data")},
                         {"name": "ZF3", "root": str(tmp_path / "data"), "enabled": False}]}
    p.write_text(yaml.safe_dump(station))
    w = Watcher(p)
    assert {u: g.birds for u, g in w.checks.items()} == {URL_A: ["ZF1"], URL: ["ZF2", "ZF3"]}
    w.check_alerts(force=True)  # no bird is running here: ZF1 and ZF2 "could not start" (critical)
    for g in w.checks.values():
        g.check.flush()
    assert sorted((who, k) for who, k, _ in sent) == [("anna", "/fail"), ("station", "/fail")]
    by = {who: b for who, _, b in sent}
    assert by["anna"].startswith("CRITICAL ZF1:") and by["station"].startswith("CRITICAL ZF2:")
    assert w._critical_of(URL_A) == {"ZF1: processing_stopped": pytest.approx(time_now(), abs=120)}
    assert list(w._critical_of(URL)) == ["ZF2: processing_stopped"]
    assert "ZF1" in w.health_texts[URL_A] and "ZF2" not in w.health_texts[URL_A]
    assert "ZF3: switched off (not watched)" in w.health_texts[URL]
    # Anna takes her URL off: ZF1 joins the station's check, hers is let go
    station["birds"][0].pop("overrides")
    p.write_text(yaml.safe_dump(station))
    from chirpwatcher.station import load_station
    w.station = load_station(p)
    w.sync_checks()
    assert {u: g.birds for u, g in w.checks.items()} == {URL: ["ZF1", "ZF2", "ZF3"]}


def time_now():
    import time
    return time.time()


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
        assert "ZF1: no healthchecks.io check (no ping URL is set" in r.stdout
        assert "no test sent: no bird has a healthchecks.io check" in r.stdout


def test_digest_per_check_has_only_its_birds(tmp_path):
    import datetime as dt
    from chirpwatcher import digest
    st = _station(tmp_path, [{"name": "ZF1"}, {"name": "ZF2"}])
    day = dt.date(2026, 7, 16)
    st.root_dir.mkdir(parents=True, exist_ok=True)
    (st.root_dir / alerts.LOG).write_text(f"{day} 09:00 ALERT ZF1: little song\n{day} 09:01 ALERT ZF2: no song yet\n")
    text, _ = digest.build(st, day, only={"ZF1"})
    assert "ZF1" in text and "ZF2" not in text and "little song" in text
    text, _ = digest.build(st, day)
    assert "ZF1" in text and "ZF2" in text


def test_gui_lists_the_checks_by_their_birds():
    pytest.importorskip("PyQt5")
    from chirpwatcher.gui.main import BAD_C, OK_C, _healthcheck_text
    txt, color = _healthcheck_text({"checks": [
        {"birds": ["ZF1"], "last": "ok", "last_post": "ok", "last_post_at": "2026-12-12 10:05:00", "last_post_ok": True},
        {"birds": ["ZF2", "ZF3"], "last": "down (critical: ZF2: no_files)", "critical": ["ZF2: no_files"]}],
        "no_check": {"NG1": "no ping URL is set"}}, True)
    assert txt.splitlines() == ["ZF1: ok; last post: ok at 10:05", "ZF2, ZF3: down (critical: ZF2: no_files)",
                                "no check: NG1 (alerts stay on this PC)"]
    assert color == BAD_C
    assert _healthcheck_text({"checks": [{"birds": ["ZF1"], "last": "ok"}]}, True)[1] == OK_C


# ------------------------------------------------------------- awake hours --
def test_no_new_recording_counts_awake_time_only():
    ts = lambda h, m=0, d=16: dt.datetime(2026, 7, d, h, m).timestamp()  # noqa: E731
    hours = [7, 21]
    assert alerts.awake_seconds(ts(20, 50, 15), ts(7, 30), hours) == 40 * 60  # 20:50-21:00 and 7:00-7:30
    assert alerts.awake_seconds(ts(3), ts(6), hours) == 0
    assert alerts.awake_seconds(ts(3), ts(6), [0, 24]) == 3 * 3600
    assert alerts.awake_seconds(ts(22), ts(2, d=17), [20, 6]) == 4 * 3600  # night birds: wraps midnight


def test_silent_morning_first_alerts_an_hour_after_waking(tmp_path):
    from chirpwatcher.config import load_config
    cfg = load_config(None)
    cfg["alerts"]["active_hours"] = [7, 21]
    cfg["alerts"]["no_files_minutes"] = 60
    s = {"newest_mtime": dt.datetime(2026, 7, 15, 20, 59).timestamp(), "files_today": 0}
    at = lambda h, m=0: dt.datetime(2026, 7, 16, h, m)  # noqa: E731
    assert "no_files" not in alerts.check_bird(cfg, s, now=at(7, 0))
    assert "no_files" not in alerts.check_bird(cfg, s, now=at(7, 58))
    msg = alerts.check_bird(cfg, s, now=at(8, 5))["no_files"]
    assert msg.startswith("no new recording for 66 min of awake time (newest 11.1 h ago)")
