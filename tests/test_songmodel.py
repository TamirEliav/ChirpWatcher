"""The statistical "little song" judgment (songmodel), next to the old percent rule."""
import datetime as dt
import sqlite3

import numpy as np

from chirpwatcher import alerts, songmodel as sm


def _day(rng, gain=1.0, rate=60.0, start=7, end=21, mean_dur=6.0):
    """Bouts as a Poisson stream between start and end h, a day gain on the rate, gamma durations."""
    n = rng.poisson(rate * gain * (end - start))
    ends = np.sort(rng.uniform(start * 3600, end * 3600, n))
    return ends, rng.gamma(2.0, mean_dur / 2.0, n)


def _model(rng, n_days=20, **kw):
    m = sm.SongModel(**kw)
    for k in range(n_days):
        e, d = _day(rng, gain=rng.gamma(10, 0.1))
        m.update(1000 + k, *sm.day_curves(e, d))
    return m


def test_learns_the_usual_and_judges_today():
    rng = np.random.default_rng(1)
    m = _model(rng)
    assert m.ready() and 0.03 < m.phi < 0.4 and m.a >= 1
    M, _, _ = m.at(14 * 3600)
    assert abs(M - 60 * 7 * 6.0) / (60 * 7 * 6.0) < 0.25           # 7 h of 60 bouts of 6 s by 14:00
    normal = sm.judge(m, M, 14 * 3600)
    assert 0.3 < normal["p"] < 0.7 and normal["lo"] < M < normal["hi"]
    low = sm.judge(m, 0.1 * M, 14 * 3600)
    assert low["p"] < 0.001
    early = sm.judge(m, 0.0, 7.2 * 3600)                             # usually under 5% of the day by then
    assert early["p"] is None and "too early" in early["why"]
    assert "p " in sm.model_text(low) and "far below usual" in sm.model_text(low)


def test_the_band_is_wider_early_in_the_day():
    rng = np.random.default_rng(2)
    m = _model(rng)

    def rel_width(h):
        M, L, Q = m.at(h * 3600)
        return (sm.compound_ppf(0.95, M, L, Q, m.a, m.phi) - sm.compound_ppf(0.05, M, L, Q, m.a, m.phi)) / M
    assert rel_width(8) > rel_width(12) > rel_width(20)


def test_an_unusually_low_day_does_not_widen_the_band():
    rng = np.random.default_rng(3)
    m = _model(rng)
    phi = m.phi
    e, d = _day(rng, gain=0.05)
    m.update(1020, *sm.day_curves(e, d))
    assert m.log[-1]["weight"] == 0.0 and m.phi <= phi * 1.05


def test_adapts_fast_only_upward_by_default():
    rng = np.random.default_rng(4)
    up, both = _model(rng), _model(np.random.default_rng(4), adapt="both")
    for k, gain in enumerate((0.15, 0.15, 0.15)):
        e, d = _day(rng, gain=gain)
        for m in (up, both):
            m.update(1020 + k, *sm.day_curves(e, d))
    assert not any(x.get("adapted") for x in up.log) and any(x.get("adapted") for x in both.log)
    assert both.at(86400)[0] < up.at(86400)[0]


def test_incomplete_days_are_not_learned(tmp_path):
    con = sqlite3.connect(tmp_path / "x.db")
    con.execute("CREATE TABLE files (path TEXT, rec_time TEXT, is_song INT, error TEXT)")
    con.execute("CREATE TABLE bouts (path TEXT, onset REAL, offset REAL)")
    today = dt.date(2026, 7, 20)
    for k in range(1, 6):
        day = today - dt.timedelta(days=k)
        last = 12 if k == 2 else 21  # the recording of 2 days ago stopped at noon
        for h in range(7, last):
            p = f"{day} {h:02d}.wav"
            con.execute("INSERT INTO files VALUES (?,?,1,NULL)", (p, f"{day} {h:02d}:00:00"))
            for j in range(10):
                con.execute("INSERT INTO bouts VALUES (?,?,?)", (p, j * 60.0, j * 60.0 + 5))
    days = sm.days_from_db(con, 0, today)
    assert [x["complete"] for x in days] == [True, True, True, False, True]
    m = sm.fit(days)
    assert m.n == 4


def test_low_song_raised_by_the_chosen_method():
    from chirpwatcher.config import load_config
    cfg = load_config(None)
    now = dt.datetime(2026, 7, 16, 12, 0)
    s = {"newest_mtime": now.timestamp() - 60, "files_today": 100, "errors_today": 0, "so_far": {"so_far": 600},
         "usual": 1200, "model": {"ready": True, "p": 0.004, "expected": 1500, "lo": 900, "hi": 2100}}
    assert alerts.check_bird(cfg, s, now=now)["low_song"].startswith(
        "little song: 10.0 min so far, expected 25.0 min by now (90%: 15.0-35.0), p 0.004")
    cfg["alerts"]["low_song_p"] = 0.001
    assert "low_song" not in alerts.check_bird(cfg, s, now=now)
    cfg["alerts"].update(low_song_method="percent", low_song_percent=60)
    assert "50% of the usual" in alerts.check_bird(cfg, s, now=now)["low_song"]
    cfg["alerts"].update(low_song_method="model", low_song_p=0.01)
    assert "low_song" not in alerts.check_bird(cfg, dict(s, files_today=0), now=now)  # that is no_files' job


def test_song_line_shows_both_ways():
    s = {"so_far": {"so_far": 600, "usual": 1200, "n_usual": 7},
         "model": {"ready": True, "p": 0.004, "expected": 1500, "lo": 900, "hi": 2100}}
    txt = alerts.song_text(s)
    assert "usual by now 20.0 min (50%, low)" in txt
    assert "model: expected 25.0 min by now (90%: 15.0-35.0), p 0.004, well below usual" in txt


def test_bad_method_refused():
    class St:
        legacy, defaults, birds = None, {"alerts": {"low_song_method": "median", "song_adapt": "down"}}, []
    probs = alerts.config_problems(St())
    assert any("low_song_method" in p for p in probs) and any("song_adapt" in p for p in probs)
    for bad in (0, 100, "10", True):
        St.defaults = {"alerts": {"song_judge_from_percent": bad}}
        assert any("song_judge_from_percent" in p for p in alerts.config_problems(St())), bad
    St.defaults = {"alerts": {"song_judge_from_percent": 5}}
    assert not alerts.config_problems(St())


def test_after_a_long_gap_it_learns_afresh():
    rng = np.random.default_rng(5)
    m = _model(rng)
    phi = m.phi
    e, d = _day(rng, gain=0.3)
    m.update(1100, *sm.day_curves(e, d))   # 81 days later: the old days have faded
    assert not m.ready() and m.phi < 3 * phi + 0.5
    assert "needs 3 recent complete days, has 1" in sm.judge(m, 0, 12 * 3600)["why"]


def test_replay_judges_each_day_from_the_days_before_only():
    rng = np.random.default_rng(5)
    start = dt.date(2026, 7, 1)
    days = []
    for k in range(12):
        gain = 0.25 if k == 11 else rng.gamma(10, 0.1)  # the last day sings a quarter of the usual
        S, N, Q = sm.day_curves(*_day(rng, gain=gain))
        days.append({"day": start + dt.timedelta(days=k), "S": S, "N": N, "Q": Q, "last": 21 * 3600,
                     "complete": True})
    rep = sm.replay(days, last_k=4)
    assert [r["day"] for r in rep] == [x["day"].isoformat() for x in days[-4:]]
    assert all(r["ready"] and r["band"]["hi"][-1] > r["band"]["mean"][-1] > r["band"]["lo"][-1] for r in rep)
    assert all(r["old"] is not None for r in rep)
    low = [p for p in rep[-1]["p"] if p is not None]
    assert low and min(low) < 0.01                    # the low day is caught
    first = next(i for i, p in enumerate(rep[-1]["p"]) if p is not None)
    assert rep[-1]["p_all"][first - 1] is not None    # the p-value before judging is there too, not judged
    assert sm.GRID[first * sm.P_STEP] >= rep[-1]["start"]
    assert min(p for p in rep[-2]["p"] if p is not None) > 0.01
    assert rep[-1]["today"][-1] is None               # nothing after the last recording (21:00)
    import json
    assert json.loads(json.dumps(rep)) == rep         # ready to keep in a file

    # computed once: a cached day is reused, a changed day (or any day after it) is computed again
    cache = {r["key"]: dict(r, cached=True) for r in rep}
    again = sm.replay(days, last_k=4, cache=cache)
    assert all(r.get("cached") for r in again)
    days[-2] = dict(days[-2], S=days[-2]["S"] * 1.1)
    again = sm.replay(days, last_k=4, cache=cache)
    assert [bool(r.get("cached")) for r in again] == [True, True, False, False]
    assert not any(r.get("cached") for r in sm.replay(days, half_life_days=5, last_k=4, cache=cache))


def test_report_panel(tmp_path):
    from chirpwatcher import report
    con = sqlite3.connect(tmp_path / "x.db")
    con.execute("CREATE TABLE files (path TEXT, rec_time TEXT, is_song INT, error TEXT)")
    con.execute("CREATE TABLE bouts (path TEXT, onset REAL, offset REAL)")
    rng = np.random.default_rng(2)
    start = dt.date(2026, 7, 1)
    for k in range(8):
        day = start + dt.timedelta(days=k)
        for h in range(7, 21):
            p = f"{day} {h:02d}.wav"
            con.execute("INSERT INTO files VALUES (?,?,1,NULL)", (p, f"{day} {h:02d}:00:00"))
            for j in range(rng.poisson(8)):
                on = rng.uniform(0, 3500)
                con.execute("INSERT INTO bouts VALUES (?,?,?)", (p, on, on + rng.gamma(2, 3)))
    con.commit()
    con.close()

    class Cfg(dict):
        db_path = tmp_path / "x.db"
    cfg = Cfg(alerts={"low_song_p": 0.01})
    out = tmp_path / "reports"
    out.mkdir()
    days = [start + dt.timedelta(days=k) for k in range(8)]
    html = report._model_so_far(cfg, days, 0, out)
    assert "Song so far against the model" in html and "model: p-value" in html and "Jul 08" in html
    assert "day: Jul 01" in html and "day: Jul 08" in html          # every day can be picked
    assert 'class="cwsofar"' in html and "plotly_buttonclicked" in html
    import json
    kept = json.loads((out / report.MODEL_CACHE).read_text(encoding="utf-8"))
    import re
    def same(h):  # the plot's id is new each time
        return re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "id", h)
    assert len(kept) == 8 and same(report._model_so_far(cfg, days, 0, out)) == same(html)  # now from the file
    assert report._model_so_far(cfg, [], 0) == ""


def test_judging_starts_at_the_chosen_share_of_the_usual_day():
    m = _model(np.random.default_rng(8))
    starts = [m.judge_start(f) for f in (0.02, 0.10, 0.30)]
    assert starts[0] < starts[1] < starts[2]
    t = (starts[0] + starts[1]) / 2                  # judged with 2%, not yet with 10%
    assert m.judged_at(t, 0.02) and not m.judged_at(t, 0.10)
    j = sm.judge(m, 0.0, t)
    assert j["p"] is None and "judged from" in j["why"]
    assert sm.judge(m, 0.0, t, 0.02)["p"] < 0.05
    from chirpwatcher.station_report import judge_from
    assert judge_from({}) == sm.JUDGE_FROM and judge_from({"song_judge_from_percent": 5}) == 0.05


def test_alert_curve_is_below_the_band():
    m = _model(np.random.default_rng(9))
    b = m.band(alert_p=0.01)
    i = len(b["mean"]) // 2                          # midday
    assert b["alert"][i] < b["lo"][i] < b["mean"][i] < b["hi"][i]
    M, L, Q = m.at(b["grid_min"][i] * 60)
    assert abs(sm.compound_cdf(b["alert"][i] * 60, M, L, Q, m.a, m.phi) - 0.01) < 0.003
