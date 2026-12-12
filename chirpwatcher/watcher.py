"""The watcher: one process for all birds of a station, one Perch model.

Every poll it looks for new files in every enabled bird's folder, then works
through the backlog in small batches, round-robin across birds and newest
files first, so this morning's recordings of every bird are analysed before
anyone's old backlog. Edits to the station file (a bird added, disabled, a
threshold changed) are picked up at the next poll without a restart; only the
station-wide settings (resources, Perch model, poll interval) need one.

A tool working on one bird (rescore, train, ...) holds that bird's busy.lock;
the watcher skips that bird meanwhile and rebuilds its scorer afterwards.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
import traceback
from pathlib import Path

from chirpwatcher import runtime
from chirpwatcher.station import Station, load_station

CHUNK = 100  # files per batch: new files never wait long behind a backlog


def _db_now(store) -> str:
    return store.con.execute("SELECT datetime('now','localtime')").fetchone()[0]


def days_updated_since(store, since: str, shift_hours: int) -> set:
    rows = store.con.execute(
        "SELECT DISTINCT date(rec_time, ?) FROM files WHERE updated_at >= ? AND rec_time IS NOT NULL",
        (f"-{shift_hours} hours", since)).fetchall()
    return {dt.date.fromisoformat(r[0]) for r in rows if r[0]}


def _print_stats(s: dict, who: str = ""):
    rate = s["files"] / s["seconds"] if s["seconds"] else 0
    print(f"[process] {who}{s['files']} files in {s['seconds']:.0f}s ({rate:.1f}/s): tier1={s['t1']} "
          f"perch={s['t2']} ({s['windows']} windows) gated={s['skipped']} errors={s['errors']}", flush=True)


def config_key(cfg) -> str:
    return json.dumps(dict(cfg), sort_keys=True, default=str)


class BirdRun:
    """One bird inside the watcher: its config, database, parser and processor."""

    def __init__(self, station: Station, bird: dict):
        from chirpwatcher.db import Store
        from chirpwatcher.filenames import FilenameParser
        from chirpwatcher.pipeline import Processor
        self.name = bird["name"]
        self.cfg = station.config_for(bird)
        self.key = config_key(self.cfg)
        self.dir = self.cfg.output_dir
        self.store = Store(self.cfg.db_path)
        self.parser = FilenameParser(self.cfg["filenames"], self.cfg["watch"]["roots"])
        self.proc = Processor(self.cfg, self.store)
        self.pending = 0
        self.paused_for: str | None = None   # a tool holds this bird
        self.bouts_checked = False
        self.error: str | None = None
        self.since = _db_now(self.store)
        self.last_day = self.last_overview = time.time()
        self.last_refine = 0.0
        self.info: dict = {"state": "starting"}
        self.totals = {"files": 0, "errors": 0, "windows": 0, "busy_seconds": 0.0}

    def close(self):
        try:
            self.proc._write_embeddings()
            self.store.commit()
            self.store.close()
        except Exception:
            pass

    def rebuild_scorer(self):
        """After a tool changed the reference/head: score new files with the new one."""
        self.proc.model = self.proc.scorer = None


class CheckGroup:
    """One healthchecks.io check, its watchdog, and the birds whose alerts go to it."""

    def __init__(self, check, pinger, birds: list[str]):
        self.check, self.pinger, self.birds = check, pinger, list(birds)


class Watcher:
    def __init__(self, station_path: str | Path):
        self.path = Path(station_path).resolve()
        self.station = load_station(self.path)
        self.base = self.station.base_config()
        self.out = self.station.root_dir
        self.runs: dict[str, BirdRun] = {}
        self.mtime = 0.0
        self.status = runtime.Status(self.out)
        self.poll = float(self.base["watch"]["poll_seconds"])
        self.last_index = 0.0
        from chirpwatcher import alerts, healthcheck
        problems = alerts.config_problems(self.station)
        if problems:
            sys.exit("The watcher does not start with these alert settings:\n  " + "\n  ".join(problems))
        a = self.base.get("alerts") or {}
        # One healthchecks.io check per distinct URL (each bird its own, else the station's), each
        # with its own watchdog covering only its birds: {url: CheckGroup}. Kept in step with the
        # station file by sync_checks().
        self.checks: dict[str, CheckGroup] = {}
        self.no_check: dict[str, str] = {}      # bird -> why it has no check
        self.unreachable: dict[str, str] = {}   # url -> "cannot reach" message (from its watchdog)
        self.pinging = False                    # watchdogs started (after the first alert check)
        self.alerter = alerts.Alerter(self.out, self._check_for, int(a.get("max_per_hour") or 10),
                                      on_critical_change=self._wake_checks)
        self.stale_sec = float(a.get("stale_minutes") or 30) * 60
        self.health_texts: dict[str, str] = {}  # url -> the ping body, rebuilt with every alert check
        self.health_at = 0.0    # monotonic time of the last alert check
        self.sync_checks()
        self.started = time.time()
        self.last_alerts = 0.0
        self.digest_checked = None

    # ------------------------------------------------------------ config --
    def sync(self, first: bool = False):
        """(Re)load the station file; start, stop or rebuild birds that changed."""
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            return
        if not first and mtime == self.mtime:
            return
        self.mtime = mtime
        if not first:
            try:
                self.station = load_station(self.path)
            except Exception as err:
                print(f"[watch] station file not reloaded ({type(err).__name__}: {err}); keeping the old one")
                return
            print("[watch] station file changed: reloading birds")
        wanted = {b["name"]: b for b in self.station.birds if b.get("enabled", True)}
        for name in list(self.runs):
            r = self.runs[name]
            new = wanted.get(name)
            if new is None or r.error or r.key != config_key(self.station.config_for(new)):
                r.close()
                del self.runs[name]
                if new is None:
                    print(f"[watch] {name}: removed or disabled")
        for name, b in wanted.items():
            if name not in self.runs:
                try:
                    self.runs[name] = BirdRun(self.station, b)
                    roots = ", ".join(self.runs[name].cfg["watch"]["roots"])
                    print(f"[watch] {name}: watching {roots} -> {self.runs[name].dir}")
                except Exception as err:
                    print(f"[watch] {name}: cannot start ({type(err).__name__}: {err})")
                    continue
                if not first:  # changed or added while running: its reports as at a start
                    try:
                        self.start_reports(self.runs[name])
                    except Exception as err:
                        print(f"[watch] {name}: reports: {type(err).__name__}: {err}")
        if not first:
            from chirpwatcher.alerts import config_problems
            for prob in config_problems(self.station):
                print(f"[alerts] warning: {prob}")
        self.sync_checks()

    # ------------------------------------------------------------ checks --
    def sync_checks(self):
        """One check + watchdog per distinct ping URL among the birds; follows station edits."""
        from chirpwatcher import alerts, healthcheck
        groups, self.no_check = alerts.check_groups(self.station)
        a = self.base.get("alerts") or {}
        for url in [u for u in self.checks if u not in groups]:
            g = self.checks.pop(url)
            print(f"[alerts] check of {alerts.check_label(g.birds)}: no bird uses it any more")
            g.pinger.stop(farewell="No bird of this ChirpWatcher station uses this check any more: no further pings.")
            self.unreachable.pop(url, None)
            self.health_texts.pop(url, None)
        for url, birds in groups.items():
            g = self.checks.get(url)
            if g is None:
                check = healthcheck.Check(url)
                pinger = healthcheck.Pinger(
                    check, lambda u=url: self.health(u), lambda u=url: self._critical_of(u),
                    interval_sec=float(a.get("ping_minutes") or 5) * 60,
                    refail_sec=float(a.get("refail_minutes") or 60) * 60,
                    on_unreachable=lambda msg, u=url: self._set_unreachable(u, msg))
                g = self.checks[url] = CheckGroup(check, pinger, birds)
                if self.pinging:
                    print(f"[alerts] new healthchecks.io check for {alerts.check_label(birds)}")
                    pinger.start()
            elif g.birds != birds:
                g.birds = birds
                g.pinger.wake()

    def _critical_of(self, url: str) -> dict:
        g = self.checks.get(url)
        return self.alerter.critical(g.birds) if g else {}

    def _check_for(self, bird: str):
        for g in self.checks.values():
            if bird in g.birds:
                return g.check
        return None

    def _wake_checks(self):
        for g in list(self.checks.values()):
            g.pinger.wake()

    def _set_unreachable(self, url: str, msg: str | None):
        """From a watchdog thread: posts to this check keep failing (msg) or work again (None). The
        next alert check turns it into its birds' check_unreachable alert (local by default)."""
        if msg:
            self.unreachable[url] = msg
        else:
            self.unreachable.pop(url, None)

    # ------------------------------------------------------------- birds --
    def _hold(self, r: BirdRun) -> bool:
        if runtime.try_hold_bird(r.dir, "watcher"):
            if r.paused_for:
                print(f"[watch] {r.name}: {r.paused_for} finished; resuming")
                r.paused_for = None
                r.info["state"] = "idle"
                r.rebuild_scorer()
            return True
        h = runtime.bird_holder(r.dir)
        what = h[1] if h else "another process"
        if r.paused_for != what:
            print(f"[watch] {r.name}: paused while {what} works on it")
        r.paused_for = what
        r.info["state"] = f"paused ({what})"
        return False

    def discover(self, r: BirdRun):
        from chirpwatcher.pipeline import discover
        if not self._hold(r):
            return
        try:
            if not r.bouts_checked:  # databases from before song bouts existed
                from chirpwatcher.segment import missing_bouts, resegment
                if missing_bouts(r.store):
                    print(f"[watch] {r.name}: computing song bouts for files analysed earlier...")
                    res = resegment(r.cfg, r.store, only_missing=True, progress=False)
                    print(f"[watch] {r.name}: {res['bouts']:,} bouts in {res['song_files']:,} song files")
                r.bouts_checked = True
            n = discover(r.cfg, r.store, r.parser)
            r.pending = len(r.store.pending(r.proc.perch_enabled))
            r.info.update(last_scan=runtime._now(), new_files_last_scan=n, pending=r.pending)
            if n:
                print(f"[watch] {dt.datetime.now():%H:%M:%S} {r.name}: {n} new files")
        except Exception as err:
            self._fail(r, err)
        finally:
            runtime.release_bird(r.dir)

    REFINE_IDLE_MINUTES = 10

    def process(self, r: BirdRun) -> int:
        if not r.error and not r.pending and time.time() - r.last_refine >= self.REFINE_IDLE_MINUTES * 60:
            r.last_refine = time.time()
            self.refine(r)
        if r.error or not r.pending or not self._hold(r):
            return 0
        stop = lambda: runtime.stop_requested(self.out)  # noqa: E731

        def on_file(i, n, path):
            self.status.update(state="loading model" if i < 0 else "processing", bird=r.name,
                               current=f"{r.name}: {Path(path).name}" if i >= 0 else path,
                               chunk_progress=f"{max(i, 0)}/{n}")
        try:
            r.info["state"] = "processing"
            self.publish()
            s = r.proc.run(limit=CHUNK, progress=False, should_stop=stop, on_file=on_file)
            r.pending = len(r.store.pending(r.proc.perch_enabled))
            if s["files"]:
                _print_stats(s, f"{r.name}: ")
                for k in ("files", "errors", "windows"):
                    r.totals[k] += s[k]
                r.totals["busy_seconds"] += s["seconds"]
                r.info.update(last_processed=runtime._now(), totals=r.totals,
                              model=getattr(r.proc.scorer, "tag", None))
                self.status.update(force=True, model=getattr(r.proc.model, "name", None),
                                   device=getattr(r.proc.model, "device", None))
            r.info.update(pending=r.pending, state="idle" if not r.pending else "waiting")
            self.reports(r)
            return s["files"]
        except BaseException as err:  # SystemExit from a bad reference folder must not kill the watcher
            if isinstance(err, KeyboardInterrupt):
                raise
            self._fail(r, err)
            return 0
        finally:
            runtime.release_bird(r.dir)

    def refine(self, r: BirdRun):
        """Bout edges of earlier song files (refine.py), between recordings: a few hundred at a time."""
        from chirpwatcher import refine
        if not refine.enabled(r.cfg) or not self._hold(r):
            return
        try:
            r.proc._refine_rest(should_stop=lambda: runtime.stop_requested(self.out), progress=False)
            self.reports(r, catch_up=True)
        except BaseException as err:
            if isinstance(err, KeyboardInterrupt):
                raise
            print(f"[watch] {r.name}: refining bout edges failed: {type(err).__name__}: {err}")
        finally:
            runtime.release_bird(r.dir)

    def _fail(self, r: BirdRun, err: BaseException):
        r.error = f"{type(err).__name__}: {err}"
        r.info["state"] = "error"
        r.info["error"] = r.error
        print(f"[watch] {r.name}: ERROR {r.error} -- fix the settings and save the station file to retry")
        if not isinstance(err, SystemExit):
            traceback.print_exc()

    def reports(self, r: BirdRun, force: bool = False, catch_up: bool = False, overview_too: bool = False):
        """Reports of days with new results (at most every watch.today_report_minutes). force:
        every page. catch_up (starting, stopping): now, but only the days with new results (and the
        overview if there are any, or if overview_too); nothing if the reports are up to date."""
        from chirpwatcher.report import mark_reports, write_reports
        now = time.time()
        w = r.cfg["watch"]
        if not force and not catch_up and now - r.last_day < float(w["today_report_minutes"]) * 60:
            return
        days = days_updated_since(r.store, r.since, int(r.cfg["report"]["day_start_hour"]))
        r.last_day = now
        if not days and not force and not overview_too:
            return
        self.status.update(force=True, state="writing reports", bird=r.name, current=None)
        since = r.since = _db_now(r.store)
        overview = (force or catch_up or overview_too
                    or now - r.last_overview >= float(w["overview_report_minutes"]) * 60)
        try:
            write_reports(r.cfg, r.store, only_days=None if force else days, overview=overview)
        except Exception as err:
            print(f"[watch] {r.name}: report failed: {type(err).__name__}: {err}")
            return
        if days:
            print(f"[watch] {dt.datetime.now():%H:%M:%S} {r.name}: reports updated: "
                  f"{', '.join(str(d) for d in sorted(days))}{' + overview' if overview else ''}")
        r.last_overview = now if overview else r.last_overview
        r.info["last_report"] = runtime._now()
        mark_reports(r.cfg, since)  # every result up to `since` is in now: a restart starts from there
        self.station_index(force=True)

    def start_reports(self, r: BirdRun):
        """When a bird starts: bring its reports up to date with what changed while the watcher was
        off. Every page is rewritten only the first time, or after settings that change the pages;
        after an update of ChirpWatcher just the overview (Rewrite all reports redoes the day pages)."""
        from chirpwatcher import __version__
        from chirpwatcher.report import report_key, reports_state
        st = reports_state(r.cfg)
        index = r.dir / "reports" / "index.html"
        if not st and index.exists():  # reports from before 0.14.3: up to date as of their overview
            t = dt.datetime.fromtimestamp(index.stat().st_mtime) - dt.timedelta(minutes=10)  # (a margin)
            st = {"since": t.isoformat(sep=" ", timespec="seconds"), "key": report_key(r.cfg)}
        why = ("no reports yet" if not st or not index.exists()
               else "settings that change the pages were changed" if st.get("key") != report_key(r.cfg) else None)
        if why:
            print(f"[watch] {r.name}: writing all reports ({why})")
            self.reports(r, force=True)
            return
        r.since = str(st["since"])
        self.reports(r, catch_up=True, overview_too=st.get("version") != __version__)

    def station_index(self, force: bool = False):
        if not force and time.time() - self.last_index < 300:
            return
        from chirpwatcher.station_report import write_station_index
        try:
            write_station_index(self.station)
        except Exception as err:
            print(f"[watch] station page failed: {type(err).__name__}: {err}")
        self.last_index = time.time()

    def check_alerts(self, force: bool = False):
        """Every bird's alerts (about once a minute): new ones are logged and sent, cleared ones too.
        Also rebuilds the watchdog's ping body: the watcher getting here is what "alive" means."""
        if not force and time.time() - self.last_alerts < 60:
            return
        self.last_alerts = time.time()
        from chirpwatcher import __version__, alerts
        from chirpwatcher.station_report import bird_summary
        names, rows = set(), {}
        for b in self.station.birds:
            name = b["name"]
            names.add(name)
            try:
                cfg = self.station.config_for(b)
                cur, note = {}, ""
                if b.get("enabled", True):
                    run = self.runs.get(name)
                    s = bird_summary(cfg)
                    rows[name] = (name, (run.info.get("state") if run and not run.error else "error"), s)
                    cur = alerts.check_bird(cfg, s, run.error if run else "could not start (see log)")
                    note = alerts.song_text(s)
                else:
                    rows[name] = (name, "switched off (not watched)", {})
                for url, g in self.checks.items():
                    if name in g.birds and self.unreachable.get(url):
                        cur["check_unreachable"] = self.unreachable[url]
                self.alerter.update(name, cur, alerts.policy(cfg), note=note)
            except Exception as err:
                print(f"[alerts] {name}: check failed: {type(err).__name__}: {err}")
        self.alerter.keep_only(names)
        up = time.time() - self.started
        self.health_texts = {url: alerts.health_summary(__version__, up, [rows[n] for n in g.birds if n in rows],
                                                        self.alerter.critical(g.birds), self.alerter.standing(g.birds))
                             for url, g in list(self.checks.items())}
        self.health_at = time.monotonic()
        if force:
            self._wake_checks()

    def health(self, url: str):
        """For the watchdog thread of check `url`: (alive, ping body, why not). Alive = the watcher is
        still publishing (its status moved within alerts.stale_minutes) and has checked the alerts
        within that time."""
        now = time.monotonic()
        moved = now - self.status.touched
        checked = now - self.health_at if self.health_at else float("inf")
        if moved > self.stale_sec:
            return False, "", (f"the watcher has not published its status for {moved / 60:.0f} min "
                               f"(frozen, or stopping)",)
        text = self.health_texts.get(url)
        if checked > self.stale_sec or text is None:
            return False, "", (("the alerts have not been checked yet" if not self.health_at or text is None else
                                f"the alerts have not been checked for {checked / 60:.0f} min"),)
        return True, text, ()

    def healthcheck_state(self) -> dict:
        """What each check is doing, for status.json and the GUI: the checks by their birds, and the
        birds without one. Never a URL."""
        checks = []
        for g in list(self.checks.values()):
            c, p = g.check, g.pinger
            checks.append({"birds": list(g.birds), "last": p.last, "critical": sorted(self.alerter.critical(g.birds)),
                           "last_post_ok": c.last_ok, "last_post": c.last_kind, "last_detail": c.last_detail,
                           "last_post_at": dt.datetime.fromtimestamp(c.last_at).isoformat(sep=" ", timespec="seconds")
                           if c.last_at else None, "stats": dict(c.stats)})
        return {"checks": checks, "no_check": dict(self.no_check)}

    def daily_digest(self):
        """Once a day ends: write (and send) its digest."""
        if not (self.base.get("digest") or {}).get("enabled", True):
            return
        from chirpwatcher import digest
        day = digest.due_day(self.base)
        if self.digest_checked == day:
            return
        self.digest_checked = day
        if (self.out / "digests" / f"{day}.html").exists():
            return
        try:
            p = digest.write(self.station, day)
            text = (p.with_suffix(".txt")).read_text(encoding="utf-8")
            used = digest.send(self.base, day, text, p.read_text(encoding="utf-8"), station=self.station)
            print(f"[digest] {p}" + (f" (sent: {', '.join(used)})" if used else ""))
        except Exception as err:
            print(f"[digest] failed: {type(err).__name__}: {err}")

    def publish(self, **fields):
        birds = {}
        for b in self.station.birds:
            name = b["name"]
            if name in self.runs:
                birds[name] = dict(self.runs[name].info, output=str(self.runs[name].dir))
            elif not b.get("enabled", True):
                birds[name] = {"state": "disabled"}
            else:
                birds[name] = {"state": "error", "error": "could not start (see log)"}
        total = {k: sum(r.totals[k] for r in self.runs.values()) for k in ("files", "errors", "windows",
                                                                           "busy_seconds")}
        self.status.update(force=True, birds=birds, totals=total,
                           pending=sum(r.pending for r in self.runs.values()),
                           healthcheck=self.healthcheck_state(), **fields)

    # -------------------------------------------------------------- loop --
    def run(self):
        runtime.acquire_lock(self.out)
        stop = lambda: runtime.stop_requested(self.out)  # noqa: E731
        self.sync(first=True)
        print(f"[watch] station {self.path.name}: {len(self.runs)} birds, checking every {self.poll:.0f}s; "
              f"Ctrl+C or the GUI to stop")
        self.status.update(force=True, state="starting", config=str(self.path), poll_seconds=self.poll,
                           threads=self.base["resources"]["max_threads"], station=True)
        self.check_alerts(force=True)
        from chirpwatcher.alerts import check_label
        for g in self.checks.values():
            print(f"[alerts] healthchecks.io check of {check_label(g.birds)}: 'all is well' every "
                  f"{g.pinger.interval / 60:.0f} min while the watcher runs and nothing critical stands for those "
                  f"birds; their critical alerts take it down at once")
            g.pinger.start()
        self.pinging = True
        for name, why in self.no_check.items():
            print(f"[alerts] {name}: no healthchecks.io check ({why}): its alerts stay on this PC "
                  f"(alerts.log, the GUI, the station page)")
        for r in self.runs.values():
            if stop():
                break
            self.start_reports(r)
            self.check_alerts()
        self.station_index(force=True)
        try:
            while not stop():
                self.sync()
                self.publish(state="scanning folders", current=None, bird=None)
                for r in list(self.runs.values()):
                    if stop():
                        break
                    if not r.error:
                        self.discover(r)
                self.publish(last_scan=runtime._now())
                while not stop():
                    done = 0
                    for r in list(self.runs.values()):  # round-robin: one batch per bird per pass
                        if stop():
                            break
                        done += self.process(r)
                        self.publish()
                    if not done:
                        break
                    self.check_alerts()  # a backlog can take hours: alerts and the watchdog go on
                    for r in list(self.runs.values()):  # files that arrived during the backlog
                        if not r.error and not stop():
                            self.discover(r)
                for r in self.runs.values():
                    self.reports(r)
                self.check_alerts()
                self.daily_digest()
                self.station_index()
                self.publish(state="idle", current=None, bird=None, chunk_progress=None)
                t_wake = time.time() + self.poll
                while time.time() < t_wake and not stop():
                    time.sleep(0.5)
            print("[watch] stop requested")
        except KeyboardInterrupt:
            print("\n[watch] interrupted")
        finally:
            # Out-of-date reports are brought up to date (only the days with new results), unless the
            # stop said "now": then the next start (or `chirpwatcher report`) writes them.
            catch_up = runtime.stop_wants_reports(self.out)
            self.status.update(force=True, state="stopping: updating reports" if catch_up else "stopping",
                               current=None)
            if not catch_up:
                print("[watch] stopping without updating reports (the next start updates them)")
            for r in self.runs.values():
                if catch_up and not runtime.stop_wants_reports(self.out):  # "Skip reports" meanwhile
                    catch_up = False
                    print("[watch] skipping the remaining reports (the next start updates them)")
                if catch_up and runtime.try_hold_bird(r.dir, "watcher"):  # a tool holding it writes its own
                    try:
                        self.reports(r, catch_up=True)
                    except Exception as err:
                        print(f"[watch] {r.name}: {type(err).__name__}: {err}")
                    r.close()
                    runtime.release_bird(r.dir)
                else:
                    r.close()
            crashed = sys.exc_info()[0]
            for g in list(self.checks.values()):
                g.check.flush()  # the alerts already queued for the check go out first
                g.pinger.stop(farewell=f"ChirpWatcher stopped ({crashed.__name__})." if crashed else
                              "ChirpWatcher stopped cleanly. No pings until it is started again (pause the "
                              "check on healthchecks.io for a planned stop).")
            self.publish(state="stopped", stopped=runtime._now())
            runtime.clear_stop(self.out)
            runtime.release_lock(self.out)
            self.station_index(force=True)  # after the lock: the page shows "not running"
            print("[watch] stopped")


def watch(station_path):
    Watcher(station_path).run()
