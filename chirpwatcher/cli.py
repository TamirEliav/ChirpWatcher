"""Command line: scan | watch | report | train | sample | benchmark."""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
import sys
import time
from pathlib import Path

from chirpwatcher import resources, runtime
from chirpwatcher.config import load_config


def _setup(args):
    cfg = load_config(args.config)
    runtime.tee_to_log(cfg.output_dir)
    print(f"[{args.cmd}] config {cfg.path}")
    resources.apply(cfg)  # before numpy/TensorFlow start their thread pools
    if not cfg["watch"]["roots"] and args.cmd in ("scan", "watch"):
        sys.exit("No watch.roots configured.")
    if args.cmd in ("scan", "train", "rescore") or getattr(args, "redo_perch", False):
        pid = runtime.running_watcher(cfg.output_dir)
        if pid:
            sys.exit(f"A watcher (PID {pid}) is running on {cfg.output_dir}; stop it first.")
    return cfg


def _open(cfg):
    from chirpwatcher.db import Store
    from chirpwatcher.filenames import FilenameParser
    return Store(cfg.db_path), FilenameParser(cfg["filenames"], cfg["watch"]["roots"])


def _print_stats(s: dict):
    rate = s["files"] / s["seconds"] if s["seconds"] else 0
    print(f"[process] {s['files']} files in {s['seconds']:.0f}s ({rate:.1f}/s): tier1={s['t1']} "
          f"perch={s['t2']} ({s['windows']} windows) gated={s['skipped']} errors={s['errors']}")


def cmd_scan(args):
    cfg = _setup(args)
    from chirpwatcher.pipeline import Processor, discover
    from chirpwatcher.report import write_reports
    store, parser = _open(cfg)
    if args.redo_perch:
        store.reset_t2()
    t0 = time.time()
    n = discover(cfg, store, parser)
    print(f"[scan] {n} new/changed files registered in {time.time() - t0:.1f}s")
    _print_stats(Processor(cfg, store).run(limit=args.limit))
    if not args.no_report:
        print(f"[report] {write_reports(cfg, store) / 'index.html'}")


def cmd_watch(args):
    cfg = _setup(args)
    from chirpwatcher.pipeline import Processor, discover
    from chirpwatcher.report import write_reports
    out = cfg.output_dir
    runtime.acquire_lock(out)
    store, parser = _open(cfg)
    proc = Processor(cfg, store)
    w = cfg["watch"]
    poll = float(w["poll_seconds"])
    day_every = float(w["today_report_minutes"]) * 60
    overview_every = float(w["overview_report_minutes"]) * 60
    shift = int(cfg["report"]["day_start_hour"])
    chunk = 100  # small chunks: new files never wait long behind a backlog

    status = runtime.Status(out)
    stop = lambda: runtime.stop_requested(out)  # noqa: E731
    totals = {"files": 0, "errors": 0, "windows": 0, "busy_seconds": 0.0}

    def on_file(i, n, path):
        status.update(state="loading model" if i < 0 else "processing",
                      current=Path(path).name if i >= 0 else path, chunk_progress=f"{max(i, 0)}/{n}")

    print(f"[watch] watching {w['roots']} every {poll:.0f}s; Ctrl+C or the GUI to stop")
    status.update(force=True, state="starting", config=str(cfg.path), roots=w["roots"],
                  poll_seconds=poll, threads=cfg["resources"]["max_threads"])
    write_reports(cfg, store)
    last_day = last_overview = time.time()
    since = _db_now(store)  # files updated after this need their day page rewritten
    try:
        while not stop():
            status.update(state="scanning folders", current=None)
            n = discover(cfg, store, parser)
            if n:
                print(f"[watch] {dt.datetime.now():%H:%M:%S} {n} new files")
            status.update(force=True, last_scan=runtime._now(), new_files_last_scan=n,
                          pending=len(store.pending(proc.perch_enabled)))
            while not stop():
                s = proc.run(limit=chunk, progress=False, should_stop=stop, on_file=on_file)
                if s["files"]:
                    _print_stats(s)
                    for k in ("files", "errors", "windows"):
                        totals[k] += s[k]
                    totals["busy_seconds"] += s["seconds"]
                    status.update(force=True, totals=totals, last_processed=runtime._now(),
                                  pending=len(store.pending(proc.perch_enabled)),
                                  model=getattr(proc.scorer, "tag", None),
                                  device=getattr(proc.model, "device", None))
                now = time.time()
                if now - last_day >= day_every:
                    days = _days_updated_since(store, since, shift)
                    if days:
                        status.update(force=True, state="writing reports", current=None)
                        since = _db_now(store)
                        overview = now - last_overview >= overview_every
                        write_reports(cfg, store, only_days=days, overview=overview)
                        print(f"[watch] {dt.datetime.now():%H:%M:%S} reports updated: "
                              f"{', '.join(str(d) for d in sorted(days))}{' + overview' if overview else ''}")
                        status.update(force=True, last_report=runtime._now())
                        last_overview = now if overview else last_overview
                    last_day = now
                if s["files"] < chunk:
                    break
                n = discover(cfg, store, parser)  # pick up files that arrived during the backlog
            status.update(force=True, state="idle", current=None, chunk_progress=None)
            t_wake = time.time() + poll
            while time.time() < t_wake and not stop():
                time.sleep(0.5)
        print("[watch] stop requested")
    except KeyboardInterrupt:
        print("\n[watch] interrupted")
    finally:
        status.update(force=True, state="stopping: writing reports", current=None)
        write_reports(cfg, store)
        status.update(force=True, state="stopped", stopped=runtime._now())
        runtime.clear_stop(out)
        runtime.release_lock(out)
        print("[watch] stopped")


def _db_now(store) -> str:
    return store.con.execute("SELECT datetime('now','localtime')").fetchone()[0]


def _days_updated_since(store, since: str, shift_hours: int) -> set:
    rows = store.con.execute(
        "SELECT DISTINCT date(rec_time, ?) FROM files WHERE updated_at >= ? AND rec_time IS NOT NULL",
        (f"-{shift_hours} hours", since)).fetchall()
    return {dt.date.fromisoformat(r[0]) for r in rows if r[0]}


def cmd_rescore(args):
    cfg = _setup(args)
    from chirpwatcher.report import write_reports
    from chirpwatcher.rescore import rescore
    store, _ = _open(cfg)
    t0 = time.time()
    r = rescore(cfg, store)
    print(f"[rescore] {r['files']} files re-scored with {r['method']} (threshold {r['threshold']}) in "
          f"{time.time() - t0:.0f}s; {r['unscored']} without a reference; "
          f"{r['no_embeddings']} without stored embeddings (need scan --redo-perch)")
    print(f"[report] {write_reports(cfg, store) / 'index.html'}")


def cmd_starter(args):
    cfg = _setup(args)
    from chirpwatcher.starter import starter_reference
    store, _ = _open(cfg)
    for r in starter_reference(cfg, store, args.source, args.clips, like=args.like, replace=args.replace):
        if "skipped" in r:
            print(f"[starter] {r['source']}: skipped, {r['skipped']}")
            continue
        lo, hi = r["sim_range"]
        print(f"[starter] {r['source']}: {r['clips']} clips (similarity {lo:.2f}-{hi:.2f}) from "
              f"{r['windows']} windows -> {r['folder']}")
    print("Listen to the clips, delete the ones that are not song, then follow README.txt in each folder.")


def cmd_gui(args):
    from chirpwatcher.gui.main import main as gui_main
    sys.exit(gui_main(args.config if Path(args.config).exists() else None))


def cmd_report(args):
    cfg = _setup(args)
    from chirpwatcher.report import write_reports
    store, _ = _open(cfg)
    print(f"[report] {write_reports(cfg, store) / 'index.html'}")


def cmd_rethreshold(args):
    cfg = _setup(args)
    from chirpwatcher.report import _threshold, write_reports
    store, _ = _open(cfg)
    thr = args.threshold if args.threshold is not None else _threshold(cfg, store.files_df())
    n = store.rethreshold(thr)
    print(f"[rethreshold] {n} files re-flagged at song threshold {thr}")
    if args.threshold is not None and cfg["song"].get("threshold") != args.threshold:
        print(f"  note: set song.threshold: {args.threshold} in the config so new files use it too")
    print(f"[report] {write_reports(cfg, store) / 'index.html'}")


def _clip_embeddings(cfg, model, folder: Path):
    import numpy as np
    from chirpwatcher import audio
    from chirpwatcher.perch import SAMPLE_RATE, frame
    embs = []
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".wav", ".flac"))
    for p in files:
        x, sr = audio.load_mono(p, cfg["perch"]["channel"])
        wins, _ = frame(audio.resample(x, sr, SAMPLE_RATE), cfg["perch"]["window_seconds"],
                        cfg["perch"]["hop_seconds"])
        e, _ = model.infer(wins)
        embs.append(e)
    return (np.concatenate(embs) if embs else np.zeros((0, 1))), len(files)


def cmd_train(args):
    """Fit a song / not-song head on Perch embeddings of labelled clips.

    Clips should be short (<= ~5 s) and contain only what their folder says;
    longer files are cut into 5 s windows that all inherit the folder label.
    """
    cfg = _setup(args)
    import joblib
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from chirpwatcher.perch import PerchModel

    model = PerchModel(cfg["perch"]["model"], cfg["resources"]["device"])
    X, y = [], []
    for label, folders in ((1, args.song), (0, args.not_song)):
        for f in folders:
            e, nfiles = _clip_embeddings(cfg, model, Path(f))
            print(f"[train] {'song' if label else 'not-song'}: {nfiles} files, {len(e)} windows from {f}")
            X.append(e)
            y.append(np.full(len(e), label))
    X, y = np.concatenate(X), np.concatenate(y)
    if len(set(y)) < 2:
        sys.exit("Need examples of both classes.")
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
    k = min(5, int(min((y == 0).sum(), (y == 1).sum())))
    if k >= 2:
        acc = cross_val_score(clf, X, y, cv=k, scoring="balanced_accuracy")
        print(f"[train] {k}-fold balanced accuracy: {acc.mean():.3f} +/- {acc.std():.3f}")
    clf.fit(X, y)
    cfg.head_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, cfg.head_path)
    print(f"[train] saved {cfg.head_path}. Re-score existing files with: chirpwatcher scan -c ... --redo-perch")


def cmd_sample(args):
    """Copy files for labelling into <out>/to_label, spread over the score range."""
    cfg = _setup(args)
    import numpy as np
    store, _ = _open(cfg)
    df = store.files_df()
    df = df[(df["t2_done"] == 1) & (df["t2_skipped"] != 1)]
    if df.empty:
        sys.exit("No Perch-analysed files yet; run scan first.")
    df = df.sort_values("song_score_max")
    idx = np.unique(np.linspace(0, len(df) - 1, min(args.n, len(df))).astype(int))
    out = Path(args.out)
    for sub in ("to_label", "song", "not_song"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for _, r in df.iloc[idx].iterrows():
        src = Path(r["path"])
        shutil.copy2(src, out / "to_label" / f"{r['song_score_max']:.2f}__{src.name}")
    print(f"[sample] copied {len(idx)} files to {out / 'to_label'}.\n"
          f"Move each into {out / 'song'} or {out / 'not_song'} (delete unclear ones), then run:\n"
          f"  chirpwatcher train -c {args.config} --song {out / 'song'} --not-song {out / 'not_song'}")


def cmd_benchmark(args):
    cfg = _setup(args)
    import numpy as np
    from chirpwatcher.perch import PerchModel
    t0 = time.time()
    m = PerchModel(cfg["perch"]["model"], cfg["resources"]["device"])
    print(f"model {m.name} on {m.device}: load {time.time() - t0:.1f}s, {len(m.labels)} labels")
    bs = int(cfg["perch"]["batch_size"])
    x = (np.random.default_rng(0).standard_normal((bs, m.window)) * 0.01).astype(np.float32)
    m.infer(x)  # warm-up / tracing
    t0 = time.time()
    reps = max(1, args.windows // bs)
    for _ in range(reps):
        m.infer(x)
    per = (time.time() - t0) / (reps * bs)
    print(f"{per * 1000:.1f} ms per 5 s window with {cfg['resources']['max_threads']} threads "
          f"-> {5 / per:.0f}x real time ({3600 / 5 * per:.1f} s per hour of audio)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="chirpwatcher", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("-c", "--config", default="config.yaml")
        p.set_defaults(fn=fn)
        return p

    p = add("scan", cmd_scan, "process everything new once, then write reports")
    p.add_argument("--limit", type=int, default=None, help="process at most N files")
    p.add_argument("--no-report", action="store_true")
    p.add_argument("--redo-perch", action="store_true", help="re-run Perch scoring on all files")
    add("watch", cmd_watch, "keep watching the folders and update reports")
    add("report", cmd_report, "rewrite the HTML reports from the database")
    add("rescore", cmd_rescore, "re-score song from stored embeddings after changing references (no Perch run)")
    p = add("rethreshold", cmd_rethreshold, "re-flag song files from stored scores (fast, no Perch)")
    p.add_argument("--threshold", type=float, default=None, help="default: config / method default")
    p = add("train", cmd_train, "train a song/not-song head from labelled folders")
    p.add_argument("--song", nargs="+", required=True)
    p.add_argument("--not-song", nargs="+", required=True)
    p = add("sample", cmd_sample, "copy files to label, spread over the song-score range")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--out", default="labels")
    p = add("benchmark", cmd_benchmark, "time Perch inference on this machine")
    p.add_argument("--windows", type=int, default=128)
    p = add("starter-reference", cmd_starter,
            "for a bird without reference songs: export its most song-like clips to review")
    p.add_argument("--source", default=None, help="bird/box id (default: every bird)")
    p.add_argument("--clips", type=int, default=40)
    p.add_argument("--like", nargs="+", default=None, help="song example file(s)/folder(s) to seed from")
    p.add_argument("--replace", action="store_true", help="overwrite an existing clips folder")
    add("gui", cmd_gui, "open the control panel (settings, watcher control, tools)")

    args = ap.parse_args(argv)
    args.fn(args)
    return 0
