"""Command line: scan | watch | report | train | sample | benchmark."""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
import sys
import time
from pathlib import Path

from chirpwatcher import resources
from chirpwatcher.config import load_config


def _setup(args):
    cfg = load_config(args.config)
    resources.apply(cfg)  # before numpy/TensorFlow start their thread pools
    if not cfg["watch"]["roots"] and args.cmd in ("scan", "watch"):
        sys.exit("No watch.roots configured.")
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
    store, parser = _open(cfg)
    proc = Processor(cfg, store)
    poll = float(cfg["watch"]["poll_seconds"])
    report_every = float(cfg["watch"]["report_every_minutes"]) * 60
    last_report = 0.0
    dirty_days: set = set()
    print(f"[watch] watching {cfg['watch']['roots']} every {poll:.0f}s; Ctrl+C to stop")
    try:
        while True:
            n = discover(cfg, store, parser)
            if n:
                print(f"[watch] {dt.datetime.now():%H:%M:%S} {n} new files")
            # Process in chunks so reports refresh during a long backlog.
            while True:
                s = proc.run(limit=500, progress=False)
                if s["files"]:
                    _print_stats(s)
                    dirty_days.add(None)
                if s["files"] < 500 or time.time() - last_report > report_every:
                    break
            if dirty_days and time.time() - last_report > report_every:
                today = (dt.datetime.now() - dt.timedelta(hours=int(cfg["report"]["day_start_hour"]))).date()
                yesterday = today - dt.timedelta(days=1)
                # A full rewrite only on the first pass; then just recent days + overview.
                write_reports(cfg, store, only_days=None if last_report == 0 else {today, yesterday})
                print(f"[watch] {dt.datetime.now():%H:%M:%S} reports updated")
                last_report, dirty_days = time.time(), set()
            time.sleep(poll)
    except KeyboardInterrupt:
        print("\n[watch] stopping; writing reports")
        write_reports(cfg, store)


def cmd_report(args):
    cfg = load_config(args.config)
    from chirpwatcher.report import write_reports
    store, _ = _open(cfg)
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
    cfg = load_config(args.config)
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
    p = add("train", cmd_train, "train a song/not-song head from labelled folders")
    p.add_argument("--song", nargs="+", required=True)
    p.add_argument("--not-song", nargs="+", required=True)
    p = add("sample", cmd_sample, "copy files to label, spread over the song-score range")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--out", default="labels")
    p = add("benchmark", cmd_benchmark, "time Perch inference on this machine")
    p.add_argument("--windows", type=int, default=128)

    args = ap.parse_args(argv)
    args.fn(args)
    return 0
