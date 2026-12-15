"""ChirpWatcher command line.

Works on a station file (several birds; see station.example.yaml) or on a
plain single-bird config. Per-bird commands take --bird NAME (repeat it, or
give a comma-separated list); without it they run on every enabled bird.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

from chirpwatcher import resources, runtime
from chirpwatcher.station import (SPECIES, Station, check_bird, bird_from_config, is_station_file, load_station,
                                  species_labels)


# ------------------------------------------------------------------ setup --
def _path(args) -> str:
    if args.config:
        return args.config
    for cand in ("station.yaml", "config.yaml"):
        if Path(cand).exists():
            return cand
    return "station.yaml"


def _setup(args, need_birds: bool = True):
    """Load the station, start the log, apply CPU limits. Returns (station, [(bird, cfg)])."""
    path = _path(args)
    if not Path(path).exists():
        sys.exit(f"{path} not found. Create a station with: chirpwatcher add-bird -c station.yaml "
                 f"--name NAME --root FOLDER --species \"zebra finch\"")
    st = load_station(path)
    birds = st.select(getattr(args, "bird", None)) if need_birds else []
    if need_birds and not birds:
        sys.exit("No enabled birds in the station (add one with add-bird, or enable one with edit-bird).")
    log_dir = st.bird_dir(birds[0]) if len(birds) == 1 and st.legacy is None else st.root_dir
    runtime.tee_to_log(log_dir)
    print(f"[{args.cmd}] {'config' if st.legacy is not None else 'station'} {st.path}"
          + (f"; birds: {', '.join(b['name'] for b in birds)}" if birds and st.legacy is None else ""))
    resources.apply(st.base_config())  # before numpy/TensorFlow start their thread pools
    return st, [(b, st.config_for(b)) for b in birds]


def _one(st: Station, birds, cmd: str):
    if len(birds) != 1:
        sys.exit(f"{cmd} works on one bird at a time: add --bird NAME (one of {st.names()})")
    return birds[0]


def _open(cfg):
    from chirpwatcher.db import Store
    from chirpwatcher.filenames import FilenameParser
    return Store(cfg.db_path), FilenameParser(cfg["filenames"], cfg["watch"]["roots"])


def _who(cfg) -> str:
    return f"{cfg.bird}: " if cfg.bird else ""


def _station_page(st: Station):
    if st.legacy is None:
        from chirpwatcher.station_report import write_station_index
        print(f"[report] {write_station_index(st)}")


# --------------------------------------------------------------- analysis --
def cmd_scan(args):
    st, birds = _setup(args)
    from chirpwatcher.pipeline import Processor, discover
    from chirpwatcher.report import write_reports
    from chirpwatcher.watcher import _print_stats
    for b, cfg in birds:
        with runtime.hold_bird(cfg.output_dir, "scan"):
            store, parser = _open(cfg)
            if args.redo_perch:
                store.reset_t2()
            t0 = time.time()
            n = discover(cfg, store, parser)
            print(f"[scan] {_who(cfg)}{n} new/changed files registered in {time.time() - t0:.1f}s")
            from chirpwatcher.rescore import requeue_missing_embeddings
            k = requeue_missing_embeddings(cfg, store)
            if k:
                print(f"[scan] {_who(cfg)}{k} scored files had no stored embeddings; re-queued for Perch")
            _print_stats(Processor(cfg, store).run(limit=args.limit), _who(cfg))
            _bouts(cfg, store, only_missing=True)
            if not args.no_report:
                print(f"[report] {write_reports(cfg, store) / 'index.html'}")
            store.close()
    if not args.no_report:
        _station_page(st)


def cmd_watch(args):
    path = _path(args)
    st, _ = _setup(args, need_birds=False)
    if not any(b.get("enabled", True) for b in st.birds):
        sys.exit("No enabled birds in the station.")
    if st.legacy is not None and not st.legacy["watch"]["roots"]:
        sys.exit("No watch.roots configured.")
    from chirpwatcher.watcher import watch
    watch(path)


def cmd_report(args):
    st, birds = _setup(args)
    from chirpwatcher.report import write_reports
    for b, cfg in birds:
        store, _ = _open(cfg)
        print(f"[report] {_who(cfg)}{write_reports(cfg, store) / 'index.html'}")
        store.close()
    _station_page(st)


def cmd_map(args):
    """Rebuild the sound map now, then rewrite the reports."""
    st, birds = _setup(args)
    from chirpwatcher import embedmap
    from chirpwatcher.report import write_reports
    for b, cfg in birds:
        store, _ = _open(cfg)
        if args.points:
            cfg["map"]["max_points"] = int(args.points)
        print(f"[map] {_who(cfg)}building")
        if embedmap.build(cfg, store) is not None and not args.no_report:
            print(f"[report] {_who(cfg)}{write_reports(cfg, store) / 'index.html'}#map")
        store.close()


def cmd_embed_reference(args):
    """Embed the reference clips that have no stored Perch embeddings yet (kept next to them)."""
    st, birds = _setup(args)
    from chirpwatcher import refclips
    from chirpwatcher.perch import shared_model
    for b, cfg in birds:
        files = refclips.reference_files(cfg)
        have = refclips.stored(cfg, files)
        store, _ = _open(cfg)
        try:  # clips that are exactly an analysed window: its stored embedding
            have.update(refclips.fill_from_windows(cfg, files, refclips.recordings_by_stem(store.con), have))
        finally:
            store.close()
        todo = [f for f in files if f not in have]
        print(f"[embed-reference] {_who(cfg)}{len(files)} reference clips, {len(todo)} without embeddings")
        if todo:
            model = shared_model(cfg["perch"]["model"], cfg["resources"]["device"], cfg["resources"].get("wsl"))
            refclips.file_embeddings(cfg, model, todo)
            left = len(todo) - len(refclips.stored(cfg, todo))
            print(f"[embed-reference] {_who(cfg)}done" + (f"; {left} could not be stored" if left else ""))


def cmd_bout_map(args):
    """Build the bout map (song bouts, one dot each; Perch on bouts not embedded yet), then rewrite the reports."""
    st, birds = _setup(args)
    from chirpwatcher import boutmap
    from chirpwatcher.report import write_reports
    for b, cfg in birds:
        store, _ = _open(cfg)
        if args.points:
            cfg["map"]["bout_max_points"] = int(args.points)
        if args.embedding:
            cfg["map"]["bout_embedding"] = args.embedding
        print(f"[bout-map] {_who(cfg)}building")
        if boutmap.build(cfg, store) is not None and not args.no_report:
            print(f"[report] {_who(cfg)}{write_reports(cfg, store) / 'index.html'}#bout-map")
        store.close()


def cmd_species(args):
    """Create (empty) species song libraries for the birds and list them."""
    st, birds = _setup(args)
    from chirpwatcher.song import ensure_species_folder, species_files
    for b, cfg in birds:
        f = ensure_species_folder(cfg)
        if f is None:
            print(f"[species] {_who(cfg)}no species set")
        else:
            print(f"[species] {_who(cfg)}{f}: {len(species_files(cfg))} song files")


def cmd_rescore(args):
    st, birds = _setup(args)
    from chirpwatcher.report import write_reports
    from chirpwatcher.rescore import rescore
    for b, cfg in birds:
        with runtime.hold_bird(cfg.output_dir, "rescore"):
            store, _ = _open(cfg)
            t0 = time.time()
            try:
                r = rescore(cfg, store)
            except SystemExit as e:
                print(f"[rescore] {_who(cfg)}skipped: {e}")
                continue
            print(f"[rescore] {_who(cfg)}{r['files']} files re-scored with {r['method']} (threshold "
                  f"{r['threshold']}) in {time.time() - t0:.0f}s; {r['unscored']} without a reference; "
                  f"{r['no_embeddings']} without stored embeddings (need scan --redo-perch)")
            _bouts(cfg, store, threshold=r["threshold"])
            print(f"[report] {write_reports(cfg, store) / 'index.html'}")
            store.close()
    _station_page(st)


def cmd_rethreshold(args):
    st, birds = _setup(args)
    from chirpwatcher.report import _threshold, write_reports
    for b, cfg in birds:
        with runtime.hold_bird(cfg.output_dir, "rethreshold"):
            store, _ = _open(cfg)
            thr = args.threshold if args.threshold is not None else _threshold(cfg, store.files_df())
            n = store.rethreshold(thr)
            print(f"[rethreshold] {_who(cfg)}{n} files re-flagged at song threshold {thr}")
            _bouts(cfg, store, threshold=thr)
            print(f"[report] {write_reports(cfg, store) / 'index.html'}")
            store.close()
        if args.threshold is not None and args.save and st.legacy is None:
            b["threshold"] = args.threshold
        elif args.threshold is not None and cfg["song"].get("threshold") != args.threshold:
            where = (f"threshold: {args.threshold} for bird {b['name']} (or add --save)" if st.legacy is None
                     else f"song.threshold: {args.threshold} in the config")
            print(f"  note: set {where} so new files use it too")
    if args.save and args.threshold is not None and st.legacy is None:
        st.save()
        print(f"[rethreshold] saved threshold {args.threshold} in {st.path}")
    _station_page(st)


def cmd_starter(args):
    st, birds = _setup(args)
    from chirpwatcher.starter import starter_reference
    for b, cfg in birds:
        with runtime.hold_bird(cfg.output_dir, "starter-reference"):
            store, _ = _open(cfg)
            for r in starter_reference(cfg, store, args.source, args.clips, like=args.like, replace=args.replace):
                if "skipped" in r:
                    print(f"[starter] {_who(cfg)}{r['source']}: skipped, {r['skipped']}")
                    continue
                lo, hi = r["sim_range"]
                print(f"[starter] {_who(cfg)}{r['source']}: {r['clips']} clips (similarity {lo:.2f}-{hi:.2f}) "
                      f"from {r['windows']} windows -> {r['folder']}")
            store.close()
    print("Listen to the clips, delete the ones that are not song, then follow README.txt in each folder.")


def _refiner(cfg, store):
    """A refine.Refiner with Perch loaded, or None (refinement off, or no song reference)."""
    from chirpwatcher import refine
    if not refine.enabled(cfg):
        return None
    from chirpwatcher.perch import shared_model
    from chirpwatcher.song import SongScorer
    model = shared_model(cfg["perch"]["model"], cfg["resources"]["device"], cfg["resources"].get("wsl"))
    try:
        scorer = SongScorer(cfg, model)
    except SystemExit as e:
        print(f"[refine] {_who(cfg)}bout edges not refined: {e}")
        return None
    return refine.Refiner(cfg, store, model, scorer)


def _bouts(cfg, store, only_missing: bool = False, threshold=None):
    from chirpwatcher.segment import missing_bouts, resegment
    if only_missing and not missing_bouts(store):
        return
    r = resegment(cfg, store, only_missing=only_missing, threshold=threshold, refiner=_refiner(cfg, store))
    print(f"[bouts] {_who(cfg)}{r['bouts']:,} song bouts in {r['song_files']:,} song files "
          f"(threshold {r['threshold']}) in {r['seconds']:.0f}s" + (f"; {r['errors']} unreadable" if r["errors"] else "")
          + (f"; {r['joined']:,} run on into the next recording and count once" if r.get("joined") else "")
          + (f"; edges refined (song >= {r['refine_thr']:.3f}"
             + (f", intro notes from {r['refine_lo']:.3f}" if r["refine_lo"] is not None else "")
             + f", {r['perch']:,} Perch inputs)" if r.get("refined") else ""))


def cmd_bouts(args):
    st, birds = _setup(args)
    from chirpwatcher.report import write_reports
    for b, cfg in birds:
        with runtime.hold_bird(cfg.output_dir, "bouts"):
            store, _ = _open(cfg)
            _bouts(cfg, store, only_missing=args.missing)
            print(f"[report] {write_reports(cfg, store) / 'index.html'}")
            store.close()
    _station_page(st)


def _clip_embeddings(cfg, model, folder: Path):
    import numpy as np
    from chirpwatcher import audio
    from chirpwatcher.perch import SAMPLE_RATE, frame
    embs = []
    from chirpwatcher import archives
    files = sorted(Path(v) for v, _, _ in archives.walk(folder, (".wav", ".flac")))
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
    With --from-scores the bird's own stored windows are used as examples, labelled
    by its song reference (sure song vs sure not-song); clip folders can be added.
    """
    if not args.from_scores and not (args.song and args.not_song):
        sys.exit("Give --song and --not-song folders, or --from-scores (or both).")
    st, birds = _setup(args)
    _, cfg = _one(st, birds, "train")
    import joblib
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from chirpwatcher.perch import shared_model

    with runtime.hold_bird(cfg.output_dir, "train"):
        model = shared_model(cfg["perch"]["model"], cfg["resources"]["device"], cfg["resources"].get("wsl"))
        X, y = [], []
        if args.from_scores:
            from chirpwatcher.rescore import reference_labels
            from chirpwatcher.song import SongScorer
            ref = cfg["song"]["reference"]
            from chirpwatcher.song import species_files
            if not (ref.get("default") or ref.get("by_source") or species_files(cfg)):
                sys.exit("--from-scores needs a song reference for this bird (its own song clips, or songs "
                         "in the species library).")
            method = cfg["song"]["method"]
            cfg["song"]["method"] = "reference"
            try:
                scorer = SongScorer(cfg, model)
            finally:
                cfg["song"]["method"] = method
            store, _ = _open(cfg)
            e, lab, info = reference_labels(cfg, store, scorer, args.song_above, args.not_song_below,
                                            args.max_not_song)
            store.close()
            print(f"[train] from the reference scores of {info['windows']:,} windows: "
                  f"song {info['song']:,} windows (>= {args.song_above}, {info['song_files']:,} files), "
                  f"not-song {info['not_song']:,} (random, < {args.not_song_below})")
            if info["song"] < 20:
                sys.exit(f"Only {info['song']} windows score >= {args.song_above} against the reference; "
                         "lower --song-above or improve the reference first.")
            X.append(e)
            y.append(lab)
        for label, folders in ((1, args.song or []), (0, args.not_song or [])):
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
    bird = f" --bird {cfg.bird}" if cfg.bird else ""
    print(f"[train] saved {cfg.head_path}. Re-score existing files with: chirpwatcher rescore{bird}")


def cmd_sample(args):
    """Copy files for labelling into <out>/to_label, spread over the score range."""
    st, birds = _setup(args)
    _, cfg = _one(st, birds, "sample")
    import numpy as np
    store, _ = _open(cfg)
    df = store.files_df()
    df = df[(df["t2_done"] == 1) & (df["t2_skipped"] != 1)]
    if df.empty:
        sys.exit("No Perch-analysed files yet; run scan first.")
    df = df.sort_values("song_score_max")
    idx = np.unique(np.linspace(0, len(df) - 1, min(args.n, len(df))).astype(int))
    out = Path(args.out)
    from chirpwatcher import guard
    guard.refuse(out, cfg, "copy files for labelling to")
    for sub in ("to_label", "song", "not_song"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for _, r in df.iloc[idx].iterrows():
        src = Path(r["path"])
        shutil.copy2(src, out / "to_label" / f"{r['song_score_max']:.2f}__{src.name}")
    bird = f" --bird {cfg.bird}" if cfg.bird else ""
    print(f"[sample] copied {len(idx)} files to {out / 'to_label'}.\n"
          f"Move each into {out / 'song'} or {out / 'not_song'} (delete unclear ones), then run:\n"
          f"  chirpwatcher train -c {_path(args)}{bird} --song {out / 'song'} --not-song {out / 'not_song'}")


def cmd_setup_gpu(args):
    st, _ = _setup(args, need_birds=False)
    from chirpwatcher import gpu_setup
    sys.exit(gpu_setup.run(st.path, st.base_config(), distro=args.distro, save=not args.no_save,
                           rebuild=args.rebuild))


def cmd_benchmark(args):
    st, _ = _setup(args, need_birds=False)
    cfg = st.base_config()
    import numpy as np
    from chirpwatcher.perch import shared_model
    t0 = time.time()
    m = shared_model(cfg["perch"]["model"], cfg["resources"]["device"], cfg["resources"].get("wsl"))
    print(f"model {m.name} on {m.device}: load {time.time() - t0:.1f}s, {len(m.labels)} labels")
    bs = int(cfg["perch"]["batch_size"])
    x = (np.random.default_rng(0).standard_normal((bs, m.window)) * 0.01).astype(np.float32)
    m.infer(x)  # warm-up / tracing
    t0 = time.time()
    reps = max(1, args.windows // bs)
    for _ in range(reps):
        m.infer(x)
    per = (time.time() - t0) / (reps * bs)
    how = m.device if cfg["resources"]["device"] == "wsl" else f"{cfg['resources']['max_threads']} threads"
    print(f"{per * 1000:.1f} ms per 5 s window with {how} "
          f"-> {5 / per:.0f}x real time ({3600 / 5 * per:.1f} s per hour of audio)")


def cmd_export_tables(args):
    """days.csv and bouts.csv (also written with every overview report, in reports/data)."""
    st, birds = _setup(args)
    from chirpwatcher.exports import prepared, write_tables
    for b, cfg in birds:
        store, _ = _open(cfg)
        df, bouts = prepared(cfg, store)
        folder = Path(args.out) / (cfg.bird or "bird") if args.out else cfg.output_dir / "reports" / "data"
        for p in write_tables(cfg, df, bouts, folder):
            print(f"[export] {_who(cfg)}{p}")
        store.close()


def cmd_export_clips(args):
    """Song bouts cut to WAV files, spread over each day."""
    import datetime as dt
    st, birds = _setup(args)
    b, cfg = _one(st, birds, "export-clips")
    from chirpwatcher.exports import export_clips
    days = None
    if args.first or args.last:
        days = (dt.date.fromisoformat(args.first) if args.first else dt.date.min,
                dt.date.fromisoformat(args.last) if args.last else dt.date.max)
    out = Path(args.out) if args.out else cfg.output_dir / "song_clips" / time.strftime("%Y%m%d_%H%M%S")
    store, _ = _open(cfg)
    export_clips(cfg, store, out, days=days, per_day=args.per_day, pad=args.pad, min_score=args.min_score,
                 min_dur=args.min_duration)
    store.close()


def cmd_digest(args):
    """Write the daily digest of a day (default: the last finished day); --send also sends it."""
    import datetime as dt
    st, _ = _setup(args, need_birds=False)
    from chirpwatcher import digest
    base = st.base_config()
    day = dt.date.fromisoformat(args.day) if args.day else digest.due_day(base)
    p = digest.write(st, day)
    text = p.with_suffix(".txt").read_text(encoding="utf-8")
    print(text)
    print(f"[digest] {p}")
    if args.send:
        used = digest.send(base, day, text, p.read_text(encoding="utf-8"), station=st)
        print(f"[digest] sent: {', '.join(used) if used else 'nothing configured (digest.email / digest.send)'}")


def cmd_alerts(args):
    """Show every bird's alerts now (and what each is worth) and its check; --test posts a test entry to
    every check."""
    st, birds = _setup(args)
    from chirpwatcher import __version__, alerts, healthcheck
    from chirpwatcher.station_report import bird_summary
    for p in alerts.config_problems(st):
        print(f"[alerts] the watcher will not start: {p}")
    for b, cfg in birds:
        cur = alerts.check_bird(cfg, bird_summary(cfg))
        pol = alerts.policy(cfg)
        print(f"{b['name']}: " + ("; ".join(f"{m} [{pol(k)}]" for k, m in cur.items()) if cur else "no alerts"))
    groups, no_check = alerts.check_groups(st)
    for name, why in no_check.items():
        print(f"[alerts] {name}: no healthchecks.io check ({why}; alerts.url, or the variable named by "
              f"alerts.url_env, of the bird or of the station)")
    if not groups and args.test:
        print("[alerts] no test sent: no bird has a healthchecks.io check")
    for url, names in groups.items():
        label = alerts.check_label(names)
        if not args.test:
            print(f"[alerts] healthchecks.io check of {label}: configured")
            continue
        # A /log entry, never "all is well": pressing a button proves the URL works, not that this PC is
        # recording (a success ping here would bring a check that is down for a real reason back up).
        ok = healthcheck.Check(url).log(f"ChirpWatcher {__version__} test for {', '.join(names)}: if you read "
                                        f"this in the check's timeline, these birds' alerts reach healthchecks.io. "
                                        f"(A log entry: the check's state is unchanged.)")
        print(f"[alerts] test entry posted to the check of {label}: look for it in its timeline on healthchecks.io "
              "(it accepts pings to any address, so check that it arrived)" if ok else
              f"[alerts] the test entry to the check of {label} did NOT arrive (see the line above)")


def cmd_development(args):
    """Song development: update the sample (and with --tutor embed the tutor song), then the reports."""
    st, birds = _setup(args)
    from chirpwatcher import development as dv
    from chirpwatcher.report import write_reports
    for b, cfg in birds:
        if not cfg["development"].get("enabled"):
            print(f"[development] {_who(cfg)}note: song development is off in the settings, so the next automatic "
                  "report leaves this section out; switch it on (GUI: Settings > Song development, or "
                  "development: enabled: true) to keep it")
        cfg["development"]["enabled"] = True
        store, _ = _open(cfg)
        if args.tutor:
            if not cfg["development"].get("tutor"):
                print(f"[development] {_who(cfg)}no tutor folders set (development.tutor)")
            else:
                from chirpwatcher.perch import shared_model
                model = shared_model(cfg["perch"]["model"], cfg["resources"]["device"], cfg["resources"].get("wsl"))
                print(f"[development] {_who(cfg)}tutor song: {dv.compute_tutor(cfg, model)} files embedded")
        s = dv.update_sample(cfg, store)
        t, what = dv.day_stats(cfg, s)
        print(f"[development] {_who(cfg)}{len(t)} days, similarity to {what}")
        if len(t):
            print(t.round(3).to_string(index=False))
        if args.syllables:
            from chirpwatcher import syllables
            syllables.build(cfg, store)
        if not args.no_report:
            print(f"[report] {_who(cfg)}{write_reports(cfg, store) / 'index.html'}#development")
        store.close()


def cmd_gui(args):
    from chirpwatcher.gui.main import main as gui_main
    # without -c, the GUI opens what its "On start" menu says (by default station.yaml here, else the last used)
    if args.config and not Path(args.config).exists():
        sys.exit(f"{args.config} not found")
    sys.exit(gui_main(args.config or None))


def cmd_serve(args):
    from chirpwatcher import recserve
    try:
        recserve.serve(args.port, args.idle_hours)
    except OSError as e:
        sys.exit(f"[serve] cannot listen on port {args.port or recserve.settings()['port']} "
                 f"(already serving? {'yes' if recserve.running(args.port) else 'no'}): {e}")
    except KeyboardInterrupt:
        pass


# ------------------------------------------------------------------ birds --
def _load_for_edit(args, create: bool = False) -> Station:
    path = _path(args)
    if not Path(path).exists():
        if not create:
            sys.exit(f"{path} not found.")
        st = Station({"output_root": args.output_root or "chirpwatcher_output"}, path)
        print(f"[station] new station {Path(path).resolve()} (output in {st.root_dir})")
        return st
    if not is_station_file(path):
        sys.exit(f"{path} is a single-bird config, not a station. Start a station and import it:\n"
                 f"  chirpwatcher add-bird -c station.yaml --from-config {path}")
    return load_station(path)


def cmd_birds(args):
    path = _path(args)
    if not Path(path).exists():
        sys.exit(f"{path} not found.")
    st = load_station(path)
    from chirpwatcher.station_report import _age, bird_summary
    out = st.root_dir
    status = runtime.read_status(out) if runtime.running_watcher(out) else {}
    live = status.get("birds") or {}
    print(f"{'station' if st.legacy is None else 'config'} {st.path}  output {st.root_dir}  watcher: "
          f"{'running' if status else 'not running'}")
    rows = [("bird", "on", "species", "thr", "song today", "first song", "newest file", "waiting", "watcher",
             "folder")]
    for b in st.birds:
        cfg = st.config_for(b)
        s = bird_summary(cfg)
        sp = b.get("species") or ", ".join(cfg["perch"]["target_labels"])
        thr = cfg["song"].get("threshold")
        rows.append((b["name"], "yes" if b.get("enabled", True) else "no",
                     ", ".join(sp) if isinstance(sp, list) else str(sp),
                     "-" if thr is None else f"{thr:g}", f"{s['song_sec_today'] / 60:.1f} min",
                     (s["first_song"] or "-")[11:16] or "-", _age(s["newest_mtime"])[0], str(s["pending"]),
                     (live.get(b["name"]) or {}).get("state", "-"), "; ".join(cfg["watch"]["roots"])))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(v.ljust(w) for v, w in zip(r, widths)).rstrip())


def _bird_args(b: dict, args):
    if getattr(args, "root", None):
        b.pop("roots", None)
        b.pop("root", None)
        if len(args.root) == 1:
            b["root"] = args.root[0]
        else:
            b["roots"] = args.root
    if getattr(args, "species", None):
        b["species"] = args.species
    if getattr(args, "reference", None) is not None:
        b["reference"] = args.reference
    if getattr(args, "threshold", None) is not None:
        b["threshold"] = None if args.threshold < 0 else args.threshold
    if getattr(args, "output", None):
        b["output"] = args.output
    if getattr(args, "ref_date", None) is not None:
        b["ref_date"] = None if args.ref_date.lower() in ("", "auto", "none") else args.ref_date
    if getattr(args, "day_label", None) is not None:
        b["day_label"] = args.day_label or None
    if getattr(args, "enable", False):
        b["enabled"] = True
    if getattr(args, "disable", False):
        b["enabled"] = False


def cmd_add_bird(args):
    st = _load_for_edit(args, create=True)
    if args.from_config:
        if args.name and len(args.from_config) > 1:
            sys.exit("--name works with a single --from-config file")
        for f in args.from_config:
            b = bird_from_config(f, st, args.name)
            _bird_args(b, args)
            st.add(b)
            print(f"[station] added {b['name']} from {f} (keeps its output folder {b["output"]})")
    else:
        if not (args.name and args.root):
            sys.exit("add-bird needs --name and --root (or --from-config)")
        b = {"name": args.name}
        _bird_args(b, args)
        if not b.get("species"):
            print("[station] note: no --species; using the station default "
                  f"({', '.join(st.base_config()['perch']['target_labels'])})")
        st.add(b)
        print(f"[station] added {b['name']} -> output {st.bird_dir(b)}")
    for b in st.birds:
        for lab in species_labels(b.get("species")):
            if " " not in lab:
                print(f"[station] warning: species {lab!r} of {b['name']} is not a known name or a Perch "
                      f"class (e.g. 'zebra finch' or 'Taeniopygia guttata')")
    st.save()
    print(f"[station] saved {st.path}. A running watcher picks the change up at its next check.")


def cmd_edit_bird(args):
    st = _load_for_edit(args)
    try:
        b = st.get(args.name)
    except KeyError:
        sys.exit(f"No bird {args.name!r}; this station has {st.names()}")
    _bird_args(b, args)
    try:
        check_bird(b)
    except ValueError as e:
        sys.exit(str(e))
    st.save()
    print(f"[station] {args.name} updated in {st.path}")
    db = st.bird_dir(b) / "chirpwatcher.sqlite"
    if getattr(args, "root", None) and db.exists():  # moved data: its analysed recordings found again there?
        from chirpwatcher import locate
        from chirpwatcher.db import Store
        store = Store(db)
        try:
            if locate.check(st.config_for(b), store, say=lambda m: print("  " + m.split("] ", 1)[-1])):
                print(f"  its {len(store.paths()):,} analysed recordings are under the new root")
        finally:
            store.close()
    if getattr(args, "reference", None) is not None or args.threshold is not None:
        print(f"  re-score its existing files with: chirpwatcher rescore --bird {args.name}")


def cmd_export_bird(args):
    st = _load_for_edit(args)
    if args.name not in st.names():
        sys.exit(f"No bird {args.name!r}; this station has {st.names()}")
    from chirpwatcher.birdfile import export_bird
    path = export_bird(st, args.name, args.out)
    print(f"[station] {args.name}'s settings -> {path}")
    print(f"  on the other PC: copy {st.bird_dir(st.get(args.name))} into the station's output folder, then\n"
          f"  chirpwatcher import-bird -c station.yaml {path.name if path.parent == st.bird_dir(st.get(args.name)) else path} "
          f"--root <its recordings there: folder or .7z/.zip>")


def cmd_import_bird(args):
    st = _load_for_edit(args, create=True)
    from chirpwatcher.birdfile import import_bird, read_bird_file
    src = Path(args.file)
    if not src.exists() and not src.is_absolute():  # a bird output folder (or its file) under the output root
        alt = st.root_dir / src
        src = alt if alt.exists() else src
    try:
        data = read_bird_file(src)
        b, notes = import_bird(st, data, root=args.root, name=args.name, output=args.output)
    except ValueError as e:
        sys.exit(str(e))
    st.save()
    print(f"[station] imported {b['name']} ({data['bird'].get('species') or 'species: station default'}) "
          f"-> output {st.bird_dir(b)}; recordings {b.get('root') or b.get('roots')}")
    for n in notes:
        print(f"  {n}")
    print(f"[station] saved {st.path}. A running watcher picks the change up at its next check.")


def cmd_remove_bird(args):
    st = _load_for_edit(args)
    if args.name not in st.names():
        sys.exit(f"No bird {args.name!r}; this station has {st.names()}")
    d = st.bird_dir(st.get(args.name))
    st.remove(args.name)
    st.save()
    print(f"[station] removed {args.name} from {st.path}; its data stays in {d}")


# ------------------------------------------------------------------- main --
def main(argv=None):
    ap = argparse.ArgumentParser(prog="chirpwatcher", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_, birds=True):
        p = sub.add_parser(name, help=help_)
        p.add_argument("-c", "--config", default=None,
                       help="station or config file (default: station.yaml, else config.yaml)")
        if birds:
            p.add_argument("--bird", action="append", default=None,
                           help="bird name(s); repeat or comma-separate (default: all enabled birds)")
        p.set_defaults(fn=fn)
        return p

    p = add("scan", cmd_scan, "process everything new once, then write reports")
    p.add_argument("--limit", type=int, default=None, help="process at most N files per bird")
    p.add_argument("--no-report", action="store_true")
    p.add_argument("--redo-perch", action="store_true", help="re-run Perch scoring on all files")
    add("watch", cmd_watch, "keep watching every enabled bird and update reports", birds=False)
    add("report", cmd_report, "rewrite the HTML reports from the database")
    add("rescore", cmd_rescore, "re-score song from stored embeddings after changing references (no Perch run)")
    p = add("rethreshold", cmd_rethreshold, "re-flag song files from stored scores (fast, no Perch)")
    p.add_argument("--threshold", type=float, default=None, help="default: config / method default")
    p.add_argument("--save", action="store_true", help="also store the threshold in the bird's station entry")
    p = add("train", cmd_train, "train a song/not-song head from labelled folders and/or the bird's "
                                "reference scores (one bird)")
    p.add_argument("--song", nargs="+", default=None, help="folder(s) of song clips")
    p.add_argument("--not-song", nargs="+", default=None, help="folder(s) of clips that are not song")
    p.add_argument("--from-scores", action="store_true",
                   help="use the bird's own analysed windows, labelled by its song reference (no clips needed)")
    p.add_argument("--song-above", type=float, default=0.7, help="--from-scores: reference score counted as song")
    p.add_argument("--not-song-below", type=float, default=0.3,
                   help="--from-scores: reference score counted as not song")
    p.add_argument("--max-not-song", type=int, default=3000, help="--from-scores: not-song windows to sample")
    p = add("sample", cmd_sample, "copy files to label, spread over the song-score range (one bird)")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--out", default="labels")
    p = add("setup-gpu", cmd_setup_gpu, "run Perch on the NVIDIA GPU through WSL2: check, install, test, "
                                         "switch on", birds=False)
    p.add_argument("--distro", default=None, help="WSL distribution (default: the Ubuntu one)")
    p.add_argument("--no-save", action="store_true", help="check and test only; do not change the settings")
    p.add_argument("--rebuild", action="store_true", help="build a fresh environment even if one works")
    p = add("benchmark", cmd_benchmark, "time Perch inference on this machine", birds=False)
    p.add_argument("--windows", type=int, default=128)
    p = add("starter-reference", cmd_starter,
            "for a bird without reference songs: export its most song-like clips to review")
    p.add_argument("--source", default=None, help="bird/box id inside the bird's data (default: all)")
    p.add_argument("--clips", type=int, default=40)
    p.add_argument("--like", nargs="+", default=None, help="song example file(s)/folder(s) to seed from")
    p.add_argument("--replace", action="store_true", help="overwrite an existing clips folder")
    p = add("map", cmd_map, "rebuild the sound map (UMAP of the analysed windows) and the reports")
    p.add_argument("--points", type=int, default=None, help="windows on the map (default: map.max_points)")
    p.add_argument("--no-report", action="store_true")
    p = add("bout-map", cmd_bout_map, "build the bout map: song bouts placed by similarity, one dot each "
                                       "(Perch on each bout, heard from its start, the sound around it masked)")
    p.add_argument("--points", type=int, default=None, help="bouts on the map (default: map.bout_max_points)")
    p.add_argument("--embedding", choices=["mean", "first"], default=None,
                   help="a bout's embedding: mean of its 5 s inputs, or the first (default: map.bout_embedding)")
    p.add_argument("--no-report", action="store_true")
    add("species", cmd_species, "show (and create) the species song libraries used by the birds")
    add("embed-reference", cmd_embed_reference,
        "embed the reference clips that have no stored Perch embeddings yet (to show them on the sound map)")
    p = add("bouts", cmd_bouts, "recompute song time and song bouts from stored scores (no Perch run)")
    p.add_argument("--missing", action="store_true", help="only files that have no bouts yet")
    p = add("export-tables", cmd_export_tables, "write days.csv and bouts.csv (also written with the reports)")
    p.add_argument("--out", default=None, help="folder (default: the bird's reports/data)")
    p = add("export-clips", cmd_export_clips, "cut song bouts to WAV files, spread over each day (one bird)")
    p.add_argument("--first", default=None, metavar="YYYY-MM-DD", help="first day (default: all)")
    p.add_argument("--last", default=None, metavar="YYYY-MM-DD", help="last day")
    p.add_argument("--per-day", type=int, default=20, help="bouts per day, spread over the day")
    p.add_argument("--pad", type=float, default=0.5, help="seconds kept before and after each bout")
    p.add_argument("--min-score", type=float, default=None, help="only bouts scoring at least this")
    p.add_argument("--min-duration", type=float, default=0.0, help="only bouts at least this long (s)")
    p.add_argument("--out", default=None, help="folder (default: <bird output>/song_clips/<now>)")
    p = add("digest", cmd_digest, "write the daily digest of every bird (default: the last finished day)",
            birds=False)
    p.add_argument("--day", default=None, metavar="YYYY-MM-DD")
    p.add_argument("--send", action="store_true", help="also e-mail / send it as configured")
    p = add("development", cmd_development, "song development analyses (similarity, variability, syllables)")
    p.add_argument("--tutor", action="store_true", help="embed the tutor/adult song folders with Perch first")
    p.add_argument("--syllables", action="store_true", help="also cut song into syllables and find syllable types")
    p.add_argument("--no-report", action="store_true")
    p = add("alerts", cmd_alerts, "show the birds' alerts now")
    p.add_argument("--test", action="store_true", help="post a test entry to the healthchecks.io check (a log entry: never \"all is well\")")
    add("gui", cmd_gui, "open the control panel (birds, settings, watcher, tools)", birds=False)
    p = add("serve", cmd_serve, "let the report pages read the recordings where they were analysed (the control "
                                "panel starts this by itself)", birds=False)
    p.add_argument("--port", type=int, default=None, help="default: the one in ~/.chirpwatcher/serve.json (8790)")
    p.add_argument("--idle-hours", type=float, default=0, help="stop after this long unused (default: never)")

    add("birds", cmd_birds, "list the station's birds with today's status", birds=False)

    def bird_opts(p, new: bool):
        p.add_argument("--root", nargs="+", default=None, help="recordings folder(s)")
        p.add_argument("--species", default=None,
                       help=f"one of {', '.join(repr(s) for s in SPECIES)} or a Perch class name")
        p.add_argument("--reference", nargs="*", default=None, help="folder(s)/file(s) of this bird's song")
        p.add_argument("--threshold", type=float, default=None, help="song threshold (negative: method default)")
        p.add_argument("--output", default=None, help="output folder (default: <output_root>/<name>)")
        p.add_argument("--ref-date", default=None, metavar="YYYY-MM-DD",
                       help="day 0 for 'days since' in the reports (hatch date, or first day in the box); "
                            "'auto' = from Chirp's day folders")
        p.add_argument("--day-label", default=None, help="label for days since ref-date, e.g. dph")
        if new:
            p.add_argument("--disable", action="store_true", help="add it switched off")
        else:
            g = p.add_mutually_exclusive_group()
            g.add_argument("--enable", action="store_true")
            g.add_argument("--disable", action="store_true")

    p = add("add-bird", cmd_add_bird, "add a bird to the station (creates the station file if needed)", birds=False)
    p.add_argument("--name", default=None)
    p.add_argument("--from-config", nargs="+", default=None, metavar="CONFIG",
                   help="import old single-bird config(s); keeps their output folders")
    p.add_argument("--output-root", default=None, help="for a new station: where birds' output goes")
    bird_opts(p, new=True)
    p = add("export-bird", cmd_export_bird, "write a bird's settings to a file, to import it on another PC",
            birds=False)
    p.add_argument("name")
    p.add_argument("--out", default=None, help="file or folder (default: <bird output>/bird_settings.yaml)")
    p = add("import-bird", cmd_import_bird, "add a bird from its settings file (export-bird) to this station",
            birds=False)
    p.add_argument("file", help="the settings file, or the bird's output folder holding it")
    p.add_argument("--root", nargs="+", default=None,
                   help="its recordings here: folder(s) or .7z/.zip archive(s) (default: as in the file)")
    p.add_argument("--name", default=None, help="import under another name")
    p.add_argument("--output", default=None, help="output folder (default: <output_root>/<name>)")
    p.add_argument("--output-root", default=None, help="for a new station: where birds' output goes")
    p = add("edit-bird", cmd_edit_bird, "change a bird's folder, species, reference, threshold, on/off",
            birds=False)
    p.add_argument("name")
    bird_opts(p, new=False)
    p = add("remove-bird", cmd_remove_bird, "remove a bird from the station (its data is kept)", birds=False)
    p.add_argument("name")

    args = ap.parse_args(argv)
    args.fn(args)
    return 0
