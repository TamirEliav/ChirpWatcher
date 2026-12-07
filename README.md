# ChirpWatcher

First-pass triage of bird recordings from [Chirp](../Chirp) (or Sound Analysis Pro).
Instead of opening thousands of WAVs a day in Audacity, ChirpWatcher tells you
**how much was recorded, when, and whether (and how much) the bird sang**, in
one static HTML page per day plus an overview across days.

## What it does

| Stage | What | Cost |
|---|---|---|
| Tier 0 | Recording time + bird/box id from the filename; duration from the WAV header | ~0 |
| Tier 1 | Band energy, sound/silence segmentation, syllable count, Wiener entropy. Gates Perch: near-silent files are skipped | ms per file |
| Tier 2 | [Perch 2.0](https://www.kaggle.com/models/google/bird-vocalization-classifier) (Google) embeddings on 5 s windows, scored as song / not song | ~100 ms per 5 s window on 4 CPU threads |

Results go into a SQLite database (`output/chirpwatcher.sqlite`), so restarts never redo work.
Reports: `output/reports/index.html` (overview) and `output/reports/YYYY-MM-DD.html` (per day).

## Install

```powershell
conda env create -f environment.yml
conda activate chirpwatcher
pip install -e .
```

The Perch model (~400 MB) downloads from Kaggle on first use and is cached in `~/.cache/kagglehub`.

## GUI

```powershell
chirpwatcher gui            # or chirpwatcher-gui (no console window)
```

The GUI is a control panel; it never shows analysis plots (those are the HTML reports,
which it opens in your browser).

* **Run**: start/stop the watcher, what it is doing now, backlog, last activity,
  CPU/memory, free disk, a per-bird recording-health table (time since the newest file,
  files/recorded hours/errors/song files today), buttons to open reports, and the live log.
* **Settings**: every config option with help tooltips; advanced ones hidden by default.
* **Filenames**: shows how the newest files in a folder are parsed (time, bird id, format,
  sample rate, truncated/unreadable files) using the current, even unsaved, settings.
* **Tools**: analyse everything once, rewrite reports, re-flag song files at a new
  threshold, re-score with Perch, measure Perch speed, and the labelling/training steps.

The watcher runs as its own background process: closing the GUI does not stop it, and
reopening the GUI picks it up again (via `output/status.json` and `output/watcher.lock`).

## Command line

```powershell
copy config.example.yaml config.yaml   # then edit watch.roots
chirpwatcher scan -c config.yaml        # process everything once + write reports
chirpwatcher watch -c config.yaml       # keep watching for new files
chirpwatcher report -c config.yaml      # rewrite reports from the database
chirpwatcher benchmark -c config.yaml   # how fast is Perch on this PC?
chirpwatcher rescore -c config.yaml     # re-score song from stored embeddings after changing references
chirpwatcher starter-reference -c config.yaml   # clips to review for birds without reference songs
```

`python -m chirpwatcher ...` works too.

## Running on the fly

`chirpwatcher watch` processes files as soon as they are finished, not overnight:

* Chirp writes each recording to a `.tmp` file and renames it to `.wav` only when it is
  complete, so a `.wav` that exists is final. As a safety margin (and for recorders that
  write in place, like SAP) a file must also be unchanged for `settle_seconds` and its
  size must match what its WAV header declares; files that fail are retried until
  `invalid_grace_seconds` have passed, then flagged as errors.
* New files are processed newest-first in small chunks, so this morning's recordings never
  wait behind a backlog.
* Pages of days with new results are rewritten every `today_report_minutes` (default 5),
  the overview every `overview_report_minutes` (default 30). Each day page shows
  "analysed up to HH:MM / N pending" so you know how current it is.

With the default 4 threads, a day of ~1,800 files (~12 h of audio) takes ~25 min of CPU
spread over the day, so the backlog at any moment is a few files.

## Song scoring

Every analysed window gets two scores:

* **vocal**: Perch's own score for the species in `perch.target_labels` (zebra finch =
  `Taeniopygia guttata`). It responds to any sound of the species, calls included, so the
  reports use it to split "calls only" from "no bird sound".
* **song**, by one of three methods:
  * **reference** (recommended): similarity to the bird's own song. Point
    `song.reference.by_source` at a folder of that bird's song recordings; no labelling
    of calls or noise needed. The reference is "purified" (the least song-like windows,
    such as calls between motifs, are dropped) and cached. Default threshold 0.5; try
    others instantly with `chirpwatcher rethreshold -c config.yaml --threshold 0.55`
    (reuses stored scores, no Perch run) and look at the "Max song score per file" plot.
    For juveniles whose song is still changing, refresh the reference now and then.
  * **trained**: a small logistic-regression head on Perch embeddings.

  ```powershell
  chirpwatcher sample -c config.yaml --n 150 --out labels
  # sort labels/to_label/* into labels/song and labels/not_song (use short clips if you can)
  chirpwatcher train -c config.yaml --song labels/song --not-song labels/not_song
  chirpwatcher scan -c config.yaml --redo-perch   # re-score everything with the new head
  ```
  * **zero_shot**: the vocal score used as the song score. Not a song detector (for zebra and
    Bengalese finches it scores calls higher than song); only a fallback.

### A bird whose songs you do not have yet

```powershell
chirpwatcher starter-reference -c config.yaml                  # every bird, or --source <bird>
chirpwatcher starter-reference -c config.yaml --source NG_152 --like path/to/one_song.wav
```

This picks the bird's own most song-like 5 s clips from what has already been analysed
and writes them to `output/starter_reference/<bird>/` (GUI: Tools > "Make starter
reference clips"). Listen to them, delete anything that is not song, point
`song.reference.by_source` at the folder and run `chirpwatcher rescore` (seconds). Nothing
is scored with these clips until you do. By default it seeds from the windows with the most
bird sound; with `--like` it seeds from windows similar to example recordings you give.

What to expect, from a test on 2 zebra finches, 2 Bengalese finches and 2 nightingales:

* **Adult zebra / Bengalese finch**: the starter clips were all song. With them as the
  reference, song and calls separate cleanly (song 0.7-1.0, calls below 0.45).
* **Another bird's song as the reference** (same species, e.g. `reference.default`):
  generalises well, but on a lower scale. Song still separates cleanly from everything
  else (median 0.52-0.64 on song vs 0.06-0.19 on the rest), but at the default 0.5
  threshold 12-34% of the song is missed. Around 0.4 it agrees with the bird's own
  reference at 88-100% recall and 86-100% precision (tested on ZF, BF and nightingale
  pairs). Fine for a bird's first days; switch to its own clips once you have them.
* **Juveniles** (plastic song/subsong): no stable song to compare with, so the reference
  methods do not apply. An adult's song scores them ~0.2. Use the vocal score and
  sound time (the "calls only" column, i.e. any vocalisation) to follow how much they
  vocalise; with the tutor's song as the reference, the song score over days becomes a
  rough learning curve.
* **Nightingales**: Perch's zero-shot score is ~1 for every window (noise included), so
  it carries no information for them, and their song is too varied for a seed from bird
  sound alone (it locks onto the commonest call). Use `--like` with one or two of the
  bird's songs. Their varied song also scores 0.4-0.5 against one average, so song minutes
  at 0.5 are a lower bound; `rethreshold --threshold 0.4` counts more of it.

Night-time playbacks of song are detected as song (they are song). Exclude them by
time of day when reading the reports.

"Song time" is the amount of detected sound (tier 1) inside windows scored as song,
so it approximates vocal time rather than counting whole 5 s windows.

## Filenames

* Chirp: `[prefix_]<epoch_ms>_<YYYYMMDD>_<HHMMSS>_<mmm>[_suffix][_rNN].wav` — the prefix is used as the bird/box id.
* SAP: `<bird>_<excel_serial>.<ms_since_midnight>_<M>_<D>_<h>_<m>_<s>[_tag].wav`.
* Anything else: set `filenames.format: regex` with named groups, e.g.
  `(?P<source>[^_]+)_(?P<datetime>\d{8}_\d{6})` plus `datetime_format: "%Y%m%d_%H%M%S"`,
  or `year month day hour minute second [ms]` groups.
* Bird id (`filenames.source`): `auto` takes it from the filename. If the names are
  inconsistent, keep one folder per bird and use `folder` (watch root `.../birds`, bird =
  the first folder below it) or `root` (one watch root per bird, e.g. `.../ZF_26251`, with
  any day subfolders below it).

## CPU / GPU

The process runs at below-normal priority with a capped thread count, so it can share a PC
with the recorder. TensorFlow has no native GPU support on Windows (since 2.11): there Perch
runs on the CPU; on Linux/WSL2 `resources.device: auto|gpu` uses the GPU.

## Tests

```powershell
pytest -q
```
