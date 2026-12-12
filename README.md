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

Several birds (each with its own folder, settings, database and reports) are handled by
one **station** file and one watcher process; see [Several birds](#several-birds-a-station).

Each bird's results go into a SQLite database (`<bird output>/chirpwatcher.sqlite`), so
restarts never redo work. Reports: `<bird output>/reports/index.html` (overview) and
`<bird output>/reports/YYYY-MM-DD.html` (per day), plus a station page with one row per
bird (`<output_root>/index.html`).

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

The GUI is a control panel for a station; it never shows analysis plots (those are the
HTML reports, which it opens in your browser).

**Which station it opens**: `chirpwatcher gui -c FILE` (or `chirpwatcher-gui FILE`) opens that
file. Without one, the toolbar's **On start** menu decides, and is remembered:

* *An empty station*;
* *station.yaml where it is started* (the default): `station.yaml` (else `config.yaml`) in the
  folder you start ChirpWatcher from, else the last station used;
* *The last station used* (the last one opened or saved);
* *A specific file*, chosen once.

If the choice can't be followed (e.g. the file is gone), the status bar says what was opened instead.

**Open** (Ctrl+O) opens a file dialog; its arrow lists the last 10 stations opened or saved
(newest first, the open one ticked; files that were moved or deleted drop off), with *Clear the list*.

* **Top bar**: start/stop the one watcher that serves all birds, and open the station dashboard.
* **Bird list** (left): a dot per bird (green = new files arriving, amber/red = none for a
  while, grey = off or no files), a tick to switch watching on/off, **Add...** (a small
  wizard: folder with a live filename check, species, optional reference song folder),
  **Duplicate...** (same settings, new folder) and **Remove** (keeps the data).
* **Station overview**: what the watcher is doing, backlog, CPU/memory, free disk, one row
  per bird (song today, first/last song, song so far against the usual by now, files today,
  time since the newest file, waiting, errors, active alerts, a 7-day song sparkline), and
  the watcher log; buttons for the daily digest and a test alert. Double-click a bird to open it.
* **Station defaults**: every setting, with help tooltips (advanced ones hidden), used by
  all birds unless they override it. Settings marked "(all birds)" (CPU threads, priority,
  device, Perch model, poll interval) cannot differ between birds.
* **Per bird**:
  * *Overview*: today's numbers, the last 7 days, buttons to open its reports and folders.
  * *Settings*: folder(s), species, on/off, output folder, then every other setting with an
    "override" tick box; unticked rows show (greyed) the value inherited from the defaults.
  * *Filenames*: how the newest files are parsed with this bird's (even unsaved) settings.
  * *Song reference*: what the bird is scored against now (its own songs, the species
    library, or Perch's species score), reference folders, threshold, re-score / re-flag,
    the species library, the starter-clip steps, and **Choose clips…** (below).
  * *Tools*: analyse now, rewrite reports, re-run Perch, rebuild the sound map, label/train;
    export tables and song clips; song development (update plots, tutor similarity, syllables).

**Choose clips…** (Song reference tab) is where song examples are picked, without another
program. On the right, a list of clips, each with its spectrogram and a tick box: click a
clip to hear it (a line follows the sound; arrow keys move, space ticks/unticks). Load the
starter clips, the bird's current reference or the species library into it. On the left, the
bird's **sound map** (below): point at a dot to see its spectrogram, click to hear it, draw
around dots to add them to the list (up to N, spread over the days), or add N windows of a
cluster. Then untick what is not song and

* **Save ticked as this bird's song reference**: written to `<bird output>/song_reference/`
  (5 s WAV clips; added to or replacing what is there) and set as the bird's reference;
  it offers to re-score.
* **Add ticked to the species library**: shared by every bird of the species (below).
* **Move unticked out of the folder**: when the list was loaded from a folder; the clips go
  to a `_removed_clips` folder next to it, not to the bin.

The watcher runs as its own background process: closing the GUI does not stop it, and
reopening the GUI picks it up again (via `status.json` and `watcher.lock` in the station's
output folder). Saved changes to birds reach it at its next check, without a restart.

**Stop** finishes the file being analysed and stops. If files were analysed since a bird's
reports were last updated (they are updated every `watch.today_report_minutes`), it asks whether
to update those reports first: only the days with new results and the overview are rewritten.
*Stop now* skips them; the next start (or *Rewrite all reports*) brings them up to date. While
it is updating them, the button turns into *Skip reports*. Ctrl+C on `chirpwatcher watch`
updates out-of-date reports before it stops.

**Start** does not rewrite every report either. Each bird's reports remember up to when they
are complete (`reports/.reports_state.json`); at the start only the days with results from
after that (e.g. after *Stop now*, or analysed by a tool) and the overview are written, and
nothing if they are up to date. Every page is rewritten only the first time, and when a
setting the pages show changed (threshold, day 0 and its label, song and report settings);
after an update of ChirpWatcher just each bird's overview (reports written before 0.14.3 count
as complete up to their overview's time, less 10 minutes) (*Rewrite all reports* gives the day
pages the new version's look too). The same happens to a bird whose settings change while the
watcher runs.

## Command line

```powershell
chirpwatcher add-bird --name ZF_26251 --root D:/data/ZF_26251 --species "zebra finch"  # creates station.yaml
chirpwatcher birds                       # list birds with today's status
chirpwatcher watch                       # keep watching every enabled bird
chirpwatcher scan --bird ZF_26251        # process everything once + write reports (default: all birds)
chirpwatcher report                      # rewrite reports from the databases
chirpwatcher rescore --bird ZF_26251     # re-score song from stored embeddings after changing references
chirpwatcher bouts --bird ZF_26251       # re-cut song bouts (after changing song.bout_* settings)
chirpwatcher starter-reference --bird NG_152   # clips to review for a bird without reference songs
chirpwatcher map --bird NG_152           # rebuild the sound map now (it also rebuilds itself as data grows)
chirpwatcher species                     # the species song libraries and how many songs each has
chirpwatcher export-tables               # days.csv + bouts.csv per bird (also written with the reports)
chirpwatcher export-clips --bird ZF_26251 --first 2026-07-01 --last 2026-07-10 --per-day 20
chirpwatcher digest --send               # yesterday's summary of every bird (written each day anyway)
chirpwatcher alerts --test               # current alerts; --test sends a test message
chirpwatcher development --tutor --syllables   # song development: tutor similarity, syllable types
chirpwatcher setup-gpu                   # run Perch on the NVIDIA GPU (through WSL2): check, install, test
chirpwatcher benchmark                   # how fast is Perch on this PC?
chirpwatcher export-bird BF_25-128       # its settings into its output folder, to take it to another PC
chirpwatcher import-bird out/BF_25-128 --root D:/data/BF_25-128.7z   # add it there (see Moving a bird)
chirpwatcher serve                       # recordings for the report pages (the control panel starts it)
```

Commands read `station.yaml` in the current folder (or `config.yaml` if there is none);
use `-c FILE` for another. Per-bird commands take `--bird NAME` (repeat it or comma-separate
names); without it they run on every enabled bird. `python -m chirpwatcher ...` works too.

## Several birds (a station)

A station file lists the birds; everything else is shared defaults
(see [station.example.yaml](station.example.yaml)):

```yaml
output_root: D:/chirpwatcher_out        # each bird writes to D:/chirpwatcher_out/<name>/
defaults:                               # any setting from config.example.yaml
  resources: {max_threads: 8}
birds:
  - name: ZF_26251
    root: D:/data/ZF_26251
    species: zebra finch                # or Perch class name(s)
    reference: [D:/songs/ZF_26251]
  - name: NG_152
    root: D:/data/NG_152
    species: nightingale
    threshold: 0.4
    overrides: {tier1: {gate_min_sound_sec: 0.2}}   # any other per-bird setting
```

* **One watcher, one Perch model** for all birds (each extra process would cost ~2 GB of RAM
  and a model load). Each poll it finds new files for every bird, then works through them
  in batches of 100, round-robin across birds and newest first, so this morning's files of
  every bird are done before anyone's old backlog.
* **Live edits**: adding, disabling or changing a bird is picked up at the next poll. Only
  CPU threads/priority/device, the Perch model and the poll interval need a restart.
* **Tools never need the watcher stopped**: a command on one bird (rescore, train,
  starter-reference, scan...) takes that bird's `busy.lock`; the watcher pauses just that
  bird, keeps the others going, and reloads the bird's scorer when the command is done. If
  the watcher is mid-batch on that bird, the command waits for the batch (a minute or so).
* **A bird with a problem** (missing reference folder, unreadable folder) is marked as an
  error in the GUI and on the station page; the other birds carry on. Fix it and save the
  station file to retry.
* **Species** names known to the GUI/CLI: zebra finch, bengalese finch, canary, nightingale,
  budgerigar, starling, house sparrow; anything else is used as a Perch class name.
* The bird id inside a bird's data defaults to its folder name (`filenames.source: root`).
* **Compressed recordings**: a bird's `root` may be a `.7z` or `.zip` archive, or a folder
  holding archives; they are read in place, never extracted (see
  [Recordings in archives](#recordings-in-archives)).
* **Old single-bird configs** still work everywhere. To move them into a station (their
  results are kept, nothing is re-analysed):

  ```powershell
  chirpwatcher add-bird -c station.yaml --from-config ZF_26251.yaml NG_152.yaml
  ```

  or open a config in the GUI and answer Yes to "convert into a station".

## The recordings are never changed

ChirpWatcher only reads the recordings. It never writes, adds, moves, renames or deletes anything
in a bird's recordings folder or archive, and never changes their dates. Everything it makes
(database, embeddings, models, reports, clips, tables, corrections, settings files) goes to the
output folders. This is enforced in one place (`chirpwatcher/guard.py`) that every write goes
through: a path inside any bird's recordings is refused, for every bird of the station, not only
the one being worked on. So:

* A station whose file, output folders or species library would be inside a bird's recordings is
  not saved (say where else to put them).
* Clips, tables and labelling copies are not written into a recordings folder, and the clip
  chooser does not move files out of one.
* The report page saves syllable corrections only into the bird's output folder (otherwise it
  downloads the file), and reads recording folders with read-only access.
* The recordings server only serves files (read-only).

Recordings in place stay the same byte for byte; a test checks this after a full run.

## Recordings in archives

Recordings can stay compressed. Point a bird's `root` at a `.7z` or `.zip` file (GUI:
"Archive..." next to the folder), or at a folder that holds archives: every WAV inside is
analysed as if the archive were a folder named like it (`bird_NG152.7z` → bird id
`bird_NG152`). A recording's path is `<archive>/<path inside it>`, e.g.
`D:/data/bird_NG152.7z/bird_NG152/day9/x.wav`; reports, song examples and the spectrogram
pop-ups read it from the archive the same way.

* **7z: compress non-solid** (7-Zip: "Solid Block size: Non-solid", or `-ms=off`). Each file is
  then its own block, so one recording costs one seek and a few milliseconds of
  decompression, even in a 15 GB archive. A solid archive works, but every read decompresses
  its whole block up to that file (much slower).
* Methods: LZMA, LZMA2, Delta (7-Zip's default for WAV), BCJ, Deflate, BZip2 and stored in
  analysis; LZMA, LZMA2, Delta, Deflate and stored in the report pages. Zip: deflate or
  stored. Encrypted archives are not supported.
* An archive that is still being copied (modified within `watch.settle_seconds`) is skipped
  until it is complete; a changed archive is re-listed and its new or changed files analysed.
* `watch.archives: false` ignores archives found inside watched folders.

## Moving a bird (compressed data, another PC)

A typical setup: the recording PC (shared, a station with everyone's birds) follows the
experiments day by day; the analysis PC has a station with your own birds, where you look at
the results and keep working on them (syllable corrections, references, re-scoring).

**Recordings are found by their path inside the data folder.** Everything a bird has analysed
(database, embeddings, sound map, syllables, corrections) remembers each recording by the path it
was analysed under. When the bird's root points somewhere else (another drive or PC, or the
same folder compressed into an archive), ChirpWatcher finds the same recordings there by their
path below the old folder (`day_3/x.wav`, also inside an archive that has the folder on top,
`BF_25-128.7z/BF_25-128/day_3/x.wav`), checks them, and keeps the move in the bird's database.
Nothing saved is rewritten, and the data can move again: just point the root at its new place.
A scan then analyses only recordings that are really new. If none of the analysed recordings
are under the new root, nothing is analysed (rather than everything again) and it says so.

**Taking a bird to another PC:**

1. On the recording PC: *Export settings...* under the birds list (or
   `chirpwatcher export-bird BF_25-128`). It writes `bird_settings.yaml` into the bird's output
   folder: species, threshold, day 0 and its label, references and per-bird settings. Paths in the
   bird's output folder (its song reference) and in the species library are kept relative, so they
   follow the folders. GPU and thread settings are not in it (they belong to each PC).
2. Stop the watcher (or switch the bird off) and save any syllable corrections to file
   (corrections only in the browser do not travel).
3. Compress the bird's data folder (non-solid 7z, see above) and copy the archive over, and copy
   the bird's output folder (`<output_root>/BF_25-128`, with its database files:
   `chirpwatcher.sqlite` and `embeddings.sqlite`, each with any `-wal`/`-shm` next to it) into the other
   station's output folder. If its reference comes from the species library, copy `species_songs`
   too.
4. On the analysis PC: *Import bird...* (or `chirpwatcher import-bird bird_settings.yaml --root
   D:/data/BF_25-128.7z`; the file can also be given as the bird's output folder) and choose where
   its recordings are. It says how many analysed recordings it found there.
5. Rebuild its reports (or just open them from the control panel).

Treat the copy as the bird's new home: the database cannot be shared by two PCs at once, and
changes are not merged back. `chirpwatcher edit-bird BF_25-128 --root D:/data/BF_25-128.7z` (or a
new root in the GUI) works the same way on one PC, e.g. after compressing a finished experiment.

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
  * **reference** (recommended): similarity to the bird's own song. Set the bird's
    `reference:` (single config: `song.reference.by_source`) to a folder of that bird's
    song recordings; no labelling
    of calls or noise needed. The reference is "purified" (the least song-like windows,
    such as calls between motifs, are dropped) and cached. Default threshold 0.5; try
    others instantly with `chirpwatcher rethreshold --bird NAME --threshold 0.55 --save`
    (reuses stored scores, no Perch run) and look at the "Max song score per file" plot.
    For juveniles whose song is still changing, refresh the reference now and then. An
    adult's song is a poor reference for a juvenile's plastic song (zebra finch ZF_26256 at
    ~55 dph scored at most 0.7 against an adult, and calls nearly as high): seed the
    juvenile's own with `starter-reference --like <adult song folder>` (below), check the
    clips, and use those; its song then scored 0.6-0.93 and its calls stayed below 0.55.
  * **trained**: a small logistic-regression head on Perch embeddings.

  ```powershell
  chirpwatcher sample --bird ZF_26251 --n 150 --out labels
  # sort labels/to_label/* into labels/song and labels/not_song (use short clips if you can)
  chirpwatcher train --bird ZF_26251 --song labels/song --not-song labels/not_song
  chirpwatcher rescore --bird ZF_26251   # re-score its files with the new head (no Perch run)
  ```

  No time to label? If the bird has a reference, let the reference label the examples:

  ```powershell
  chirpwatcher train --bird NG_152 --from-scores   # GUI: the bird's Tools tab
  chirpwatcher rescore --bird NG_152
  ```

  This takes the bird's own windows that the reference is sure about (score >= 0.7 = song,
  a random 3000 below 0.3 = not song) and trains the head on them. One reference centroid
  cannot separate short song phrases from calls well; the head can. On nightingale NG_152 it
  raised the share of correctly classified borderline windows from 80% to 90% (song
  files 190 -> 240, nearly all of the added ones real song). Tune with `--song-above`,
  `--not-song-below`, `--max-not-song`; add `--song`/`--not-song` folders to mix in
  hand-labelled clips. Once a head exists the bird uses it (`song.method: auto`); delete
  `<bird output>/models/song_head.joblib` to go back to the reference.
  * **zero_shot**: the vocal score used as the song score. Not a song detector (for zebra and
    Bengalese finches it scores calls higher than song); only a fallback.

### Species song libraries

Every species has a song library shared by all its birds:
`<station output folder>/species_songs/<species>/` (e.g. `species_songs/zebra finch/`;
another place: `song.reference.species_dir`). It is created empty, with a README. Put song
examples of the species in it: from the GUI's **Choose clips…** ("Add ticked to the species
library"), or copy WAV/FLAC files (or archives) into it. Then

* a bird **without its own reference** is scored against the library instead of Perch's
  species score (`song.method: auto`; model tag `+ref:species`). Another bird's song
  scores lower than the bird's own, so the default threshold is then 0.4 (see "What to
  expect" below). Re-score the birds after changing the library; the watcher picks up the
  change for new files within a minute;
* starter clips for a new bird are seeded from the library (as with `--like`);
* a bird with its own reference ignores the library. `song.reference.use_species: false`
  turns the library off.

### A bird whose songs you do not have yet

```powershell
chirpwatcher starter-reference --bird NG_152
chirpwatcher starter-reference --bird NG_152 --like path/to/one_song.wav
```

This picks the bird's own most song-like 5 s clips from what has already been analysed
and writes them to `<bird output>/starter_reference/<bird>/` (GUI: the bird's Song
reference tab). Check them in the GUI ("2. Choose the song clips…": untick what is not song,
save as the bird's reference, re-score), or by hand: listen, delete anything that is not
song, make the folder the bird's reference (`chirpwatcher edit-bird NG_152 --reference
<folder>`) and run `chirpwatcher rescore --bird NG_152` (seconds). With a single-bird config, point `song.reference.by_source` at the
folder instead. Nothing
is scored with these clips until you do. By default it seeds from the windows with the most
bird sound; with `--like` (or when the species library has songs) it seeds from windows
similar to those examples.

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

### Files, bouts and song time

A file is only the unit of recording: one 30 s file can hold a single motif, another
twenty. So the reports count three things:

* **song files**: files with at least one window scored as song;
* **song bouts**: stretches of song inside a file. Sound (tier 1) inside windows scored as
  song is cut into runs; runs closer than `song.bout_gap_seconds` (0.5 s) are joined and
  runs shorter than `song.bout_min_seconds` (0.3 s) dropped. A bout is a burst of song
  (one or more motifs), not a motif count. A bout that runs from the end of one recording
  into the next is one bout when the recordings are back to back (`song.join_files`, on by
  default: the next file starts within `song.join_files_max_gap_seconds`, 0.1 s, of the end
  of the previous one, and the silence across the boundary is shorter than the bout gap).
  It counts with its first recording, and the report's player shows and plays the
  recordings as one, with a dashed line where one ends;
* **song time**: the summed length of the bouts, so it measures how much the bird sang,
  not how many 5 s windows or files contained song.

**Bout edges by sound content** (`song.refine_edges`, on by default). The cut above uses
loudness, so noise, wing flaps and calls next to the song end up inside the bout, a bout
whose last 5 s window scored a little too low is cut at the window edge, and a call that
shares a window with song can become a "bout" of its own. A second pass fixes the edges:

1. Each sound event (a tier-1 run, millisecond edges) at a bout's edge is given to Perch
   on its own: the 0.5 s around it in the middle of a 5 s input, the rest replaced by the
   file's own quietest background. Its similarity to the bird's song reference says
   whether that event is song. (Perch scores one such event as reliably as a whole
   window; it does not depend on where in the window the sound is.)
2. From each edge it walks inward, dropping events that are not song, up to the first song
   event; then outward over events closer than the bout gap, adding those that are song.
3. With `song.refine_keep_intro` (on), events just before the first song syllable that score
   between non-song and song (introductory notes) stay in the bout. A bout with no song
   event is removed.
4. With `song.refine_split` (on), only song holds a bout together: where the song stops for
   `song.bout_gap_seconds` (0.5 s) or more, the bout is split, even when calls or noise fill
   the pause (before, any sound bridged it and a bout ended only at 0.5 s of silence). Perch
   does not score every event for this: between two song events 0.5 s or more apart it
   scores the event nearest the middle, and so on, until the pause is broken up by song or
   is known to hold none. The part after a split keeps the intro notes just before its song.
   On ZF_26251 this split 9% of random bouts and a third of the bouts in files with a bout
   of 5 s or more, at about 4 more Perch inputs per bout (13 for long bouts).

Only the edges (and, to split, the middle of long pauses) are scored, about 4-5 Perch inputs
per bout for the edges, while the audio is already
read for the first pass. The thresholds are calibrated per bird from its own data (song:
midway between the 95th percentile of sound events in recordings without song and the 5th
percentile of events from the middle of song bouts; intro notes from that 95th percentile)
and saved in `models/refine_calibration.json`; `song.refine_threshold` and
`song.refine_intro_threshold` fix them instead. Until a new bird has enough song to
calibrate (8 good bouts and 8 recordings without song), its bouts are first-pass only and
are refined once it has. The event scores are kept (`event_scores` table) and each bout
keeps its first-pass edges (`raw_onset`, `raw_offset`), so `chirpwatcher bouts` re-cuts
without Perch for events already scored. Song files analysed before this existed, or with
other settings, are refined by `chirpwatcher bouts`, or by the watcher a few hundred at a
time when it has no new recordings to analyse.

Bouts are found while a file is analysed and kept in the database (`bouts` table: file,
onset, offset, score, and `cont` = 1 for the part of a bout that continues the previous
recording's). After `rescore`/`rethreshold` they are re-cut automatically; after
changing the `bout_*` or `refine_*` settings run `chirpwatcher bouts`. The `join_files` settings need no
re-cut: they take effect when the reports are next written. Databases made before bouts
existed get them on the next `scan` or when the watcher starts (`bouts --missing` does
the same by hand).

**Stored embeddings** (`perch.store_embeddings`, on by default: what `rescore`, the sound map,
starter clips and song development use instead of running Perch again) are kept in one file per
bird, `<output>/embeddings.sqlite`: one row per recording, replaced when it is analysed again.
Before 0.14 they were thousands of small files in `<output>/embeddings/`; the first time a newer
ChirpWatcher opens them it moves them into the database once (a few seconds per thousand files),
checks every recording against the files, and removes the files (a file it cannot read is kept
and said so). The database is about 15% bigger than the compressed files were, and reading all
of a bird's embeddings is a few times faster.

### Reports

**Light or dark.** Every page has a switch in its top right corner: *auto* (as the system's
light or dark setting, followed live), *light* or *dark*, remembered in the browser. In dark
mode the spectrograms are light ink on dark paper and the heatmaps run from the page's own
colour (nothing) to light (much). The app has the same choice on its toolbar (*Theme*; auto
follows Windows' app mode). Pages written before 0.18 get the switch when they are rewritten
(**Rewrite all reports**).

* **Overview** (`reports/index.html`): daily totals (recorded hours, song time, bouts,
  song files); a day x time-of-day **heatmap** (buttons switch between song time, bouts,
  song files, files and recorded time, and the bin size between 5 and 60 minutes); **song
  so far** by time of day, one line per day (song time, bouts or recorded hours; the latest
  day in red, earlier days in blues, a grey band for the middle 50% of the 7 days before,
  and a line above the plot saying how the latest day compares by now; hover lists every
  day at that time; buttons show the last 8, 15, 31 or all days); a
  **raster** with one dot per bout (size = bout length) or per song file, time of day going
  up and dots spread sideways by density so busy hours are readable; a **song score** plot
  (score against date and time, one dot per bout or per file, song and not song, with the
  threshold line: shows near misses and how the detector behaves over the days; zoomed in
  to under three days its axis shows the time of day); **bout lengths** per day (box = middle
  50%, whiskers 5-95%, a line through the medians; linear or log axis); **first and last
  song** of each day (grey bar = recorded, pink band = the middle 90% of the day's song,
  triangles = first and last bout); and one spectrogram example per day (the best-scored
  bout), each with a player. **Experiment events** (below) are drawn on every day axis.
* **Tables** (`reports/data/days.csv`, `bouts.csv`): rewritten with every overview, for
  your own statistics (see [Experiment tools](#experiment-tools)).
* **Sound map** (in the overview, below the song score plot): the bird's analysed 5 s
  windows (with sound) as dots placed by how they sound to Perch (UMAP of the embeddings):
  song, each call type and noise form separate islands. Colour by song score, song/not
  song, bird-sound score, day (song development) or cluster (islands found automatically,
  HDBSCAN); click legend entries to hide or isolate clusters. A table gives each cluster's
  share of song windows. Dots show spectrograms and play like the other plots. The map is
  a sample of at most `map.max_points` (15,000) windows spread evenly over the days, cached
  in `<bird output>/models/embedding_map.npz` and rebuilt with the overview report when the
  windows with sound have grown by 25% (about 15 s for 15,000 windows), or with
  `chirpwatcher map`. Scores are not part of the cache, so re-scoring recolours it without
  a rebuild. `map.enabled: false` turns it off. With song development (on by default), a **day slider**
  under the map shows one day's windows in red over the earlier days in grey (later days
  hidden); ▶ play steps through the days, so the song island can be seen forming.
* **Per day** (`reports/YYYY-MM-DD.html`): song time, bouts and files through the day
  (bin size buttons), max song score per file with the day's song bouts, eight spectrogram
  examples spread over the day, and the files with the most song (▶ opens one in the player).
  "Show spectrograms" works here as in the overview: point at a dot of the score plot for its
  spectrogram, click it to open the player.

**Finding your way in the overview.** The overview is grouped into sections (Day by day, Time of
day, Every bout, Sound map, Song development, Song examples, Days). A **Contents** sidebar
on the left (on narrower windows: the *Contents* button at the bottom right) lists every
section and panel, jumps to them and highlights where you are while scrolling. Each section
can be hidden with *hide* next to its heading (or *fold all* / *show all* in the contents);
the browser remembers which sections are hidden, for every bird. Links such as
`index.html#map`, `#development`, `#syllables` or `#syntax` open the page at that place.

**Days since day 0.** Dates are shown as dates, and also as days since a reference date
(e.g. days post hatch, or days since the bird went into the box). The overview has a bar
to switch the day axes between dates, day numbers and both, and to change day 0 and its
label; the choice is kept in that browser and used by every page of the bird. Day 0 comes
from, in order:

1. the bird's `ref_date` (station.yaml: `ref_date: 2026-03-14`, `day_label: dph`; GUI: the
   bird's Settings tab; CLI: `chirpwatcher edit-bird NAME --ref-date 2026-03-14 --day-label dph`);
2. Chirp's day folders: when Chirp has a reference date it saves into `<prefix>_<days>`
   folders (`day_0`, `dph46`, `rec_day_12`), so day 0 = file date minus the folder number
   (label `dph` when the folders say dph, else `day`).

A date set in the page only lives in that browser; set `ref_date` to make it permanent.

Each song example shows its whole file (scroll sideways). Every song bout found in it has
red edge lines on the spectrogram and a labelled red bar under it (solid for the example
bout, pale for the others).
Play starts at the bout and a line follows the sound; click the spectrogram to play from
that point; drag over it to play just that part. Images are cached in `reports/examples/`.
The players link to the original WAV files (by a path relative to the reports folder); a
recording inside a `.7z` / `.zip` archive (or one the link does not reach) is read the way
"Show spectrograms" reads it.

**Spectrogram of any dot.** "Show spectrograms" above the raster (on by default; untick it to turn the pop-ups off):
with the pointer on a dot of the raster, the song score plot or the sound map, a pop-up shows that bout's
(or file's) spectrogram; click the dot to open the whole file with a player, the bouts
marked the same way (the bout of the clicked dot solid, the file's other bouts pale; a dot of
the sound map is a 5 s Perch window, shown in a lane of its own under the bouts) and a line following the sound (click the spectrogram to play from there; Esc
closes). The page does this by itself, no extra program: it reads the WAV files it needs
and draws them in the browser. Nothing is saved next to the reports except
`recordings.js`, the list of plotted recordings (paths relative to the bird's recordings
folder, under 1 MB).

* It reads the recordings where they were analysed (folder or `.7z` / `.zip` archive), with
  nothing to choose, through ChirpWatcher's recordings server: a small web server on this
  computer (127.0.0.1, port 8790) that the control panel starts by itself; it keeps running
  after the panel closes and stops after a day unused (`chirpwatcher serve` runs it by hand).
  It serves only audio files and archives, and only to pages that carry the token in
  `~/.chirpwatcher/serve.json` (written into each report's `recordings.js`), so other web sites
  cannot read them. The bar then says "where they were analysed (read through ChirpWatcher)".
* Without it (the control panel not opened for a day, or another PC), a page served by a web
  server reads the recordings directly; a page opened from disk may not read files by their
  path (only play them), so it asks once: click "allow folder…" and choose the recordings
  folder.
* Chrome and Edge remember the allowed folders for each bird (and where its recordings were
  analysed). A folder allowed for one bird is used for another only when it holds that bird's
  recordings too (e.g. the whole data folder); × removes it for this bird only. They may ask
  once per visit to allow reading again. Firefox and Safari ask on each visit.
* Allow the bird's recordings folder, or any folder above or below it (e.g. the whole data
  folder): when the data moved (another drive, another PC), allow it where it is now.
  Each allowed folder or archive is listed in the bar with a × to stop using it (and to
  have Chrome and Edge forget it); choosing one already listed replaces it.
* Recordings inside a `.7z` / `.zip` archive are read from the archive too: the page reads
  the archive's file list once (about half a second for 50,000 files) and then only the
  bytes of the recording under the pointer. For such a bird the bar also has
  "allow archive…": choose the `.7z` / `.zip` itself (or use "allow folder…" with the
  folder that holds it).

## Experiment tools

**Experiment events.** List what happened when, and every day plot of the bird draws it as a
labelled dotted line (GUI: the bird's Settings, *Experiment events*, one per line):

```yaml
report:
  events:
    - 2026-07-18 tutor removed
    - 2026-07-21 09:30 surgery        # with a time of day
```

**Today at a glance.** The station page (and the GUI's station table) has a card per bird:
song so far today against the *usual by now* (the median of the 7 days before at the same
time of day: green at 70% or more, amber from 35%, red below), first song, newest file,
alerts, and a plot of every bird's song so far against its usual curve plus the last 30
days side by side.

**Alerts.** The watcher checks every bird about once a minute and reports when something
starts and when it is over (to its log, `alerts.log` in the station output folder, the GUI
and the station page):

```yaml
alerts:
  active_hours: [7, 21]          # lights on; outside it only errors count
  no_files_minutes: 30           # no new recording for this long (default: watch.stale_minutes)
  no_song_by: "10:00"            # no song yet by then (with recordings coming in)
  low_song_percent: 30           # song so far under 30% of the usual by now
  error_files: 20                # unreadable files in a day
```

**Off the PC: a healthchecks.io check, and a watchdog.** Every alert needs the watcher to
be running to be sent, so none of them can tell you that the PC restarted for a forced
update, was switched off, or that the watcher crashed or froze. So ChirpWatcher reports each
bird to one [healthchecks.io](https://healthchecks.io) check (free, or self-hosted
Healthchecks), and the judging happens there:

* While the watcher is running **and nothing critical stands for its birds**, it pings the
  check every `ping_minutes` ("all is well", with a short status of each of its birds). If
  the pings stop for longer than the grace period set on healthchecks.io, it notifies you.
  Each bird's status, and every alert sent to the check, says how much it sang today against
  its usual by this time of day (the median of the recorded days of the week before, as on the
  station page), e.g. `song today 12.0 min, usual by now 16.7 min (72%, normal); a whole day
  usually 50 min`. The words follow the station page's colours: above usual from 130%, normal
  from 70%, low from 35%, very low below that.
* A **critical** alert takes the check down at once (`/fail`); it stays down, re-posted every
  `refail_minutes`, until the alert is over. Every other alert, and every "ok again", is an
  entry in the check's timeline (`/log`) that notifies nobody.
* A frozen watcher goes quiet rather than saying "all is well": the ping is withheld when its
  status has not moved for `stale_minutes`.
* How you are told (e-mail, phone app, ntfy, Slack, Teams, Telegram...) is set up on
  healthchecks.io as the check's integrations: one place, one thing to test.

```yaml
alerts:
  url: https://hc-ping.com/<uuid>   # or leave it empty and set CHIRPWATCHER_HC_URL (url_env)
  ping_minutes: 5                    # set the check's Period to 5 min and Grace to ~30 min
  rules:                             # what each alert is worth: critical | log | local | ignore
    no_files: critical               # (these four are the defaults)
    processing_stopped: critical
    no_song: log
    low_song: log
    error_files: log
```

**A station shared by a few people.** Each person creates their own check and puts its URL
on their birds (the bird's Settings, *Alerts*; or `alerts.url` in the bird's `overrides`).
Birds without a URL of their own use the station's; birds with the same URL share one
check, which hears only about them: a critical alert of your bird takes your check down,
not your colleague's. A crash, a freeze or a reboot silences every check at once. A bird
switched off in the station stays on its check as "not watched", so parking a bird does not
take its owner's check down. The URL is not in a bird's exported settings: a copied file must
not make a second PC ping the same check, which would report it healthy while the first is
dead. Set it again where the bird is imported.

```yaml
defaults:
  alerts: {url: https://hc-ping.com/<lab-uuid>}        # every bird without its own
birds:
  - name: ZF_26251
    overrides: {alerts: {url: https://hc-ping.com/<anna-uuid>}}
```

`critical` is "go and look now"; `log` is read when you look; `local` stays on this PC
(alerts.log, GUI, station page); `ignore` is only written to alerts.log. Any bird may
override a rule (e.g. `no_song: critical` for one bird). Keep `critical` for what cannot
wait: one check has one state, and while something critical stands the check is already
down, so the watcher dying in that time would go unnoticed. When posts to the check keep
failing, that is said locally (`check_unreachable`), since it cannot be said through the
check. Stopping the watcher posts a "stopped" entry and the check goes down after its
grace: pause the check on healthchecks.io for a planned stop. The GUI's watcher panel shows
what each check (named by its birds) was last told.

`chirpwatcher alerts --test` (GUI: *Send test alert*) posts a test entry to every check's
timeline. It never says "all is well", so pressing it cannot bring a check that is down for
a real reason back up. healthchecks.io accepts pings to any address, so look for the entry
on the website.

The old `alerts.webhook_url` and `alerts.command` are gone (since 0.15): the watcher refuses
to start while either is set, rather than run with its alerts silently going nowhere. Add
the same destination as an integration of the check, then remove the setting.

**Daily digest.** When a day ends the watcher writes `digests/<day>.html` and `.txt` in the
station output folder: per bird song minutes, bouts, change from the day before and from the
7-day median, first/last song, files, hours recorded, errors, and the day's alerts. With
`digest.send: true` it is also put in the healthchecks.io check's timeline and/or e-mailed
(`digest.email`: `to`, `from`, `smtp_host`, `smtp_port`, `username`; the password is read
from the environment variable named by `password_env`, never from the file).

**Tables and clips.** `reports/data/days.csv` (per day: day number, files, recorded hours,
song files, song minutes, bouts, median/mean bout length, first/last song, the times by which
5% and 95% of the day's song was done, recording start/end, errors) and `bouts.csv` (every
bout: day, day number, start time, duration, score, file, file time, onset/offset in the file)
are rewritten with every overview. `chirpwatcher export-clips` (GUI: Tools, *Export song clips…*) cuts song bouts to
WAV files, N per day spread over the day, with padding, optional minimum score/length and a
`clips.csv` index; it reads from archives too.

**Song development (on by default).** The overview has a *Song development* section (switch it
off with `development.enabled: false`, GUI: Settings, *Song development*):

* **Similarity to the target song**, per day (median and middle 50% of a sample of up to
  `per_day` song windows; cosine similarity of Perch embeddings). The target is the
  tutor/adult song when `development.tutor` lists folders of it (embed them once with
  `chirpwatcher development --tutor`), else the bird's own song of its last `target_days`
  days. It rises to a plateau as the song settles.
* **Variability within the day** (distance of each window from the day's average: falls as
  the song becomes stereotyped) and **change from the day before**.
* The **day slider** on the sound map.
* **Syllables**: a sample of bouts (`syllables.bouts_per_day` per day) is cut into syllables
  where the sound rises `threshold_db` above the bout's quiet; syllables that look alike
  (spectrogram shape and length) are grouped into types (UMAP + HDBSCAN), lettered A, B, ... in
  song order (A usually comes first in a bout; see Syntax). Plots:
  the syllable map (colour by type, day or duration), the share of each type per day, each
  type's duration and mean frequency over the days, and a table with each type's average
  spectrogram.
  * The share of each type per day is a stack per day; buttons set its order (bottom to top):
    *song order*, *by share* (the most common types overall at the bottom, the same order every
    day) or *by share, each day* (each day's most common at the bottom). Colours and letters
    stay; unsorted is always on top.
  * Pointing at a dot shows the syllable zoomed in. Bars above and below the spectrogram
    (nothing is drawn over it) mark this syllable (thick, in its type's colour) and the
    bout's other syllables (thin, each in its own type's colour), with each one's type letter
    above its bar (this syllable's in white on its colour; `?` = unsorted).
  * Clicking a dot opens the player, docked at the bottom of the window so the map stays in
    view above it (the page scrolls to the dot if needed). It plays just the syllable and goes back to
    its start; the player's ▶ (or space) then plays on from there without stopping. **S** /
    **B** (or the buttons) play the syllable or the whole bout, clicking the spectrogram plays
    from that point, and *speed* slows it down to ½ or ¼ (an octave or two lower, as on a
    slowed tape).
  * Clicking another syllable's letter (or **←** / **→**) moves the player to that syllable
    and plays it. On the syllable map, the syllable in the player has a ring around its dot,
    the bout's way through the map (syllable by syllable) is drawn as a grey line, and a blue
    ring follows the syllable playing; *◎ show on the map* scrolls back to it.
  * Beside the spectrogram, a small copy of the map shows the same way, dark up to the
    syllable playing, so you can hear the sequence and see it move through the syllable
    space; a box marks the playing syllable's letter. Click a dot on it to go to that syllable.
  * **A region of the map**: choose *box select* or *lasso* (buttons at the top right of the
    map) and draw around a region, e.g. a cluster, part of one, or the stray dots between
    clusters. A panel opens at the bottom with:
    * what the region holds: how many syllables, the share of each type, and the days they
      come from (a small bar per day; hover a bar for its count and share of that day);
    * a random pick of 40 of its syllables (*+ 40 more*, *↻ new pick*) as a gallery of
      spectrograms side by side, at one time scale so lengths compare;
    * *▶ play all*: the pick played one after another, with a gap you choose (0.1–2 s) and the
      same speeds as the player; click a spectrogram to hear it, **space** plays / pauses,
      **←** / **→** go back / on. The one chosen is shown larger with its bout's letters, the
      pick is ringed on the map and the one playing has a blue ring.
    * Double-click a spectrogram (or *open in its bout*) for the full player; *◀ back to the
      region* returns to the same pick. Double-click the map to clear the region.
* **Correcting the types** (*✎ Correct the types…* above the map). The clustering tends to
  split one syllable into several types more often than it merges two; here you put that right,
  and it holds for the days to come:
  * *Merge* one type into another (or into *not a syllable*), *Rename* a type, or draw a box
    or lasso on the map and *move* the syllables in it to a type, a new type, *not a syllable*
    or *unsorted*. Each change recolours the map at once and is listed (× undoes it); they are
    kept in the browser until saved.
  * *Save corrections* writes `syllable_corrections.json` into the bird's output folder (Chrome
    and Edge write it there, after you choose the folder once; other browsers download it, to be
    moved there): the type of every syllable shown, as you now accept it.
  * The next time the syllables are redone (the report, the watcher's next update, or GUI:
    Tools, *Redo syllables now*), these become **reference examples**
    (`models/syllable_reference.npz`, up to 600 per type), and every syllable, those of the days
    to come included, is typed from its 7 nearest examples by sound (spectrogram shape and
    length): it takes the type with most of the vote (each example's vote weighted by
    1 / distance). It stays *unsorted* when no type has 60% of the vote (*unsure*), or when it is
    **far from all examples**: farther from its nearest example than twice the usual spacing of
    that example's type (the 95th percentile of each example's distance to its nearest other
    example). Far syllables that form a group on the map (at least 1% of the syllables) appear
    as a new type, *new 1*, *new 2*, …, for you to name or merge. Renamed types keep their colour.
  * **Following the song** (`development.syllables.follow_song`, on): a type can change as the
    song develops, so its new syllables drift away from your examples. Syllables typed surely
    (80% of the vote, within 1.5 usual spacings of the examples that typed them) then count as
    extra examples of half the weight, and the far syllables are voted again; step by step (up to
    5) a drifting type keeps its syllables (*typed by following the song*). A new sound that is
    not a continuation of a type stays far, and unsure syllables (between two of your types) stay
    unsorted: those are your call.
  * The hover text says how each syllable got its type (*your label*, *typed from your labels*,
    *by following the song*, *unsure*, *far*), and the line under the title counts them; *not a syllable* shows only on
    the map and is left out of everything else.
  * Save again after each round. Examples whose bouts later leave the sample are kept (and
    follow your later merges and renames when they sound like a renamed type's examples). To
    start over, delete `syllable_corrections.json` and `models/syllable_reference.npz`.
* **Suggested merges** (above the map): pairs of types that may be one syllable split in two. The
  two halves of one syllable **sound alike** (the share of one type's 10 nearest syllables by
  sound that are of the other type, the larger way round) and sit in **the same places in the
  song** (1 &minus; the Jensen-Shannon divergence of what follows them and of what precedes them,
  averaged, the two counted as one where they follow each other). Pairs with both (at least 2%
  and 50%) are listed best first, with their average spectrograms, *▶ in turn* (their most
  typical renditions, alternating) and *merge X into Y* (the smaller into the larger), which goes
  into *Correct the types*, to be saved there.
* **Since your last correction** (above the map, once there are corrections): the days after the
  last one you labelled and how their syllables were typed (from your labels, by following the
  song, unsure, far), then what **to look at**: new types waiting for a name, and **islands of the
  map with none of your labels** (a sound your labels don't cover, now typed as whatever is
  nearest), each with *▶ 6* (six of them) and *select on the map* (selects them in *Correct the
  types*, to move them). **Moved most** lists the types that moved furthest from your examples.
* **Distance from your examples** (below the map, with corrections): per type and day, the median
  distance of its syllables from your nearest example, in units of the usual spacing between your
  examples of that type (2 = where *far* starts; dotted: your last labelled day). A type that rises
  over the days is changing as the song develops: worth a listen, and now and then a new round of
  corrections.
* **Syntax** (the order of the syllables within bouts), looked at both ways: two transition
  matrices side by side, **next syllable** (for each syllable, how often each type comes
  next, or the bout ends) and **previous syllable** (for each syllable, how often each type
  came just before it, or the bout started). Types are in song order, so a fixed song is a
  diagonal; a slider shows one day at a time. The two differ where the song branches (one
  syllable, several ways on) or where branches meet (one syllable reached from several).
  * The same transitions as a **directed graph**: a circle per type (size = how common), an
    arrow per transition (width = probability, either P(next) or P(previous)). Weak arrows can
    be hidden *below a probability*, *automatically* (Otsu's threshold, which splits the
    probabilities of all arrows into a weak and a strong group), *below a share of each
    syllable's strongest* transition, or when *not above chance* (P(next | syllable) compared
    with how common the next syllable is); also arrows seen fewer than *n* times. A day picker,
    two layouts (*song flow*: left to right in song order, from start to end, up or down so
    that linked syllables sit close; or *as on the syllable map*), pointing at a syllable to
    see only its arrows, and dragging to move it.
  * **Song order** (the letters, the matrices and the song-flow layout): each type by where it
    usually first appears in a bout, then tidied by moving single types a few places to wherever
    fewer transitions go backwards. A repeated motif thus starts where the bird starts it, and
    its repeat shows as one long arrow back.
  * **Hear the graph** (with *Show spectrograms* on): pointing at a syllable shows its most
    typical rendition (nearest the middle of its island on the map, of about the usual length);
    click it to hear it, double-click to open it in its bout. *⚄ Generate a song* walks from
    start to end, drawing each next syllable by how often it follows the last one (along the
    arrows shown, so higher cut-offs give a more stereotyped song; ending is always allowed, as
    often as the bird ends there) and plays the typical renditions with each pair's usual
    silence between them; the step playing is drawn in blue. Or type a sequence (`A B C D`, or
    `ABCD`), or click syllables with *clicks add to it*, and play it. Options: the bird's
    silences or fixed ones, the most typical or varied renditions (one of 8), ½ or ¼ speed.
  * *Show the main transitions on the map* (a checkbox above the syllable map, off by
    default) draws the arrows the graph shows, with its cut-offs and day, between the middles
    of the types' islands on the map.
  * A table per syllable type: its usual previous and next syllable, the entropy of each, and
    whether it is a **branch point** (next less certain than previous by half a bit or more)
    or a **meeting point** (the other way round).
  * Per day, for the next (solid) and the previous (dotted) syllable: the **entropy** (bits;
    falls as the order becomes fixed), **consistency** (share of each syllable's usual
    transition), the **change from the day before** and the **difference from the last
    `target_days` days** (Jensen-Shannon divergence of the transitions); also **linearity**
    in the hover text.
  * The most common runs of 4 syllables, with their share on the first and the latest day.

The embedding sample is updated incrementally (seconds). The syllables are redone with the
report when a new day of song has come in or the bouts grew by a quarter; bouts cut before
are kept in `<bird output>/models/syllable_cache.npz`, so only new bouts are read (a rebuild
of a few hundred bouts takes seconds plus the new bouts' audio). They are also redone when new
corrections are saved, or the reference examples are removed.
`chirpwatcher development --syllables` (GUI: Tools, *Redo syllables now*) redoes them at once,
e.g. after changing the syllable settings.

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
with the recorder. While Perch runs, `resources.prep_threads` threads (default 4) read and
analyse the next files.

TensorFlow has no native GPU support on Windows (since 2.11), so there Perch runs on the
CPU. On a PC with an NVIDIA GPU it can run on the GPU through WSL2 instead (typically
10-30x faster). You keep using ChirpWatcher on Windows as before (GUI or a Windows
terminal); nothing is run inside WSL by hand.

**Setting it up**: GUI: Station defaults → **Set up GPU (WSL)...**, or

```powershell
chirpwatcher setup-gpu
```

It checks WSL, an Ubuntu distribution and that WSL sees the GPU, and says exactly what to
do when something is missing. It then finds, or else builds, a Python with TensorFlow for
CUDA inside WSL (`~/.chirpwatcher/gpu-env`; about 3 GB, several minutes, no admin rights).
Next it runs a speed test against the CPU and checks that the results are identical.
Only then does it save `resources.device: wsl` with the distribution and Python it found.
Run it again any time; `--no-save` only checks, `--rebuild` builds a fresh environment.

The only things to install by hand, if the PC does not have them yet:

* WSL with Ubuntu: `wsl --install -d Ubuntu-24.04` in PowerShell as administrator, restart,
  open Ubuntu once and create the user;
* a recent NVIDIA driver on Windows (WSL uses it; nothing to install inside Ubuntu).

**How it runs**: when a ChirpWatcher process first needs Perch, it starts a small Perch
server in WSL (`wsl.exe ... python -m chirpwatcher.perch_server`) with the Python saved in
`resources.wsl.python`. It then sends the 5 s windows to the server over localhost. Files,
the database and reports stay on Windows. Every ChirpWatcher process on the PC shares the
one server, which exits after 30 idle minutes. Its log is `/tmp/chirpwatcher-perch-8770.log`
in WSL. On Linux, or inside WSL, `resources.device: auto|gpu` uses the GPU directly.

## Tests

```powershell
pytest -q
```
