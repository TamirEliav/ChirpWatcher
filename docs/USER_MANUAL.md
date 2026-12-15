# ChirpWatcher user manual

This manual covers everything ChirpWatcher does, in the order you are likely to need it.
New to ChirpWatcher? Read [Getting started](#2-getting-started) first and come back to the
rest when you need it.

**Contents**

1. [What ChirpWatcher does](#1-what-chirpwatcher-does)
2. [Getting started](#2-getting-started)
3. [Stations, birds and folders](#3-stations-birds-and-folders)
4. [The control panel (GUI)](#4-the-control-panel-gui)
5. [Telling ChirpWatcher what song is](#5-telling-chirpwatcher-what-song-is)
6. [Watching recordings as they arrive](#6-watching-recordings-as-they-arrive)
7. [Reading the reports](#7-reading-the-reports)
8. [Song development, syllables and syntax](#8-song-development-syllables-and-syntax)
9. [Experiment tools: events, alerts, digest, exports](#9-experiment-tools-events-alerts-digest-exports)
10. [Recordings in archives](#10-recordings-in-archives)
11. [Moving a bird to another place or PC](#11-moving-a-bird-to-another-place-or-pc)
12. [Filenames](#12-filenames)
13. [CPU and GPU](#13-cpu-and-gpu)
14. [Command-line reference](#14-command-line-reference)
15. [Settings reference](#15-settings-reference)
16. [Your recordings are never changed](#16-your-recordings-are-never-changed)
17. [Troubleshooting](#17-troubleshooting)

---

## 1. What ChirpWatcher does

ChirpWatcher is a first-pass triage tool for bird recordings made with [Chirp](https://github.com/TamirEliav/Chirp) or Sound
Analysis Pro (SAP). Instead of opening thousands of WAV files a day in Audacity, you get,
for every bird:

* how much was recorded and when;
* whether the bird sang, how much (song time and song bouts) and at what times of day;
* spectrogram examples you can play in the browser;
* for juveniles, how the song develops: similarity to a target song, syllable types and
  their order (syntax).

### Two ways to use it

**Live ("online"), on the recording PC.** ChirpWatcher runs next to the recorder, watches
the recordings folders and analyses each file as soon as it is finished. Today's page is a
few minutes behind the recorder, the station page shows every bird's song so far against
its usual, and it can alert you when a bird stops singing or a recorder stops recording.
See [Getting started](#22-your-first-bird-in-the-control-panel) and
[Watching recordings as they arrive](#6-watching-recordings-as-they-arrive).

**Offline, on recordings you already have.** Point ChirpWatcher at the folders of past
experiments, or at `.7z` / `.zip` archives of them, and it analyses them once and writes
the same reports. Use it to look back at a finished experiment, to work on a bird away from
the recording PC, or to get a quick overview of every bird you have recorded: add them all
to one station and each gets its overview page. See
[Analysing recordings you already have](#24-analysing-recordings-you-already-have-offline).

The two mix freely: the same station can hold birds being recorded now and birds from
past experiments, and a bird analysed live can later be compressed into an archive or moved
to another PC with all its results ([section 11](#11-moving-a-bird-to-another-place-or-pc)).

### How a recording is analysed

Each WAV file goes through three stages, the cheap ones first:

| Stage | What it does | Cost |
|---|---|---|
| Tier 0 | Recording time and bird/box id from the filename; duration from the WAV header | almost nothing |
| Tier 1 | Band energy, sound/silence segmentation, syllable count, Wiener entropy. Near-silent files stop here and skip Perch | milliseconds per file |
| Tier 2 | [Perch 2.0](https://www.kaggle.com/models/google/bird-vocalization-classifier), Google's bird sound model, turns each 5 s window into an embedding, which is scored as song or not song | about 100 ms per 5 s window on 4 CPU threads |

Song windows are then cut into **song bouts** by the sound inside them, and the bout edges
are refined by what each sound at the edge is (song, call or noise).

Everything is stored in a SQLite database per bird, so nothing is ever analysed twice and
a restart picks up where it stopped. Reports are static HTML pages that open in any
browser.

---

## 2. Getting started

### 2.1 Install

You need [Miniforge](https://github.com/conda-forge/miniforge) and git. Miniforge
installs conda set up for the free conda-forge channel, which is where ChirpWatcher's
environment comes from. On Windows, run the commands below in the *Miniforge Prompt* (from
the Start menu).

```powershell
git clone https://github.com/TamirEliav/ChirpWatcher.git
cd ChirpWatcher
conda env create -f environment.yml
conda activate chirpwatcher
pip install -e .
```

The Perch model (about 400 MB) is downloaded from Kaggle the first time it is needed and
cached in `~/.cache/kagglehub`, so the first analysis needs an internet connection.

To update later:

```powershell
cd ChirpWatcher
git pull
pip install -e .
```

Optional: if the PC has an NVIDIA GPU, Perch can run on it 10-30 times faster; see
[CPU and GPU](#13-cpu-and-gpu). The CPU is enough for a few birds recorded in real time.

### 2.2 Your first bird, in the control panel

1. Start the control panel:

   ```powershell
   chirpwatcher gui
   ```

   (`chirpwatcher-gui` does the same without a console window.)

2. Click **Add...** under the bird list. The wizard asks for:
   * a **name** for the bird (letters, digits, `.`, `_`, `-`; it becomes a folder name);
   * the **recordings folder** (or **Archive...** for a `.7z`/`.zip` file). A live check
     shows how the newest filenames are read, so you can see straight away if the dates
     come out right;
   * the **species** (zebra finch, Bengalese finch, canary, nightingale, budgerigar,
     starling, house sparrow, or a Perch class name);
   * optionally a folder of this bird's **song examples** (its *song reference*). If you
     have none yet, skip it; see [A bird whose songs you do not have yet](#53-a-bird-whose-songs-you-do-not-have-yet).

3. **Save** the station when asked (`station.yaml`). Keep it outside the recordings
   folders.

4. Click **Start watching** in the top bar. The watcher analyses the newest recordings first, then
   works back through older ones.

5. Click **Open station dashboard** or, in the bird's **Overview** tab, **Open overview report**.
   The pages fill in as the analysis proceeds.

### 2.3 The same from the command line

```powershell
chirpwatcher add-bird --name ZF_26251 --root D:/data/ZF_26251 --species "zebra finch" --reference D:/songs/ZF_26251
chirpwatcher watch
```

`add-bird` creates `station.yaml` in the current folder. `watch` runs until you press
Ctrl+C. To analyse what is there once and stop, use `chirpwatcher scan`.

Open the reports from the output folder:

* station page: `chirpwatcher_output/index.html`
* the bird's overview: `chirpwatcher_output/ZF_26251/reports/index.html`

### 2.4 Analysing recordings you already have (offline)

For recordings that are finished (a past experiment, data copied from the recording PC, an
archive), add the birds the same way and analyse them once.

1. **Add each bird** (**Add...** in the control panel, or `chirpwatcher add-bird`). Its
   root can be:
   * the bird's recordings folder (with any day subfolders below it);
   * a `.7z` or `.zip` archive of it (**Archive...** in the wizard). It is read in place,
     never extracted. Compress 7z archives *non-solid* for fast reading
     ([section 10](#10-recordings-in-archives));
   * a folder holding several archives of the same bird.

   One station can hold all your birds, from any experiment, so you can keep one station
   as a catalogue of everything you have recorded. Birds you do not want analysed now can
   stay in the list switched off.

2. **Analyse them**, either:
   * **all birds**: `chirpwatcher scan` (or `--bird NAME` for some), which analyses
     everything not analysed yet, writes the reports and stops. In the control panel,
     **Start watching** does the same and then simply waits for new files: stop it when the
     backlog is done (the station overview shows what is left);
   * **one bird**: its Tools tab, **Analyse everything now**.

   Each recording is analysed once; running `scan` again only picks up what is new, so you
   can stop at any time and carry on later.

3. **Look at the results.** The station page (`<output_root>/index.html`) lists every bird
   with a link to its overview. Its numbers and plots are about *today and the last 30
   days*, made for live watching, so for older experiments open each bird's **overview
   page**: it covers all of the bird's days, whenever they were.

**How long it takes.** On 4 CPU threads, a day of about 12 hours of audio (about 1,800
files) takes about 25 minutes, so a month of one bird is roughly half a day. Raise
`resources.max_threads` on a PC that has nothing else to do, or run Perch on an NVIDIA GPU
(typically 10-30 times faster, [section 13](#13-cpu-and-gpu)). Near-silent files skip
Perch, so quiet recordings go faster. Within each bird the newest recordings are done
first, so the latest days appear first in the reports.

**Without song examples.** For a quick first look, analyse with the species library (or
nothing) as the reference, then pick the bird's own song clips
([5.3](#53-a-bird-whose-songs-you-do-not-have-yet)) and re-score: re-scoring reuses the
stored Perch results and takes seconds to minutes, not another full analysis.

**Live-only features.** Alerts, the healthchecks.io watchdog and the daily digest are for
birds being recorded now. A past bird gets no new recordings, so while the watcher runs it
raises a "no new recording" alert, which by default is critical and takes its
healthchecks.io check down. For such birds, untick *Alerts* in the bird's Settings tab
(`alerts: {enabled: false}` in its overrides), switch the bird off once it is analysed, or
keep past experiments in a station of their own. The station page also marks them amber or
red, since their newest file is old; that only means "nothing new", not a problem.

### 2.5 What to do next

* **Check that song is found correctly.** Open the overview, look at the song score plot
  and play a few bouts above and below the threshold line. If the bird has no song
  reference yet, give it one ([section 5](#5-telling-chirpwatcher-what-song-is)): this is
  the single biggest improvement in accuracy.
* **Set day 0** (hatch date or first day in the box) so the reports show days post hatch:
  the bird's **Settings** tab, *Reference date (day 0)*.
* **Set up alerts** if you want to be told when a recorder stops or a bird stops singing
  ([section 9.3](#93-alerts)).

---

## 3. Stations, birds and folders

### 3.1 A station

A **station** is one file (`station.yaml`) that lists your birds. One watcher process and
one copy of the Perch model serve all of them; each extra process would cost about 2 GB of
memory and a model load.

```yaml
output_root: D:/chirpwatcher_out        # each bird writes to D:/chirpwatcher_out/<name>/
defaults:                               # settings shared by all birds
  resources: {max_threads: 8}
birds:
  - name: ZF_26251
    root: D:/data/ZF_26251
    species: zebra finch
    reference: [D:/songs/ZF_26251]
  - name: NG_152
    root: D:/data/NG_152
    species: nightingale
    threshold: 0.4
    ref_date: 2026-03-14                # day 0
    day_label: dph
    overrides: {tier1: {gate_min_sound_sec: 0.2}}   # any other setting, this bird only
  - name: BF_25-127
    root: D:/data/BF_25-127
    species: bengalese finch
    enabled: false                      # kept in the list, not watched
```

A fully commented example is in [station.example.yaml](../station.example.yaml). You
normally edit the station in the control panel rather than by hand.

Per bird you can set:

| Key | Meaning |
|---|---|
| `name` | The bird's name; also the name of its output folder |
| `root` / `roots` | Its recordings folder(s), archive(s), or a folder holding archives |
| `species` | Its species (see the list above) or a Perch class name |
| `reference` | Folders or files of this bird's song |
| `threshold` | Song threshold (default 0.5; about 0.4 when scored against another bird's song) |
| `ref_date`, `day_label` | Day 0 and its label, e.g. `dph` |
| `enabled` | `false` keeps the bird in the list without watching it |
| `output` | A different output folder for this bird |
| `overrides` | Any other setting, for this bird only |

### 3.2 What goes where

ChirpWatcher only *reads* the recordings folders. Everything it makes goes into the output
folders:

```
<output_root>/
  index.html                  station page: one card per bird
  status.json, watcher.lock   the watcher's state (lets the GUI find a running watcher)
  alerts.log                  every alert that started or ended
  digests/<day>.html, .txt    the daily digest
  species_songs/<species>/    species song libraries
  <bird>/
    chirpwatcher.sqlite       results: files, windows, scores, bouts
    embeddings.sqlite         Perch embeddings (for re-scoring without Perch)
    reports/
      index.html              the bird's overview
      YYYY-MM-DD.html         one page per day
      data/days.csv, bouts.csv
    song_reference/           song clips chosen in the clip chooser (with _sources.json: where each
                              comes from, and _perch_embeddings.npz: their Perch embeddings)
    starter_reference/        starter clips to review
    models/                   trained head, sound map, syllable models, calibration
    song_clips/               exported song clips
    syllable_corrections.json your syllable type corrections
    bird_settings.yaml        exported settings (to move the bird)
```

### 3.3 Station defaults and per-bird settings

Every setting (see [Settings reference](#15-settings-reference)) can be set once for all
birds under `defaults:` and overridden for one bird under its `overrides:`. A few settings
can only be station-wide, because there is a single watcher process: CPU threads, process
priority, device (CPU/GPU), the Perch model and the poll interval. These need a watcher
restart to take effect; everything else is picked up while the watcher runs.

### 3.4 Single-bird config files

Before stations existed, each bird had its own config file (`config.yaml`, see
[config.example.yaml](../config.example.yaml)). These still work with every command. To
move them into a station, keeping all their results:

```powershell
chirpwatcher add-bird -c station.yaml --from-config ZF_26251.yaml NG_152.yaml
```

or open the config in the control panel and answer Yes to "convert into a station".

---

## 4. The control panel (GUI)

```powershell
chirpwatcher gui                  # or chirpwatcher-gui
chirpwatcher gui -c D:/lab/station.yaml
```

The control panel manages the station and the watcher. It does not draw analysis plots:
those are the HTML reports, which it opens in your browser.

### 4.1 Which station it opens

`chirpwatcher gui -c FILE` opens that file. Without one, the toolbar's **On start** menu
decides (and is remembered):

* *An empty station*;
* *station.yaml where it is started* (the default): `station.yaml` (else `config.yaml`) in
  the folder you start it from, else the last station used;
* *The last station used*;
* *A specific file*, chosen once.

If the choice cannot be followed (for example the file is gone), the status bar says what
was opened instead. **Open** (Ctrl+O) opens a file dialog; its arrow lists the last 10
stations (files that were moved or deleted drop off) and has *Clear the list*.

The toolbar's **Theme** switches between auto (follows Windows' app mode), light and dark.
The window title shows the ChirpWatcher version.

### 4.2 Layout

* **Top bar**: **Start watching** / **Stop** the watcher that serves all birds, and **Open
  station dashboard**.
* **Bird list** (left): one row per bird, with
  * a dot: green = new files arriving, amber/red = none for a while, grey = off or no files;
  * a tick box to switch watching on or off;
  * **Add...** (the wizard), **Duplicate...** (same settings, new folder), **Remove**
    (removes it from the station; its data stays), **Export settings...** and
    **Import bird...** ([section 11](#11-moving-a-bird-to-another-place-or-pc)).
* **Station overview**: what the watcher is doing, the backlog, CPU and memory use, free
  disk, and one row per bird: song today, first and last song, song so far against the
  usual by now, files today, time since the newest file, files waiting, errors, active
  alerts and a 7-day song sparkline. Below it, the watcher log and what each
  healthchecks.io check was last told. Buttons send the daily digest and a test alert.
  Double-click a bird to open it.
* **Station defaults**: every setting, with a help tooltip on each (advanced ones hidden).
  Settings marked "(all birds)" cannot differ between birds. **Set up GPU (WSL)...** is here.

### 4.3 A bird's tabs

* **Overview**: today's numbers, the last 7 days, buttons to open its reports and folders.
* **Settings**: folder(s), species, on/off, output folder, day 0, experiment events,
  alerts, then every other setting with an *override* tick box. Unticked rows show,
  greyed, the value inherited from the station defaults.
* **Filenames**: how the newest files are read with this bird's settings, even unsaved
  ones. Use it to check a new filename format.
* **Song reference**: what the bird is scored against now (its own songs, the species
  library, or Perch's species score), the reference folders, the threshold, *re-score* and
  *re-flag*, the species library, the starter-clip steps and **Choose clips...**
  ([section 5.2](#52-choosing-song-clips-in-the-control-panel)).
* **Tools**: analyse everything now, rewrite reports, re-run Perch, rebuild the sound map, train a
  song head, export tables and song clips, song development (update plots, tutor
  similarity, redo syllables).

### 4.4 The watcher runs on its own

The watcher is a separate background process. Closing the control panel does not stop it;
reopening the panel finds it again (through `status.json` and `watcher.lock` in the
station output folder). Saved changes to birds reach the watcher at its next check,
without a restart.

**Stop** finishes the file being analysed and stops. If files were analysed since a bird's
reports were last written, it asks whether to update those reports first (only the days
with new results and the overview are rewritten). *Stop now* skips that; the next start
brings them up to date. While it updates them, the button turns into *Skip reports*.

**Start watching** does not rewrite every report either. Each bird's reports remember up to when
they are complete (`reports/.reports_state.json`), so at start only days with newer results
and the overview are written. All pages are rewritten only the first time, and when a
setting the pages show has changed (threshold, day 0, song and report settings). After an
update of ChirpWatcher, only each bird's overview is rewritten; **Rewrite all reports**
(Tools tab) gives the day pages the new version's look too.

### 4.5 Tools never need the watcher stopped

A command on one bird (re-score, train, starter clips, scan...) takes that bird's
`busy.lock`. The watcher pauses just that bird, keeps the others going, and reloads the
bird's scorer when the command is done. If the watcher is in the middle of a batch for that
bird, the command waits for the batch (about a minute).

A bird with a problem (missing reference folder, unreadable recordings folder) is shown as
an error in the panel and on the station page; the other birds carry on. Fix it and save
the station to retry.

---

## 5. Telling ChirpWatcher what song is

Every analysed 5 s window gets two scores:

* **vocal**: Perch's own score for the bird's species (`perch.target_labels`; zebra finch
  = `Taeniopygia guttata`). It responds to any sound of the species, calls included, so the
  reports use it to separate "calls only" from "no bird sound".
* **song**: how song-like the window is, by one of three methods, chosen automatically
  (`song.method: auto`) in this order:
  1. **trained**: a small classifier trained on this bird (if one exists);
  2. **reference**: similarity to song examples: the bird's own, or else its species
     library;
  3. **zero_shot**: Perch's species score. This is only a fallback: for zebra and
     Bengalese finches it scores calls higher than song.

A window counts as song when its song score is at or above the **threshold** (default
0.5). A file with at least one song window is a song file.

### 5.1 The song reference (recommended)

Give the bird a folder of its own song recordings (any length; WAV or FLAC). No calls or
noise need labelling. The reference is "purified" (the least song-like windows, such as
calls between motifs, are dropped) and cached.

* In the control panel: the bird's **Song reference** tab, or the **Add...** wizard.
* In the station file: `reference: [D:/songs/ZF_26251]`.
* From the command line: `chirpwatcher edit-bird ZF_26251 --reference D:/songs/ZF_26251`.

After changing the reference, **re-score** (seconds to minutes; no Perch run, the stored
embeddings are reused):

```powershell
chirpwatcher rescore --bird ZF_26251
```

### 5.2 Choosing song clips in the control panel

**Choose clips...** on the Song reference tab picks song examples without another program.

* **Right side**: a list of clips, each with its spectrogram and a tick box. Click a clip to
  hear it (a line follows the sound); arrow keys move, space ticks/unticks. Load the
  starter clips, the bird's current reference or the species library into the list.
* **Playing part of a clip**, as in the report pages' player: click a spectrogram to play
  from that point; drag over it to play just that part, which stays marked (Enter plays it
  again; right-click > *Clear the mark*).
* **Saving just the song**: a clip with a marked part is saved as **only that part**, so a
  call or noise next to the song stays out of the reference (the row says so, in blue).
  Mark the song, leave out the rest. To trim clips that are already the reference, load
  *This bird's reference*, mark the part to keep and save: the whole clips go to
  `_removed_clips` (not deleted).
* **Left side**: the bird's **sound map** (every analysed window placed by how it sounds,
  [section 7.5](#75-the-sound-map)), or with *Map: song bouts* its **bout map** (one dot per
  song bout, heard from its start with the sound around it masked: a lasso adds whole bouts;
  built on request, see 7.5). Point at a dot to see its spectrogram (click or drag
  over that one too), click to hear it, draw around dots to add them to the list (up to N,
  spread over the days), or add N windows of a cluster.

* **Song bouts**: under each clip taken from a recording, green bars show the song bouts
  found in it ([section 5.8](#58-song-files-bouts-and-song-time): song cut where it starts and ends, calls and noise around it
  left out). Right-click a clip to **mark a bout** (only that is then saved) or to
  **replace a window by its whole bout**, also when the bout runs past the 5 s window.
  **Windows → song bouts** does that for every clip in the list (clips without a bout
  stay as they are), and on the map, *as their song bouts* (next to *Add from cluster*)
  makes a lasso or a cluster add the bouts in those windows rather than the windows. A
  reference made of bouts holds just song. A bout longer than 5 s is scored by Perch as
  several 5 s windows, all of them song.
* **Below the list: the current reference**, the clips the bird is scored against now (its
  own, else the species library), to look at and listen to (click, or drag over a
  spectrogram, as above). *Show: list / on the map* turns the list and the map's stars on
  and off.
* **Stars on the sound map** mark where the reference clips land (the one selected in the
  list is ringed). They are only to look at: they cannot be hovered, picked or lassoed. A
  clip that is exactly an analysed 5 s window sits on that window's dot; any other clip
  (a marked part, a clip copied in by hand) is placed among the windows that sound most
  like it, from its Perch embedding. Clips with no embedding yet are listed but not on the
  map: **Embed N...** runs Perch on just those (`chirpwatcher embed-reference`).

Each reference folder keeps two small files next to the clips: `_sources.json` (where in
which recording each clip was cut, written when clips are saved) and
`_perch_embeddings.npz` (each clip's Perch embeddings, also used by the song scorer, so a
clip added later is the only one embedded again). For a folder ChirpWatcher may not write
in (an archive, a folder inside the recordings) the embeddings go to
`<bird output>/models/ref_embeddings/` instead. A clip copied in by hand is found by its
name when it follows `<recording>__<start>[-<end>]s.wav`.

Untick everything that is not song, then:

* **Save ticked as this bird's song reference**: writes WAV clips (5 s windows, or their
  marked parts) to `<bird output>/song_reference/` (added to or replacing what is there),
  makes it the bird's reference and offers to re-score. Each clip is named after where it
  comes from: `<recording>__<start>-<end>s.wav`, in seconds of that recording. Perch
  scores 5 s at a time: a part shorter than that is padded with silence;
* **Add ticked to the species library** (below);
* **Move unticked out of the folder**: when the list was loaded from a folder, moves the
  unticked clips into a `_removed_clips` folder next to it (never to the bin, and never
  inside a recordings folder).

### 5.3 A bird whose songs you do not have yet

ChirpWatcher can propose the bird's own most song-like clips from what it has already
analysed:

```powershell
chirpwatcher starter-reference --bird NG_152
chirpwatcher starter-reference --bird NG_152 --like path/to/one_song.wav
```

The clips go to `<bird output>/starter_reference/<bird>/`. Then, in the control panel
(Song reference tab, "2. Choose the song clips..."): untick what is not song, save as the
bird's reference, re-score. By hand: listen, delete anything that is not song, then

```powershell
chirpwatcher edit-bird NG_152 --reference <the starter folder>
chirpwatcher rescore --bird NG_152
```

Nothing is scored with the starter clips until you make them the reference. By default the
clips are seeded from the windows with the most bird sound; with `--like` (or when the
species library has songs) from windows similar to those examples.

### 5.4 Species song libraries

Each species has a song library shared by all its birds:
`<station output>/species_songs/<species>/` (for example `species_songs/zebra finch/`). It
is created empty, with a README. Fill it from **Choose clips...** ("Add ticked to the
species library") or by copying WAV/FLAC files or archives into it. Then:

* a bird **without its own reference** is scored against the library rather than
  Perch's species score. Another bird's song scores lower than the bird's own, so use a
  threshold of about 0.4;
* starter clips for a new bird are seeded from the library;
* a bird with its own reference ignores the library.

Re-score the birds after changing the library; the watcher uses the change for new files
within a minute. `chirpwatcher species` lists the libraries and how many songs each has.
`song.reference.use_species: false` turns libraries off; `song.reference.species_dir` puts
them somewhere else.

### 5.5 Choosing the threshold

Try other thresholds instantly; stored scores are reused and Perch does not run:

```powershell
chirpwatcher rethreshold --bird ZF_26251 --threshold 0.55 --save
```

`--save` stores it in the station. Then look at the overview's song score plot (score of
every bout and file against time, with the threshold line) and the day pages' "max song
score per file" plot: near misses show up just under the line.

### 5.6 A trained song head (optional)

One reference cannot always separate short song phrases from calls. A small classifier
("head") on the Perch embeddings can.

**Without labelling**, when the bird already has a reference:

```powershell
chirpwatcher train --bird NG_152 --from-scores      # GUI: the bird's Tools tab
chirpwatcher rescore --bird NG_152
```

This uses the bird's own windows that the reference is sure about (score 0.7 or more =
song; a random 3000 below 0.3 = not song). On nightingale NG_152 it raised correct
classification of borderline windows from 80% to 90%. Tune with `--song-above`,
`--not-song-below` and `--max-not-song`.

**With labelled clips**:

```powershell
chirpwatcher sample --bird ZF_26251 --n 150 --out labels
# sort labels/to_label/* into labels/song and labels/not_song
chirpwatcher train --bird ZF_26251 --song labels/song --not-song labels/not_song
chirpwatcher rescore --bird ZF_26251
```

The two can be combined (`--from-scores` plus `--song`/`--not-song`). Once a head exists,
the bird uses it. To go back to the reference, delete
`<bird output>/models/song_head.joblib` and re-score.

### 5.7 What to expect, by species and age

From tests on 2 zebra finches, 2 Bengalese finches and 2 nightingales:

* **Adult zebra and Bengalese finches**: the starter clips were all song. With them as the
  reference, song and calls separate cleanly (song 0.7-1.0, calls below 0.45).
* **Another bird's song as the reference** (same species, e.g. the species library):
  works, on a lower scale. Song still separates clearly from everything else, but at 0.5,
  12-34% of the song is missed. At about 0.4 it agrees with the bird's own reference at
  88-100% recall and 86-100% precision. Fine for a bird's first days; switch to its own
  clips once you have them.
* **Juveniles** (plastic song, subsong): an adult's song is a poor reference (zebra finch
  ZF_26256 at about 55 dph scored at most 0.7 against an adult, and its calls nearly as
  high). Seed the juvenile's own clips with `starter-reference --like <adult song folder>`,
  check them and use those: its song then scored 0.6-0.93 and its calls stayed below 0.55.
  Refresh the reference now and then while the song is changing. For subsong, follow the
  vocal score and sound time ("calls only" column) instead; with the tutor's song as the
  reference, the song score over days is a rough learning curve.
* **Nightingales**: Perch's species score is about 1 for every window, noise included, so
  it says nothing. Their song is too varied for a seed from bird sound alone: use `--like`
  with one or two of the bird's songs. Their song scores 0.4-0.5 against one average, so
  song minutes at 0.5 are a lower bound; a threshold of 0.4 counts more of it.

Song played back to the bird at night is detected as song (it is song). Exclude it by time
of day when reading the reports.

### 5.8 Song files, bouts and song time

A file is only the unit of recording: one 30 s file can hold one motif, another twenty. So
the reports count three things:

* **song files**: files with at least one song window;
* **song bouts**: stretches of song inside a file (one or more motifs, not a motif count);
* **song time**: the summed length of the bouts, i.e. how long the bird sang.

How bouts are cut:

1. The sound (tier 1) inside song windows is cut into runs. Runs closer than
   `song.bout_gap_seconds` (0.5 s) are joined; runs shorter than `song.bout_min_seconds`
   (0.3 s) are dropped.
2. **Edges by what the sound is** (`song.refine_edges`, on). Loudness alone puts noise,
   wing flaps and calls next to the song inside the bout, and cuts song at a 5 s window
   edge. So each sound event at a bout's edge is given to Perch on its own and compared with
   the bird's song: from each edge, events that are not song are dropped up to the first
   song event, then nearby song events beyond the edge are added. A "bout" with no song in
   it is removed.
3. **Intro notes** (`song.refine_keep_intro`, on): notes just before the first song syllable
   that score between non-song and song stay in the bout.
4. **Splits** (`song.refine_split`, on): only song holds a bout together. Where the song
   stops for 0.5 s or more, the bout is split, even when calls or noise fill the pause.
5. **Across files** (`song.join_files`, on): a bout that runs from the end of one recording
   into the next is one bout when the recordings are back to back (the next starts within
   0.1 s of the end of the previous). It counts with its first recording, and the player
   shows the recordings as one, with a dashed line where one ends.

Refining costs about 4-5 Perch inputs per bout. Its thresholds are calibrated per bird from
its own data (saved in `models/refine_calibration.json`; `song.refine_threshold` and
`song.refine_intro_threshold` fix them instead). Until a new bird has enough song to
calibrate (8 good bouts and 8 recordings without song), its bouts are first-pass only; they
are refined once it has.

After changing `bout_*` or `refine_*` settings, re-cut the bouts (no Perch run for events
already scored):

```powershell
chirpwatcher bouts --bird ZF_26251
```

After `rescore` or `rethreshold` bouts are re-cut automatically. `join_files` settings need
no re-cut; they apply when the reports are next written. Older song files are also refined
by the watcher, a few hundred at a time, when it has no new recordings to analyse.

---

## 6. Watching recordings as they arrive

This section is about live use. For recordings that are already complete, see
[2.4](#24-analysing-recordings-you-already-have-offline).

```powershell
chirpwatcher watch           # or Start watching in the control panel
```

* **Only finished files.** Chirp writes each recording to a `.tmp` file and renames it to
  `.wav` when it is complete. As a safety margin (and for recorders that write in place,
  like SAP) a file must also be unchanged for `watch.settle_seconds` (5 s) and its size must
  match its WAV header. Files that fail are retried until `watch.invalid_grace_seconds`
  (10 min) have passed, then counted as errors.
* **Newest first.** Each poll (`watch.poll_seconds`, 30 s) finds new files for every bird,
  then works through them in batches of 100, round-robin across birds and newest first. This
  morning's files of every bird are done before anyone's old backlog.
* **Reports stay current.** Pages of days with new results are rewritten every
  `watch.today_report_minutes` (5), the overview every `watch.overview_report_minutes` (30).
  Each day page says "analysed up to HH:MM / N pending".
* **Live edits.** Adding, disabling or changing a bird is picked up at the next poll.

With the default 4 threads, a day of about 1,800 files (about 12 h of audio) takes about
25 minutes of CPU spread over the day, so the backlog at any moment is a few files.

Ctrl+C on `chirpwatcher watch` updates out-of-date reports before it stops.

---

## 7. Reading the reports

### 7.1 Opening them

* **Station page**: `<output_root>/index.html` (control panel: **Open station dashboard**).
* **A bird's overview**: `<bird output>/reports/index.html`.
* **A day**: `<bird output>/reports/YYYY-MM-DD.html` (links from the overview).

Every page has a **light / dark / auto** switch in its top right corner, remembered by the
browser. Pages written before 0.18 get it after **Rewrite all reports**.

### 7.2 The station page: today at a glance

One card per bird: song so far today against the **usual by now** (the median of the 7
days before at the same time of day; green at 70% or more, amber from 35%, red below), and
against the **song model** (its p-value; see *Little song* in 9.3),
first song, newest file, alerts, and a plot of every bird's song so far against its usual
curve, plus the last 30 days side by side.

### 7.3 A bird's overview

The overview is grouped into sections (Day by day, Time of day, Every bout, Sound map, Song
development, Song examples, Days). A **Contents** sidebar on the left (on narrow windows:
the *Contents* button at the bottom right) jumps to each section and panel. *hide* next to a
heading folds a section (*fold all* / *show all* in the contents); the browser remembers it.
Links such as `index.html#map`, `#development`, `#syllables` or `#syntax` open the page at
that place.

What it shows:

* **Daily totals**: recorded hours, song time, bouts, song files.
* **Heatmap** of day x time of day: song time, bouts, song files, files or recorded time,
  in 5 to 60 minute bins.
* **Song so far** by time of day, one line per day: the focus day in red (the latest, or any
  day picked in *focus*), the days before it in blue, a grey band for the middle 50% of the 7
  days before it, and a line saying how the focus day compares by then. Hover lists every day
  at that time.
* **Song so far against the model**: any recorded day (pick it in *day*) as the song model
  judged it live, learned from the days before only. Each day is worked out once and kept in
  `reports/song_model_days.json`, so only new days take time (a bird singing an hour a day:
  about half a second a day, the first time):
  * the day's song so far, the model's expected song and its **90% range**: the middle 90% of
    what the model expects by each time of day (song on its lower edge has p = 0.05, on its
    upper edge p = 0.95);
  * the **alert line** (red dotted): the song so far at which p = `alerts.low_song_p`. Song
    below it raises the alert, from the time the day is judged;
  * the old usual (grey dotted, the median of the 7 days before) for comparison;
  * below, the model's p-value through the day: solid from when the day is judged, dotted
    (shown, not judged) before, from about the bird's usual first song. *surprise* shows it as
    -log10 p instead: 2 is p = 0.01, 3 is p = 0.001, higher is more unusual.
* **Raster**: one dot per bout (size = bout length) or per song file, time of day going up,
  spread sideways by density so busy hours stay readable.
* **Song score plot**: score of every bout or file against date and time, song and not
  song, with the threshold line. Shows near misses and how the detector behaves over the
  days. Zoomed in to under three days, the axis shows time of day.
* **Bout lengths** per day: box = middle 50%, whiskers 5-95%, a line through the medians;
  linear or log axis.
* **First and last song** of each day: grey bar = recorded, pink band = the middle 90% of
  the day's song, triangles = first and last bout.
* **Sound map** ([7.5](#75-the-sound-map)) and **song development**
  ([section 8](#8-song-development-syllables-and-syntax)).
* **Song examples**: one spectrogram per day (the best-scored bout), each with a player.
* **Experiment events** ([9.1](#91-experiment-events)) as labelled dotted lines on every day
  axis.

### 7.4 A day page

Song time, bouts and files through the day (with bin size buttons), the max song score per
file with the day's song bouts, eight spectrogram examples spread over the day, and the
files with the most song (▶ opens one in the player).

### 7.5 The sound map

The bird's analysed 5 s windows (those with sound) as dots placed by how they sound to Perch
(a UMAP of the embeddings): song, each call type and noise form separate islands. Colour
the dots by song score, song/not song, bird-sound score, day, or cluster (islands found
automatically). Click legend entries to hide or isolate clusters. A table gives each
cluster's share of song windows.

The map holds at most `map.max_points` (15,000) windows spread over the days. It is cached
and rebuilt with the overview when the windows with sound have grown by 25% (about 15 s),
or with `chirpwatcher map`. Re-scoring recolours it without a rebuild. With song
development on, a **day slider** under the map shows one day in red over the earlier days in
grey; ▶ steps through the days, so you can watch the song island form.

**The bout map** (the overview's *Bout map* section, once one is built, and the control
panel's clip chooser, *Map: song bouts*). In the report, hover a dot for the bout's
spectrogram (with its syllables' letters, when the syllable analysis of §8.2 cut that bout;
the bout map takes those bouts first when it picks its sample) and click it to open the bout
in the player; colour by bout length, day, bout
score or cluster, with a table of the clusters. A **Day** slider under it (with *play*)
shows one day's bouts in red, earlier days grey and later ones hidden, to watch the song's
bouts gather and move as the song develops. The sound map's
windows are cut at 0, 5, 10 s... of each recording, whatever is in them: where a bout falls
in its windows is chance, and most windows also hold silence, calls or noise next to the
song. The bout map has one dot per **song bout**, and Perch hears each bout on its own:

* 5 s inputs aligned to the bout: the first starts 0.1 s before its onset, the next ones
  5 s later each, the last ends with the bout;
* everything outside the bout is replaced by the recording's own quiet background, so a call
  or a cage noise next to the bout does not count;
* the bout's embedding is the mean of its inputs (`map.bout_embedding: mean`), or only the
  first one (`first`: the start of the song, the same length for every bout).

So renditions of the song land together however they fell in the recording, and a dot you
add to the clip list is exactly that bout. It needs a Perch run on each bout (1-3 inputs
for a typical bout), so it is built on request, from the clip chooser or with
`chirpwatcher bout-map` (`--points N`, `--embedding mean|first`). It holds at most
`map.bout_max_points` (3,000) bouts spread over the days. Embeddings are kept in
`models/bout_embeddings.npz`, so a rebuild embeds only bouts it has not seen (switching
`mean`/`first` needs no Perch run). Bouts re-cut since the map was built drop out of it.

### 7.6 Spectrograms and playback

**Song examples.** Each example shows its whole file (scroll sideways). Every bout in it has
red edge lines and a labelled red bar under it (solid for the example bout, pale for the
others). Play starts at the bout and a line follows the sound; click the spectrogram to play
from there; drag over it to play just that part.

**Any dot.** With *Show spectrograms* ticked (above the raster; on by default), pointing at
a dot of the raster, the song score plot or the sound map shows that bout's (or file's)
spectrogram. Click the dot to open the whole file in the player, the clicked bout solid and
the others pale (a sound-map dot is a 5 s Perch window, shown in a lane under the bouts).
Esc closes it.

**How the page reads your recordings.** The pages read the WAV files they need and draw them
in the browser; nothing besides a small `recordings.js` list is saved next to the reports.

* Normally it reads them through ChirpWatcher's **recordings server**: a small web server on
  this computer (127.0.0.1, port 8790) that the control panel starts by itself. It keeps
  running after the panel closes and stops after a day unused (`chirpwatcher serve` runs it
  by hand). It serves only audio files and archives, read-only, and only to pages that carry
  the token in `~/.chirpwatcher/serve.json`, so other web sites cannot read them. The bar
  above the plots then says "where they were analysed (read through ChirpWatcher)".
* Without the server (control panel not opened for a day, or the reports copied to another
  PC), a page opened from disk asks once: click **allow folder...** and choose the
  recordings folder (or any folder above or below it, e.g. the whole data folder, or where
  the data is now if it moved). For a bird whose recordings are in an archive there is also
  **allow archive...**.
* Chrome and Edge remember allowed folders per bird; × next to one removes it. Firefox and
  Safari ask on each visit.
* Recordings inside a `.7z`/`.zip` archive are read from the archive: the page reads the
  archive's file list once (about half a second for 50,000 files), then only the bytes of
  the recording you point at.

### 7.7 Days since day 0

Dates can also be shown as days since a reference date (days post hatch, days in the box).
The overview has a bar to show dates, day numbers or both, and to change day 0 and its label
(kept in that browser, for every page of the bird). Day 0 comes from, in order:

1. the bird's `ref_date` (control panel: Settings tab; command line:
   `chirpwatcher edit-bird NAME --ref-date 2026-03-14 --day-label dph`);
2. Chirp's day folders: when Chirp has a reference date it saves into folders like `day_0`,
   `dph46` or `rec_day_12`, so day 0 = file date minus the folder number.

A date set only in the page lives only in that browser; set `ref_date` to make it permanent.

### 7.8 Tables

`reports/data/days.csv` and `bouts.csv` are rewritten with every overview, for your own
statistics ([9.6](#96-tables-and-clips)).

---

## 8. Song development, syllables and syntax

The overview's *Song development* section is on by default (`development.enabled: false`,
or the bird's Settings tab, turns it off). It is aimed at juveniles learning to sing, but
works for any bird.

### 8.1 Similarity, variability, change

* **Similarity to the target song** per day (median and middle 50% of up to
  `development.per_day` song windows; cosine similarity of Perch embeddings). The target is
  the tutor's song when `development.tutor` lists folders of it (embed them once with
  `chirpwatcher development --tutor`), else the bird's own song of its last
  `development.target_days` days. It rises to a plateau as the song settles.
* **Variability within the day** (falls as the song becomes stereotyped) and **change from
  the day before**.
* The **day slider** on the sound map.

### 8.2 Syllables and syllable types

A sample of bouts (`development.syllables.bouts_per_day` per day) is cut into syllables
where the sound rises `threshold_db` above the bout's quiet. Syllables that look alike
(spectrogram shape and length) are grouped into **types**, lettered A, B, ... in song order
(A usually comes first in a bout).

Plots: the **syllable map** (colour by type, day or duration), each type's **share per day**
(stack order: song order, by share, or by share each day), each type's **duration and mean
frequency** over the days, and a table with each type's average spectrogram.

On the syllable map:

* **Point** at a dot to see the syllable zoomed in, with bars marking it and the bout's other
  syllables, each with its type letter (`?` = unsorted).
* **Click** a dot to open the player, docked at the bottom of the window. It plays the
  syllable; ▶ (or space) plays on. **S** / **B** play the syllable or the whole bout,
  **←** / **→** move to the previous/next syllable (or click its letter above the
  spectrogram; this syllable's own letter plays it again), *speed* slows playback to ½ or ¼. The
  bout's way through the map is drawn as a grey line, a blue ring follows the syllable
  playing, and a small copy of the map beside the spectrogram shows the same path.
* **Select a region** with *box select* or *lasso* (top right of the map): a panel shows how
  many syllables it holds, the share of each type, the days they come from, and a gallery
  of 40 random ones at one time scale (*+ 40 more*, *↻ new pick*). *▶ play all* plays them
  one after another with a gap you choose. Double-click a spectrogram to open it in its
  bout; double-click the map to clear the region.

### 8.3 Correcting the types

Automatic clustering tends to split one syllable into several types more often than it
merges two. **✎ Correct the types...** (above the map) lets you put that right, and the
correction holds for the days to come.

1. **Merge** one type into another (or into *not a syllable*), **Rename** a type, or draw a
   box or lasso on the map and **move** the syllables in it to a type, a new type, *not a
   syllable* or *unsorted*. Each change recolours the map at once and is listed (× undoes
   it).
2. **Save corrections**: writes `syllable_corrections.json` into the bird's output folder
   (Chrome and Edge write it there after you choose the folder once; other browsers
   download it, and you move it there).
3. The next time the syllables are redone (the watcher's next update, or Tools, **Redo
   syllables now**), your labels become **reference examples** and every syllable, including
   those of later days, is typed by a vote of its 7 nearest examples. A syllable stays
   *unsorted* when no type has 60% of the vote (*unsure*) or when it is far from all
   examples (*far*). Far syllables that form a group appear as a new type (*new 1*,
   *new 2*...) for you to name or merge.
4. **Following the song** (`development.syllables.follow_song`, on): syllables typed surely
   count as extra, half-weight examples, so a type that drifts as the song develops keeps
   its syllables. A genuinely new sound stays far, and syllables between two types stay
   unsorted: those are your call.

Save again after each round. The hover text says how each syllable got its type (*your
label*, *typed from your labels*, *by following the song*, *unsure*, *far*). To start over,
delete `syllable_corrections.json` and `models/syllable_reference.npz`.

Helpers above and below the map:

* **Suggested merges**: pairs of types that sound alike *and* sit in the same places in the
  song, best first, with their average spectrograms, *▶ in turn* and *merge X into Y*.
* **Since your last correction**: how later days' syllables were typed, new types waiting
  for a name, **islands of the map with none of your labels** (with *▶ 6* and *select on the
  map*), and the types that moved most.
* **Distance from your examples**: per type and day, how far its syllables are from your
  nearest example (2 = where *far* starts). A type that rises over the days is changing:
  worth a listen, and a new round of corrections now and then.

### 8.4 Syntax

The order of syllables within bouts, looked at both ways:

* Two **transition matrices**: **next syllable** (how often each type follows, or the bout
  ends) and **previous syllable** (how often each type came just before, or the bout
  started). In song order a fixed song is a diagonal. A slider shows one day at a time.
* A **directed graph**: a circle per type (size = how common), an arrow per transition
  (width = probability). Weak arrows can be hidden below a probability, automatically
  (Otsu's threshold), below a share of each syllable's strongest transition, when not above
  chance, or when seen fewer than *n* times. Two layouts (*song flow* or *as on the syllable
  map*); point at a syllable to see only its arrows; drag to move it.
* **Hear the graph** (with *Show spectrograms* on): point at a syllable for its most
  typical rendition, click to hear it. *⚄ Generate a song* walks the graph from start to
  end, drawing each next syllable by how often it follows, and plays it with the bird's usual
  gaps. Or type a sequence (`A B C D` or `ABCD`) and play it.
* *Show the main transitions on the map* draws the graph's arrows on the syllable map.
* A table per type: usual previous and next syllable, the entropy of each, and whether it
  is a **branch point** (next less certain than previous) or a **meeting point** (the other
  way round).
* Per day: **entropy** (falls as the order becomes fixed), **consistency**, **change from
  the day before** and **difference from the last days** (Jensen-Shannon divergence), and
  **linearity**.
* The most common runs of 4 syllables, with their share on the first and the latest day.

### 8.5 When it is updated

The embedding sample is updated incrementally (seconds). Syllables are redone with the
report when a new day of song has come in or the bouts grew by a quarter (only new bouts are
read), when more than a fifth of the bouts they were cut from are gone (the bouts were re-cut,
for example after a new song model or new thresholds), and when new corrections are saved. To redo them at once, for example after
changing syllable settings:

```powershell
chirpwatcher development --bird ZF_26256 --syllables     # GUI: Tools, Redo syllables now
```

---

## 9. Experiment tools: events, alerts, digest, exports

### 9.1 Experiment events

List what happened when; every day plot of the bird draws it as a labelled dotted line.
Control panel: the bird's Settings, *Experiment events*, one per line. Station file:

```yaml
overrides:
  report:
    events:
      - 2026-07-18 tutor removed
      - 2026-07-21 09:30 surgery        # with a time of day
```

### 9.2 Today at a glance

See [the station page](#72-the-station-page-today-at-a-glance) and the control panel's
station overview.

### 9.3 Alerts

The watcher checks every bird about once a minute and reports when a problem starts and
when it is over: in the watcher log, `alerts.log` in the station output folder, the control
panel and the station page.

```yaml
defaults:
  alerts:
    active_hours: [7, 21]          # awake hours (lights on); the rest is sleep time
    no_files_minutes: 30           # no new recording for this long (default: watch.stale_minutes)
    no_song_by: "10:00"            # no song yet by then (while recordings come in)
    low_song_method: model         # little song judged by the model (p-value), or "percent"
    low_song_p: 0.01               # model: alert when the song so far is this improbable
    low_song_percent: 30           # percent: song so far under 30% of the usual by now
    error_files: 20                # unreadable files in a day
```

`active_hours` are the bird's **awake hours**; the rest is sleep time, when no recording or song
is expected: no alerts then (but errors), and *no new recording* counts awake time only. With
`[7, 21]` and 30 minutes, after a last file at 20:50 a silent morning first alerts at about 7:20
(10 awake minutes that evening and 20 that morning), not as soon as the lights come on; the alert
says both times: "no new recording for 31 min of awake time (newest 10.5 h ago)".

**Little song, two ways.** Both are computed all the time and shown side by side (the pings,
the station page, the control panel); `low_song_method` picks which one raises the alert.

* **percent** (the old way): song so far below `low_song_percent` of the median of the 7 days
  before at the same time of day (only once that usual is at least 5 minutes).
* **model** (the default): how improbable today's song so far is for the time of day, as a
  p-value; the alert comes below `low_song_p` (0.01), and only while recordings come in. The
  model learns, day by day, the bird's usual song by each time of day and how much it varies:
  bouts come in clusters and whole days run high or low, so early in the day, when little song
  is expected yet, the range is wide, and later it narrows to the bird's day-to-day spread. A
  steady bird is held to a narrower range than an erratic one.
  * Past days are weighted by age: a day's weight halves every `song_half_life_days` (7).
    Only days whose recordings cover the bird's singing hours are learned, so a recording that
    stopped at noon is not taken for a quiet day; it needs about 3 recent such days.
  * An unusually low day does not widen the range (low days are what is tested for).
  * `song_adapt: up` (default): after two days in a row of clearly more song, the old days are
    mostly forgotten, so a lasting rise is learned in days. A lasting drop is not learned that
    fast: it keeps being reported until it ages out (`both` learns drops fast too; `off` never).
  * Today is judged once the bird's usual day has reached `song_judge_from_percent` (10) of
    its song: a clock time, the same whatever today brings (for a bird singing 63 min a day,
    from the time it has usually sung 6.3 min: about 8:30). Before then a late start is common
    and the model, which does not know how much the waking time varies, is too sure. Replayed
    on the 7 birds: with 5% the alerts on the days that ended under half the usual came at a
    median 8:10 instead of 8:55, with one needless alert in 161 days (a day that ended at
    124% of usual); 2% did the same as 5%, and 1% added alerts on two days that ended near
    usual (88%, 98%); 15-30% alerted later and caught no more.

  Replayed on the past days of 7 birds, the model (p < 0.01) alerted on 11 days, none of which
  ended at or above the bird's usual, and its first alert came at a median 8:55; the 30% rule
  alerted on 14, 3 of which ended at or above usual, first at a median 9:20.

### 9.4 Alerts off the PC: healthchecks.io

An alert sent by the watcher cannot tell you that the PC restarted for an update, was
switched off, or that the watcher crashed. So ChirpWatcher reports to a
[healthchecks.io](https://healthchecks.io) check (free, or self-hosted Healthchecks), which
does the judging:

* While the watcher runs **and nothing critical stands**, it pings the check every
  `ping_minutes` ("all is well", with a short status of each bird). If the pings stop for
  longer than the grace period set on healthchecks.io, you are notified.
* Each bird's status, and every alert, says how much it sang today against its usual by
  this time, e.g. `song today 12.0 min, usual by now 16.7 min (72%, normal); a whole day
  usually 50 min` (above usual from 130%, normal from 70%, low from 35%, very low below).
* A **critical** alert takes the check down at once; it stays down until the alert is over.
  Every other alert, and every "ok again", is an entry in the check's timeline that notifies
  nobody.
* A frozen watcher goes quiet rather than saying "all is well".
* How you are told (e-mail, phone app, ntfy, Slack, Teams, Telegram...) is set up on
  healthchecks.io as the check's integrations.

**Setting it up**

1. Create a check on healthchecks.io. Set its **Period** to 5 minutes and **Grace** to about
   30 minutes, and add the integrations you want.
2. Put its ping URL in the station (control panel: Station defaults, *Alerts*), or in the
   environment variable `CHIRPWATCHER_HC_URL`:

   ```yaml
   defaults:
     alerts:
       url: https://hc-ping.com/<uuid>
       ping_minutes: 5
       rules:                       # critical | log | local | ignore
         no_files: critical         # these are the defaults
         processing_stopped: critical
         no_song: log
         low_song: log
         error_files: log
   ```

3. **Send test alert** in the control panel (or `chirpwatcher alerts --test`) and look for
   the entry on the website. A test never says "all is well", so it cannot bring a check
   that is down for a real reason back up.

What the rules mean: `critical` = go and look now; `log` = read when you look; `local` =
stays on this PC (alerts.log, control panel, station page); `ignore` = only in alerts.log.
Keep `critical` for what cannot wait: while something critical stands the check is already
down, so the watcher dying in that time would go unnoticed. Any bird may override a rule
(e.g. `no_song: critical` for one bird).

Stopping the watcher posts a "stopped" entry and the check goes down after its grace: pause
the check on healthchecks.io before a planned stop.

**A station shared by a few people.** Each person creates their own check and puts its URL
on their birds (the bird's Settings, *Alerts*). Birds without a URL use the station's;
birds with the same URL share one check, which hears only about them.

```yaml
defaults:
  alerts: {url: https://hc-ping.com/<lab-uuid>}
birds:
  - name: ZF_26251
    overrides: {alerts: {url: https://hc-ping.com/<anna-uuid>}}
```

A bird switched off stays on its check as "not watched". The URL is not part of a bird's
exported settings; set it again where the bird is imported.

The old `alerts.webhook_url` and `alerts.command` settings were removed in 0.15: the watcher
refuses to start while either is set. Add the same destination as an integration of the
check and remove the setting.

### 9.5 Daily digest

When a day ends the watcher writes `digests/<day>.html` and `.txt` in the station output
folder: per bird song minutes, bouts, change from the day before and from the 7-day median,
first and last song, files, hours recorded, errors and the day's alerts. With
`digest.send: true` it is also put in the healthchecks.io timeline and/or e-mailed:

```yaml
defaults:
  digest:
    send: true
    email: {to: [me@example.org], from: chirpwatcher@example.org,
            smtp_host: smtp.example.org, smtp_port: 587, username: chirpwatcher,
            password_env: CHIRPWATCHER_SMTP_PASSWORD}
```

The password is read from the environment variable named by `password_env`, never from the
file. `chirpwatcher digest --send` sends yesterday's digest by hand.

### 9.6 Tables and clips

* **`reports/data/days.csv`**: per day: day number, files, recorded hours, song files, song
  minutes, bouts, median and mean bout length, first and last song, the times by which 5%
  and 95% of the day's song was done, recording start and end, errors.
* **`reports/data/bouts.csv`**: every bout: day, day number, start time, duration, score,
  file, file time, onset and offset in the file.

Both are rewritten with every overview; `chirpwatcher export-tables` writes them on demand.

**Song clips** (Tools, *Export song clips...*):

```powershell
chirpwatcher export-clips --bird ZF_26251 --first 2026-07-01 --last 2026-07-10 --per-day 20
```

Cuts song bouts to WAV files, N per day spread over the day, with padding (`--pad`),
optional `--min-score` and `--min-duration`, and a `clips.csv` index. Reads from archives
too.

---

## 10. Recordings in archives

Recordings can stay compressed. Point a bird's root at a `.7z` or `.zip` file (control
panel: **Archive...** next to the folder), or at a folder that holds archives. Every WAV
inside is analysed as if the archive were a folder named like it (`bird_NG152.7z` → bird id
`bird_NG152`). Nothing is extracted to disk.

* **Compress 7z non-solid** (7-Zip: "Solid Block size: Non-solid", or `-ms=off`). Each file
  is then its own block: reading one recording costs one seek and a few milliseconds, even
  in a 15 GB archive. A solid archive works, but much more slowly.
* Supported: LZMA, LZMA2, Delta (7-Zip's default for WAV), BCJ, Deflate, BZip2 and stored
  (the report pages: LZMA, LZMA2, Delta, Deflate and stored). Zip: deflate or stored.
  Encrypted archives are not supported.
* An archive still being copied is skipped until it is complete; a changed archive is
  re-listed and its new files analysed.
* `watch.archives: false` ignores archives inside watched folders.

---

## 11. Moving a bird to another place or PC

**Recordings are found by their path inside the data folder.** A bird's results remember
each recording by the path it was analysed under. When the bird's root points somewhere else
(another drive, another PC, or the same folder compressed into an archive), ChirpWatcher
finds the same recordings there by their path below the old folder, checks them, and keeps
the move in the bird's database. A scan then analyses only recordings that are really new.
If none of the analysed recordings are under the new root, nothing is analysed and it says
so.

**Same PC, new place** (e.g. after compressing a finished experiment): change the root in
the bird's Settings tab, or

```powershell
chirpwatcher edit-bird BF_25-128 --root D:/data/BF_25-128.7z
```

**Another PC.** A typical setup: the recording PC (shared, everyone's birds) follows the
experiments day by day; your analysis PC has a station with your own birds.

1. On the recording PC: **Export settings...** under the bird list (or
   `chirpwatcher export-bird BF_25-128`). This writes `bird_settings.yaml` into the bird's
   output folder: species, threshold, day 0, references and per-bird settings. GPU, thread
   and alert URL settings are not included (they belong to each PC).
2. Stop the watcher (or switch the bird off) and save any syllable corrections to file.
3. Copy the recordings over (ideally as a non-solid 7z archive) and copy the bird's output
   folder (`<output_root>/BF_25-128`, with `chirpwatcher.sqlite`, `embeddings.sqlite` and any
   `-wal`/`-shm` files next to them) into the other station's output folder. If its
   reference comes from the species library, copy `species_songs` too.
4. On the analysis PC: **Import bird...** (or
   `chirpwatcher import-bird out/BF_25-128 --root D:/data/BF_25-128.7z`) and choose where its
   recordings are. It says how many analysed recordings it found there.
5. Open or rewrite its reports.

Treat the copy as the bird's new home: the database cannot be shared by two PCs at once,
and changes are not merged back.

---

## 12. Filenames

The recording time and bird/box id come from the filename:

* **Chirp**: `[prefix_]<epoch_ms>_<YYYYMMDD>_<HHMMSS>_<mmm>[_suffix][_rNN].wav`; the prefix
  is the bird/box id.
* **SAP**: `<bird>_<excel_serial>.<ms_since_midnight>_<M>_<D>_<h>_<m>_<s>[_tag].wav`.
* **Anything else**: `filenames.format: regex` with named groups, for example

  ```yaml
  filenames:
    format: regex
    regex: '(?P<source>[^_]+)_(?P<datetime>\d{8}_\d{6})'
    datetime_format: "%Y%m%d_%H%M%S"
  ```

  or `year month day hour minute second [ms]` groups.

The bird id (`filenames.source`) defaults to the bird's folder name in a station
(`root`). Other choices: `auto` (from the filename), `prefix`, `suffix`, `folder` (the first
folder below the watch root) or `regex`. Files whose names cannot be read use the file's
modified time (`filenames.fallback_to_mtime`).

Check a format before saving in the bird's **Filenames** tab.

---

## 13. CPU and GPU

ChirpWatcher runs at below-normal priority with a capped number of threads
(`resources.max_threads`, `resources.priority`), so it can share a PC with the recorder.
While Perch runs, `resources.prep_threads` threads (default 4) read and analyse the next
files.

`chirpwatcher benchmark` measures how fast Perch is on this PC.

### Running Perch on an NVIDIA GPU (Windows, through WSL2)

TensorFlow has no native GPU support on Windows, so there Perch runs on the CPU by default.
On a PC with an NVIDIA GPU it can run on the GPU through WSL2 instead, typically 10-30 times
faster. You keep using ChirpWatcher on Windows as before; nothing is run inside WSL by hand.

What you install by hand, if the PC does not have it yet:

* WSL with Ubuntu: `wsl --install -d Ubuntu-24.04` in PowerShell **as administrator**,
  restart, open Ubuntu once and create the user;
* a recent NVIDIA driver on Windows (nothing to install inside Ubuntu).

Then: control panel, Station defaults, **Set up GPU (WSL)...**, or

```powershell
chirpwatcher setup-gpu
```

It checks WSL, Ubuntu and that WSL sees the GPU, and says what to do when something is
missing. It then finds or builds a Python with TensorFlow for CUDA inside WSL
(`~/.chirpwatcher/gpu-env`; about 3 GB, several minutes, no admin rights), runs a speed test
against the CPU, checks the results are identical, and only then saves
`resources.device: wsl`. Run it again any time; `--no-save` only checks, `--rebuild` builds a
fresh environment.

How it runs: when a ChirpWatcher process first needs Perch, it starts a small Perch server
in WSL and sends it the 5 s windows over localhost. Files, the database and reports stay on
Windows. All ChirpWatcher processes share the one server, which exits after 30 idle
minutes. Its log is `/tmp/chirpwatcher-perch-8770.log` inside WSL. On Linux, or inside WSL,
`resources.device: auto` uses the GPU directly.

---

## 14. Command-line reference

Every command reads `station.yaml` in the current folder (or `config.yaml` if there is
none); `-c FILE` uses another. Per-bird commands take `--bird NAME` (repeat it, or
comma-separate names); without it they run on every enabled bird.
`python -m chirpwatcher ...` works too. `chirpwatcher <command> -h` lists every option.

**Station and birds**

| Command | What it does |
|---|---|
| `gui` | Open the control panel |
| `birds` | List the station's birds with today's status |
| `add-bird --name N --root DIR --species S [--reference DIR] [--threshold X] [--ref-date D --day-label L] [--disable]` | Add a bird (creates the station file if needed) |
| `add-bird --from-config A.yaml B.yaml` | Bring single-bird configs into the station, keeping their results |
| `edit-bird NAME [--root ...] [--species ...] [--reference ...] [--threshold X] [--ref-date D] [--day-label L] [--enable \| --disable]` | Change a bird |
| `remove-bird NAME` | Remove a bird from the station (its data is kept) |
| `export-bird NAME [--out FILE]` | Write its settings to take it to another PC |
| `import-bird FILE_OR_FOLDER --root DIR [--name N] [--output DIR]` | Add a bird from exported settings |

**Analysing**

| Command | What it does |
|---|---|
| `watch` | Keep watching every enabled bird and update the reports |
| `scan [--limit N] [--no-report] [--redo-perch]` | Process everything new once, then write the reports |
| `report` | Rewrite the HTML reports from the databases |
| `serve [--port P] [--idle-hours H]` | Run the recordings server for the report pages |

**Song scoring**

| Command | What it does |
|---|---|
| `rescore` | Re-score song from stored embeddings after changing references or the head (no Perch run) |
| `rethreshold --threshold X [--save]` | Re-flag song with another threshold from stored scores (fast) |
| `bouts [--missing]` | Re-cut song bouts after changing `song.bout_*` / `song.refine_*` settings |
| `starter-reference [--like FILES] [--clips N] [--replace]` | Propose song clips for a bird without a reference |
| `species` | Show (and create) the species song libraries |
| `sample --n N --out DIR` | Copy files to label, spread over the song-score range |
| `train [--from-scores] [--song DIR] [--not-song DIR]` | Train a song/not-song head |

**Reports, development and exports**

| Command | What it does |
|---|---|
| `map [--points N] [--no-report]` | Rebuild the sound map now |
| `bout-map [--points N] [--embedding mean\|first] [--no-report]` | Build the bout map (song bouts, one dot each; runs Perch on new bouts) and rewrite the reports |
| `embed-reference` | Store Perch embeddings of reference clips that have none yet (to show them on the sound map) |
| `development [--tutor] [--syllables] [--no-report]` | Song development; `--tutor` embeds the tutor song first, `--syllables` redoes syllable types |
| `export-tables [--out DIR]` | Write `days.csv` and `bouts.csv` |
| `export-clips --first D --last D --per-day N [--pad S] [--min-score X] [--min-duration S] [--out DIR]` | Cut song bouts to WAV files |

**Alerts and digest**

| Command | What it does |
|---|---|
| `alerts [--test]` | Show current alerts; `--test` posts a test entry to each healthchecks.io check |
| `digest [--day D] [--send]` | Write (and send) the daily digest |

**Performance**

| Command | What it does |
|---|---|
| `setup-gpu [--distro D] [--no-save] [--rebuild]` | Set up Perch on the NVIDIA GPU through WSL2 |
| `benchmark [--windows N]` | Time Perch on this PC |

---

## 15. Settings reference

Every setting, with its default and a comment, is in
[config.example.yaml](../config.example.yaml). In the control panel each has a help tooltip.
In a station, put a setting under `defaults:` for all birds or under a bird's `overrides:`
for that bird only.

The settings you are most likely to change:

| Setting | Default | What it is |
|---|---|---|
| `song.threshold` (bird: `threshold`) | 0.5 | Song score from which a window is song |
| `song.reference.*` | | Song examples; species libraries |
| `song.bout_gap_seconds` | 0.5 | Song closer than this is one bout |
| `song.bout_min_seconds` | 0.3 | Shorter bouts are dropped |
| `report.day_start_hour` | 0 | E.g. 6 to count 00:00-05:59 as the previous day |
| `report.ref_date`, `report.day_label` | from folders | Day 0 and its label |
| `report.events` | [] | Experiment events on the day axes |
| `tier1.gate_min_sound_sec` | 0.1 | Files with less sound than this skip Perch |
| `tier1.band_hz` | [500, 10000] | Frequency band for sound detection |
| `perch.target_labels` | Taeniopygia guttata | Species for the vocal score (set from `species`) |
| `watch.poll_seconds` | 30 | How often to look for new files (all birds) |
| `watch.stale_minutes` | 60 | Warning when a bird has no new file for this long |
| `resources.max_threads` | 4 | CPU threads (all birds) |
| `resources.priority` | below_normal | Process priority (all birds) |
| `resources.device` | auto | cpu, gpu or wsl (all birds) |
| `alerts.*` | | [Alerts](#93-alerts) and [healthchecks.io](#94-alerts-off-the-pc-healthchecksio) |
| `digest.*` | | [Daily digest](#95-daily-digest) |
| `development.*` | | [Song development](#8-song-development-syllables-and-syntax) |
| `map.*` | | [Sound map](#75-the-sound-map) |

---

## 16. Your recordings are never changed

ChirpWatcher only reads the recordings. It never writes, adds, moves, renames or deletes
anything in a bird's recordings folder or archive, and never changes their dates.
Everything it makes goes to the output folders. This is enforced in one place that every
write goes through: a path inside any bird's recordings is refused, for every bird of the
station. So:

* a station whose file, output folders or species library would be inside a bird's
  recordings is not saved (choose another place);
* clips, tables and labelling copies are never written into a recordings folder, and the
  clip chooser does not move files out of one;
* the report pages save syllable corrections only into the bird's output folder, and read
  recording folders with read-only access;
* the recordings server only serves files, read-only.

A test checks that recordings stay the same byte for byte after a full run.

---

## 17. Troubleshooting

**The first analysis is stuck or fails at "loading Perch".** The model is downloaded from
Kaggle on first use (about 400 MB); check the internet connection. It is then cached in
`~/.cache/kagglehub`.

**Dates in the reports are wrong, or all files land on one day.** The filenames are not
read as expected. Check the bird's **Filenames** tab and set `filenames.format` (and a
`regex` if needed) ([section 12](#12-filenames)).

**Nothing is analysed after moving the data.** None of the analysed recordings were found
under the new root; check that the folder structure below the root is the same
([section 11](#11-moving-a-bird-to-another-place-or-pc)).

**Calls are counted as song, or song is missed.** Give the bird its own song reference
([5.1](#51-the-song-reference-recommended)), then adjust the threshold with `rethreshold`
([5.5](#55-choosing-the-threshold)). For borderline cases train a head
([5.6](#56-a-trained-song-head-optional)).

**Bouts look too long or too short.** Check that the bird's edge refinement is calibrated
(the Song reference tab says why if not), then tune `song.bout_gap_seconds` /
`song.bout_min_seconds` and run `chirpwatcher bouts`.

**Spectrograms in the report do not appear.** Open the control panel once (it starts the
recordings server), or click **allow folder...** in the page and choose the recordings
folder ([7.6](#76-spectrograms-and-playback)).

**A bird shows an error.** Hover it in the control panel or look at the station page for
the reason (usually a missing reference folder or an unreadable recordings folder). Fix it
and save the station.

**The watcher refuses to start, mentioning `webhook_url` or `command`.** These alert
settings were removed in 0.15; see [9.4](#94-alerts-off-the-pc-healthchecksio).

**A setting change has no effect.** CPU threads, priority, device, Perch model and poll
interval need a watcher restart. `song.bout_*` / `song.refine_*` changes need
`chirpwatcher bouts`; reference changes need `chirpwatcher rescore`.

**Running the tests** (for developers):

```powershell
pytest -q
```
