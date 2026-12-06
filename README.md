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

## Use

```powershell
copy config.example.yaml config.yaml   # then edit watch.roots
chirpwatcher scan -c config.yaml        # process everything once + write reports
chirpwatcher watch -c config.yaml       # keep watching for new files
chirpwatcher report -c config.yaml      # rewrite reports from the database
chirpwatcher benchmark -c config.yaml   # how fast is Perch on this PC?
```

`python -m chirpwatcher ...` works too.

## Song scoring

* **zero_shot** (default until you train): Perch's own score for the species in
  `perch.target_labels` (zebra finch = `Taeniopygia guttata`). No labelling, but it
  responds to calls as well as song, and to playbacks of song.
* **trained** (recommended): a small logistic-regression head on Perch embeddings.

  ```powershell
  chirpwatcher sample -c config.yaml --n 150 --out labels
  # sort labels/to_label/* into labels/song and labels/not_song (use short clips if you can)
  chirpwatcher train -c config.yaml --song labels/song --not-song labels/not_song
  chirpwatcher scan -c config.yaml --redo-perch   # re-score everything with the new head
  ```

"Song time" is the amount of detected sound (tier 1) inside windows scored as song,
so it approximates vocal time rather than counting whole 5 s windows.

## Filenames

* Chirp: `[prefix_]<epoch_ms>_<YYYYMMDD>_<HHMMSS>_<mmm>[_suffix][_rNN].wav` — the prefix is used as the bird/box id.
* SAP: `<bird>_<excel_serial>.<ms_since_midnight>_<M>_<D>_<h>_<m>_<s>[_tag].wav`.
* Anything else: set `filenames.format: regex` with named groups, e.g.
  `(?P<source>[^_]+)_(?P<datetime>\d{8}_\d{6})` plus `datetime_format: "%Y%m%d_%H%M%S"`,
  or `year month day hour minute second [ms]` groups.

## CPU / GPU

The process runs at below-normal priority with a capped thread count, so it can share a PC
with the recorder. TensorFlow has no native GPU support on Windows (since 2.11): there Perch
runs on the CPU; on Linux/WSL2 `resources.device: auto|gpu` uses the GPU.

## Tests

```powershell
pytest -q
```
