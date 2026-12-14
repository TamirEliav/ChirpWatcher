# ChirpWatcher

**Know every morning whether your birds sang, without opening a single WAV file.**

ChirpWatcher analyses the recordings that [Chirp](https://github.com/TamirEliav/Chirp) or Sound Analysis Pro writes and gives you
a web page per bird: how much was recorded, when the bird sang, how much (song time and
bouts), with spectrograms you can play. It finds song with Google's
[Perch](https://www.kaggle.com/models/google/bird-vocalization-classifier) bird sound model,
compared with a few examples of the bird's own song.

## Two ways to use it

* **Live, on the recording PC.** ChirpWatcher watches the recordings folders while the
  birds are being recorded and analyses each file as soon as it is finished. Today's page
  is a few minutes behind the recorder, and you can be alerted when a recorder stops or a
  bird stops singing (via healthchecks.io).
* **Offline, on recordings you already have.** Point it at the folders, or at `.7z` /
  `.zip` archives, of past experiments: it analyses them once and writes the same reports.
  Add all your birds to get a quick overview of every bird you have recorded, with a page
  per bird to look into.

Either way:

* **Several birds, one station.** One process handles all your birds, newest recordings
  first.
* **Song development.** Similarity to a target song, syllable types and their order, day by
  day.
* **Read-only.** Your recordings are never changed, moved or deleted. Archives are read in
  place, never extracted.

## Install

You need [Miniforge](https://github.com/conda-forge/miniforge) (conda) and git.

```powershell
git clone https://github.com/TamirEliav/ChirpWatcher.git
cd ChirpWatcher
conda env create -f environment.yml
conda activate chirpwatcher
pip install -e .
```

The Perch model (about 400 MB) downloads automatically the first time it is needed.

## Quick start

1. Open the control panel:

   ```powershell
   chirpwatcher gui
   ```

2. Click **Add...**, choose the bird's recordings folder (or **Archive...** for a `.7z` /
   `.zip` file) and species, and (if you have them) a folder of the bird's song. Save the
   station when asked. Repeat for each bird.
3. Click **Start watching**. It works through the recordings already there, newest first,
   then keeps analysing new ones as they arrive. For finished recordings you can instead use
   **Analyse everything now** on the bird's Tools tab, which analyses what is there and
   stops.
4. Click **Open station dashboard**, or **Open overview report** on the bird's Overview tab.

Or from the command line:

```powershell
chirpwatcher add-bird --name ZF_26251 --root D:/data/ZF_26251 --species "zebra finch" --reference D:/songs/ZF_26251
chirpwatcher watch      # live: keep watching for new recordings (Ctrl+C stops)
chirpwatcher scan       # offline: analyse everything there once, write the reports, stop
```

Then open `chirpwatcher_output/index.html` (all birds) or
`chirpwatcher_output/ZF_26251/reports/index.html` (one bird).

**No song examples yet?** Let ChirpWatcher propose some from what it has analysed: the
bird's **Song reference** tab, *Choose clips…*, or `chirpwatcher starter-reference --bird
ZF_26251`. A reference of the bird's own song is what makes song detection accurate.

## Learn more

The **[user manual](docs/USER_MANUAL.md)** covers everything: the control panel, song
references and thresholds, reading the reports, song development and syllables, alerts,
archives, moving a bird to another PC, running Perch on a GPU, and every command and setting.
