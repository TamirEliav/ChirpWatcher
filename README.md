# ChirpWatcher

**Know every morning whether your birds sang, without opening a single WAV file.**

ChirpWatcher watches the recordings that Chirp or Sound Analysis Pro writes, analyses them
as they arrive, and gives you a web page per bird: how much was recorded, when the bird
sang, how much (song time and bouts), with spectrograms you can play. It finds song with
Google's [Perch](https://www.kaggle.com/models/google/bird-vocalization-classifier) bird
sound model, compared with a few examples of the bird's own song.

* **Several birds, one PC.** One watcher handles all your birds, newest recordings first,
  alongside the recorder.
* **Reports that stay current.** Today's page is a few minutes behind the recorder.
* **Song development.** Similarity to a target song, syllable types and their order, day by
  day.
* **Alerts.** Be told when a recorder stops or a bird stops singing (via healthchecks.io).
* **Read-only.** Your recordings are never changed, moved or deleted. Compressed `.7z` /
  `.zip` archives are read in place.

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

2. Click **Add...**, choose the bird's recordings folder and species, and (if you have
   them) a folder of the bird's song. Save the station when asked.
3. Click **Start watching**.
4. Click **Open station dashboard**, or **Open overview report** on the bird's Overview tab.

Or from the command line:

```powershell
chirpwatcher add-bird --name ZF_26251 --root D:/data/ZF_26251 --species "zebra finch" --reference D:/songs/ZF_26251
chirpwatcher watch
```

Then open `chirpwatcher_output/ZF_26251/reports/index.html`.

**No song examples yet?** Let ChirpWatcher propose some from what it has analysed: the
bird's **Song reference** tab, *Choose clips…*, or `chirpwatcher starter-reference --bird
ZF_26251`. A reference of the bird's own song is what makes song detection accurate.

## Learn more

The **[user manual](docs/USER_MANUAL.md)** covers everything: the control panel, song
references and thresholds, reading the reports, song development and syllables, alerts,
archives, moving a bird to another PC, running Perch on a GPU, and every command and setting.
