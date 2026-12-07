import numpy as np
import soundfile as sf

from chirpwatcher.config import load_config
from chirpwatcher.db import Store
from chirpwatcher.starter import starter_reference


def test_starter_reference_picks_the_dense_vocal_cluster(tmp_path):
    cfg = load_config(None)
    cfg["output_dir"] = str(tmp_path / "out")
    store = Store(cfg.db_path)
    rng = np.random.default_rng(0)
    song, call = rng.standard_normal(32), rng.standard_normal(32)
    paths, starts, embs = [], [], []
    for i in range(60):
        kind = "song" if i < 30 else "call"
        p = tmp_path / f"{kind}_{i:02d}.wav"
        sf.write(p, np.zeros(16000 * 10, np.float32), 16000)
        store.upsert_meta([{"path": str(p), "source": "bird", "rec_time": "2026-01-01 08:00:00.000",
                            "name_fmt": "chirp", "size": 1, "mtime": 1.0, "duration": 10.0,
                            "samplerate": 16000, "channels": 1, "error": None}])
        # Song windows: lots of sound, moderate species score. Calls: little sound, high score.
        snd, voc, centre = (3.0, 0.7, song) if kind == "song" else (0.3, 0.99, call)
        rows = [(j, 5.0 * j, None, snd, voc) for j in range(2)]
        store.save_t2(str(p), {"t2_skipped": 0, "n_windows": 2}, rows)
        for j in range(2):
            paths.append(str(p)); starts.append(5.0 * j)
            embs.append(centre + 0.1 * rng.standard_normal(32))
    store.commit()
    (cfg.output_dir / "embeddings").mkdir(parents=True)
    np.savez(cfg.output_dir / "embeddings" / "x.npz", path=np.array(paths), start=np.array(starts, np.float32),
             embedding=np.array(embs, np.float16), model="m")

    [r] = starter_reference(cfg, store, n_clips=10)
    clips = sorted(r["folder"].glob("*.wav"))
    assert len(clips) == 10
    assert all("song_" in c.name for c in clips)                  # the dense cluster, not the calls
    assert len({c.name.split("__")[1] for c in clips}) == 10       # one clip per recording
    assert sf.info(clips[0]).duration == 5.0
    assert (r["folder"] / "README.txt").exists()
    # A second run does not overwrite a folder the user may have pruned.
    [again] = starter_reference(cfg, store, n_clips=10)
    assert "skipped" in again
