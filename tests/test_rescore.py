import numpy as np

from chirpwatcher.rescore import load_embeddings


def test_load_embeddings_groups_by_file_and_latest_wins(tmp_path):
    d = tmp_path / "embeddings"
    d.mkdir()
    e = lambda v, n: np.full((n, 4), v, np.float16)  # noqa: E731
    np.savez(d / "20260101_000000_000001.npz", path=np.array(["b", "a", "b"]),
             start=np.array([0, 0, 5], np.float32), embedding=np.vstack([e(1, 1), e(2, 1), e(3, 1)]), model="m")
    np.savez(d / "20260102_000000_000001.npz", path=np.array(["a", "a"]),
             start=np.array([0, 5], np.float32), embedding=e(9, 2), model="m")
    out = load_embeddings(tmp_path)
    assert set(out) == {"a", "b"}
    starts, emb = out["b"]
    assert list(starts) == [0, 5] and list(emb[:, 0]) == [1, 3]   # order kept within a file
    starts, emb = out["a"]
    assert list(starts) == [0, 5] and float(emb[0, 0]) == 9        # the later run replaced the earlier
