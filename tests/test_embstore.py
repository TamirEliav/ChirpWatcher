"""Embeddings in one SQLite file per bird; the old embeddings/*.npz files converted once."""
import numpy as np
import pytest

from chirpwatcher.embstore import FILE, open_embeddings


def e(v, n, d=4):
    return np.full((n, d), v, np.float16)


def test_put_replace_and_read(tmp_path):
    with open_embeddings(tmp_path) as db:
        db.put([("a", np.array([0, 5], np.float32), e(1, 2)), ("b", np.array([0], np.float32), e(2, 1))], "m1")
        first = db.max_seq()
        db.put([("a", np.array([0, 5, 10], np.float32), e(3, 3))], "m2")  # re-embedded: replaces a
        assert db.paths() == {"a", "b"} and len(db) == 2
        s, x = db.get("a")
        assert list(s) == [0, 5, 10] and x.shape == (3, 4) and float(x[0, 0]) == 3
        assert db.get("nope") is None
        assert [p for _, p, _, _ in db.since(first)] == ["a"]           # only what is new
        assert set(db.get_many(["b", "a", "zz"])) == {"a", "b"}
        assert set(db.load_all()) == {"a", "b"}
        with pytest.raises(ValueError):
            db.put([("c", np.array([0, 1], np.float32), e(1, 3))])
    assert (tmp_path / FILE).exists() and not (tmp_path / "embeddings").exists()


def test_old_npz_files_are_converted_checked_and_removed(tmp_path):
    d = tmp_path / "embeddings"
    d.mkdir()
    np.savez_compressed(d / "20260101_000000_000001.npz", path=np.array(["b", "a", "b"]),
                        start=np.array([0, 0, 5], np.float32), embedding=np.vstack([e(1, 1), e(2, 1), e(3, 1)]),
                        model="m")
    np.savez_compressed(d / "20260102_000000_000001.npz", path=np.array(["a", "a"]),
                        start=np.array([0, 5], np.float32), embedding=e(9, 2), model="m")
    (d / "20260103_000000_000001.npz").write_bytes(b"not a zip")  # unreadable: kept, not lost
    said = []
    with open_embeddings(tmp_path, say=said.append) as db:
        assert db.paths() == {"a", "b"}
        s, x = db.get("b")
        assert list(s) == [0, 5] and list(x[:, 0]) == [1, 3]   # order within a recording kept
        s, x = db.get("a")
        assert list(s) == [0, 5] and float(x[0, 0]) == 9        # the later file wins, as before
    assert sorted(f.name for f in d.iterdir()) == ["20260103_000000_000001.npz"]
    assert any("2 recordings" in m and "checked" in m for m in said), said
    assert any("unreadable" in m for m in said), said
    with open_embeddings(tmp_path, say=said.append) as db:    # the unreadable one is tried again, harmlessly
        assert len(db) == 2


def test_conversion_removes_the_folder_when_done(tmp_path):
    d = tmp_path / "embeddings"
    d.mkdir()
    np.savez(d / "1.npz", path=np.array(["a"]), start=np.array([0], np.float32), embedding=e(1, 1), model="m")
    with open_embeddings(tmp_path, say=lambda m: None) as db:
        assert db.paths() == {"a"}
    assert not d.exists()
