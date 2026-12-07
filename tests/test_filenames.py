import datetime as dt

from chirpwatcher.filenames import FilenameParser


def parse(name, **cfg):
    return FilenameParser({"format": "auto", **cfg}).parse(name)


def test_chirp_plain():
    p = parse("1784199905829_20260716_130505_829_Recording_1.wav")
    assert p.fmt == "chirp"
    assert p.time == dt.datetime(2026, 7, 16, 13, 5, 5, 829000)
    assert p.tag == "Recording_1"


def test_chirp_prefix_and_dedup():
    p = parse("bird42_1784199905829_20260716_130505_829_r03.wav")
    assert p.fmt == "chirp"
    assert p.source == "bird42"
    assert p.time.second == 5


def test_chirp_prefix_and_suffix():
    p = parse("box_2_1784199905829_20260716_235959_001_song.wav")
    assert p.source == "box_2"
    assert p.tag == "song"
    assert p.time == dt.datetime(2026, 7, 16, 23, 59, 59, 1000)


def test_sap():
    p = parse("24250_45517.10002944_8_13_2_46_42.wav")
    assert p.fmt == "sap"
    assert p.source == "24250"
    assert p.time == dt.datetime(2024, 8, 13, 2, 46, 42, 944000)


def test_sap_unpadded_fraction():
    # .1007506 -> 1007.506 s after midnight = 00:16:47.506
    p = parse("24250_45517.1007506_8_13_0_16_47.wav")
    assert p.time == dt.datetime(2024, 8, 13, 0, 16, 47, 506000)


def test_sap_with_tag():
    p = parse("24250_45506.27621909_8_2_7_40_21_song.wav")
    assert p.fmt == "sap"
    assert p.tag == "song"
    assert p.time.date() == dt.date(2024, 8, 2)


def test_regex_components():
    p = parse(
        "boxA-2025-03-04T05-06-07.wav",
        format="regex",
        regex=r"(?P<source>[^-]+)-(?P<year>\d{4})-(?P<month>\d\d)-(?P<day>\d\d)T(?P<hour>\d\d)-(?P<minute>\d\d)-(?P<second>\d\d)",
    )
    assert p.fmt == "regex"
    assert p.source == "boxA"
    assert p.time == dt.datetime(2025, 3, 4, 5, 6, 7)


def test_regex_datetime_group():
    p = parse(
        "rec_20250304_050607.wav",
        format="regex",
        regex=r"(?P<datetime>\d{8}_\d{6})",
        datetime_format="%Y%m%d_%H%M%S",
    )
    assert p.time == dt.datetime(2025, 3, 4, 5, 6, 7)


def test_unparseable_falls_back_to_mtime(tmp_path):
    f = tmp_path / "bird7" / "whatever.wav"
    f.parent.mkdir()
    f.write_bytes(b"")
    p = FilenameParser({"format": "auto"}, roots=[str(tmp_path)]).parse(f)
    assert p.fmt == "mtime"
    assert p.source == "bird7"


def test_root_source_names_bird_after_watch_root(tmp_path):
    root = tmp_path / "ZF_26251"
    f = root / "rec_day_5" / "1777588535687_20260501_003535_687_x.wav"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"")
    folder = FilenameParser({"source": "folder"}, [str(root)]).parse(f)
    rooted = FilenameParser({"source": "root"}, [str(root)]).parse(f)
    assert folder.source == "rec_day_5"
    assert rooted.source == "ZF_26251"
