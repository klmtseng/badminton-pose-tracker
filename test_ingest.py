"""Tests for turning a downloaded dataset into the expected layout.

Both failure modes covered here are silent: nothing raises, the training run
just quietly uses less or wrong data.
"""

import csv

import pytest

from tracknet.ingest import find_pairs, normalise_into, validate_pair


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Frame", "Visibility", "X", "Y"])
        w.writerows(rows)


def touch_video(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00" * 16)


# --- layouts ---------------------------------------------------------------

def test_matches_the_nested_tracknet_layout(tmp_path):
    touch_video(tmp_path / "Professional/match1/video/1_01_00.mp4")
    write_csv(tmp_path / "Professional/match1/csv/1_01_00_ball.csv", [[0, 1, 10, 20]])
    r = find_pairs(tmp_path)
    assert len(r.pairs) == 1
    # video/ and csv/ are buckets, not identity — they must not reach the name
    assert r.pairs[0].name == "Professional_match1_1_01_00"


def test_matches_a_csv_beside_its_video(tmp_path):
    touch_video(tmp_path / "rally01.mp4")
    write_csv(tmp_path / "rally01.csv", [[0, 1, 5, 6]])
    r = find_pairs(tmp_path)
    assert len(r.pairs) == 1 and r.pairs[0].name == "rally01"


def test_the_same_clip_name_in_two_matches_is_kept_apart(tmp_path):
    # The failure this exists for: TrackNetV2 reuses names like 1_01_00 in
    # every match folder. Flattening by stem silently overwrites one with the
    # other and the dataset ends up half the size it should be.
    for m in ("match1", "match2", "match3"):
        touch_video(tmp_path / f"Pro/{m}/video/1_01_00.mp4")
        write_csv(tmp_path / f"Pro/{m}/csv/1_01_00_ball.csv", [[0, 1, 1, 1]])
    r = find_pairs(tmp_path)
    assert len(r.pairs) == 3, "all three clips must survive"
    assert len({p.name for p in r.pairs}) == 3, "names must be unique"


def test_unmatched_files_are_reported_not_dropped_silently(tmp_path):
    touch_video(tmp_path / "a.mp4")
    write_csv(tmp_path / "b.csv", [[0, 1, 1, 1]])
    r = find_pairs(tmp_path)
    assert r.pairs == []
    assert len(r.videos_without_csv) == 1
    assert len(r.csvs_without_video) == 1
    assert "no labels" in r.summary() and "no video" in r.summary()


def test_normalise_produces_the_flat_layout_prepare_expects(tmp_path):
    touch_video(tmp_path / "src/Pro/match1/video/x.mp4")
    write_csv(tmp_path / "src/Pro/match1/csv/x_ball.csv", [[0, 1, 1, 1]])
    out = tmp_path / "raw"
    normalise_into(tmp_path / "src", out, copy=True)
    names = sorted(p.name for p in out.iterdir())
    assert names == ["Pro_match1_x.csv", "Pro_match1_x.mp4"]


def test_normalise_is_repeatable(tmp_path):
    touch_video(tmp_path / "src/a.mp4")
    write_csv(tmp_path / "src/a.csv", [[0, 1, 1, 1]])
    out = tmp_path / "raw"
    normalise_into(tmp_path / "src", out, copy=True)
    normalise_into(tmp_path / "src", out, copy=True)      # must not raise
    assert len(list(out.iterdir())) == 2


# --- validation ------------------------------------------------------------

def test_validation_passes_on_plausible_labels(tmp_path):
    p = tmp_path / "ok.csv"
    write_csv(p, [[i, 1, 100 + i, 200] for i in range(50)])
    v = validate_pair(None, p, probe_video=False)
    assert v.ok and v.visible == 50


def test_validation_catches_labels_that_are_never_visible(tmp_path):
    p = tmp_path / "blind.csv"
    write_csv(p, [[i, 0, 0, 0] for i in range(30)])
    v = validate_pair(None, p, probe_video=False)
    assert not v.ok
    assert any("inverted" in s or "visible" in s for s in v.problems)


def test_validation_catches_an_empty_file(tmp_path):
    p = tmp_path / "empty.csv"
    write_csv(p, [])
    v = validate_pair(None, p, probe_video=False)
    assert not v.ok and "no rows" in v.problems


def test_validation_notes_sparse_labelling_without_failing(tmp_path):
    p = tmp_path / "sparse.csv"
    rows = [[i, 1 if i < 5 else 0, 10, 10] for i in range(100)]
    write_csv(p, rows)
    v = validate_pair(None, p, probe_video=False)
    assert v.ok, "sparse is unusual, not wrong"
    assert any("%" in n for n in v.notes)
