"""
test_data_loader.py — Student IDs and the single stored train/test/audit split.
"""

import json

import pandas as pd
import pytest

from xai_ed.config import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN
from xai_ed.data_gen import generate_student_dataset, make_student_ids
from xai_ed.data_loader import (
    file_sha256,
    load_audit_frame,
    load_frame,
    load_split,
    load_split_frames,
    make_split,
    save_split,
)


@pytest.fixture
def stored_split(tmp_path):
    """A dataset on disk plus the split written for it."""
    df = generate_student_dataset(n=300, seed=1)
    csv = tmp_path / "student_data.csv"
    df.to_csv(csv, index=False)
    split = make_split(load_frame(csv), data_sha256=file_sha256(csv))
    splits_path = tmp_path / "splits.json"
    save_split(split, splits_path)
    return df, csv, split, splits_path


def test_ids_are_stable_unique_and_first():
    df = generate_student_dataset(n=50, seed=3)
    assert df.columns[0] == ID_COLUMN
    assert list(df[ID_COLUMN]) == make_student_ids(50)
    assert df[ID_COLUMN].is_unique


def test_generation_is_deterministic_with_ids():
    pd.testing.assert_frame_equal(
        generate_student_dataset(n=80, seed=9), generate_student_dataset(n=80, seed=9)
    )


def test_load_frame_is_indexed_by_id(stored_split):
    df, csv, _, _ = stored_split
    frame = load_frame(csv)
    assert list(frame.index) == list(df[ID_COLUMN])
    assert ID_COLUMN in frame.columns


def test_split_is_disjoint_complete_and_stratified(stored_split):
    df, _, split, _ = stored_split
    parts = [set(split.train_ids), set(split.test_ids), set(split.audit_ids)]
    assert [len(p) for p in parts] == [180, 60, 60]
    assert set.union(*parts) == set(df[ID_COLUMN]), "with these sizes: disjoint and complete"
    mastery = df.set_index(ID_COLUMN)[TARGET_COLUMN]
    for ids in (split.test_ids, split.audit_ids):
        assert abs(mastery[ids].mean() - mastery.mean()) < 0.03


def test_audit_set_comes_out_of_training_not_the_test_set(stored_split):
    _, csv, split, _ = stored_split
    without = make_split(load_frame(csv), audit_size=0)
    assert without.audit_ids == []
    assert without.test_ids == split.test_ids
    assert set(without.train_ids) == set(split.train_ids) | set(split.audit_ids)


def test_split_files_without_an_audit_set_still_load(stored_split, tmp_path):
    """Files written before the audit set existed (version 1)."""
    _, csv, split, splits_path = stored_split
    data = split.to_dict()
    for key in ("audit_ids", "audit_size", "n_audit"):
        data.pop(key)
    old = tmp_path / "v1.json"
    old.write_text(json.dumps({**data, "version": 1}))
    assert load_split(old).audit_ids == []
    assert load_audit_frame(csv, old) is None
    assert load_audit_frame(csv, tmp_path / "nowhere.json") is None
    audit = load_audit_frame(csv, splits_path)
    assert audit is not None and list(audit.index) == split.audit_ids


def test_split_roundtrip(stored_split):
    _, _, split, splits_path = stored_split
    assert load_split(splits_path) == split
    data = json.loads(splits_path.read_text())
    assert data["n_test"] == len(split.test_ids)
    assert data["data_sha256"] == split.data_sha256


def test_split_frames_follow_ids_not_row_order(stored_split, tmp_path):
    """The original bug: artifacts were matched to students by row position."""
    df, _, split, splits_path = stored_split
    shuffled_csv = tmp_path / "shuffled.csv"
    df.sample(frac=1.0, random_state=0).to_csv(shuffled_csv, index=False)

    with pytest.warns(UserWarning, match="changed"):
        train_df, test_df = load_split_frames(shuffled_csv, splits_path)

    assert list(test_df.index) == split.test_ids
    assert list(train_df.index) == split.train_ids
    expected = df.set_index(ID_COLUMN).loc[split.test_ids, FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(test_df[FEATURE_COLUMNS], expected, check_names=False)


def test_unchanged_dataset_loads_without_warning(stored_split, recwarn):
    _, csv, split, splits_path = stored_split
    _, test_df = load_split_frames(csv, splits_path)
    assert list(test_df.index) == split.test_ids
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_unknown_ids_raise(stored_split, tmp_path):
    _, csv, split, _ = stored_split
    bad = tmp_path / "bad_splits.json"
    data = split.to_dict()
    data["test_ids"] = data["test_ids"] + ["S99999"]
    bad.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="not in"):
        load_split_frames(csv, bad)


def test_missing_split_file_warns_and_rederives(stored_split, tmp_path):
    _, csv, split, _ = stored_split
    with pytest.warns(UserWarning, match="not found"):
        _, test_df = load_split_frames(csv, tmp_path / "missing.json")
    assert list(test_df.index) == split.test_ids  # same seed, same split


def test_legacy_csv_without_ids_gets_row_ids(tmp_path):
    df = generate_student_dataset(n=40, seed=2).drop(columns=[ID_COLUMN])
    csv = tmp_path / "legacy.csv"
    df.to_csv(csv, index=False)
    with pytest.warns(UserWarning, match="no 'student_id'"):
        frame = load_frame(csv)
    assert list(frame.index) == make_student_ids(40)


def test_duplicate_ids_raise(tmp_path):
    df = generate_student_dataset(n=10, seed=2)
    df.loc[3, ID_COLUMN] = df.loc[2, ID_COLUMN]
    csv = tmp_path / "dupes.csv"
    df.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        load_frame(csv)
