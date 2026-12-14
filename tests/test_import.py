"""The fixture uses made-up names but the survey's exact questions and answer strings."""
from pathlib import Path

import pandas as pd
import pytest

import merge_real_data as m
from schema import REAL

FIXTURE = Path(__file__).parent / "fixtures" / "survey_sample.csv"
SALT = "test-salt"


@pytest.fixture
def survey():
    return pd.read_csv(FIXTURE, encoding="utf-8-sig", dtype=str)


def test_every_real_answer_string_is_accepted(survey):
    rows, rejected, _ = m.convert(survey, SALT)
    assert rejected == []
    assert len(rows) == 13


@pytest.mark.parametrize("fn, raw, expected", [
    (m.norm_work_shift, "Morning", "Morning"),
    (m.norm_work_shift, "Night", "Night"),
    (m.norm_sleep_schedule, "Early Bird", "Early Bird"),
    (m.norm_sleep_schedule, "Night Owl", "Night Owl"),
    (m.norm_cleanliness, "Organised", "Organised"),
    (m.norm_cleanliness, "Both", "Both"),
    (m.norm_noise, "Quiet", "Quiet"),
    (m.norm_noise, "Moderate", "Moderate"),
    (m.norm_noise, "Social", "Social"),
    (m.norm_smoking, "No", "No"),
    (m.norm_smoking, "Occasionally", "Occasionally"),
    (m.norm_smoking, "Yes", "Yes"),
    (m.norm_pets, "Pet-Friendly", "Pet-Friendly"),
    (m.norm_pets, "Not Pet-Friendly", "Not Pet-Friendly"),
])
def test_answer_strings(fn, raw, expected):
    assert fn(raw) == expected


def test_blank_score_and_habits_and_multiline_habits(survey):
    rows, _, warnings = m.convert(survey, SALT)
    assert rows["past_roommate_score"].isna().sum() == 2
    assert rows["past_roommate_habits"].isna().sum() == 1
    assert "Clean / Organised; Quiet; Same sleep schedule; Non-smoker" in rows["past_roommate_habits"].tolist()
    assert warnings == []


def test_names_are_never_written(survey):
    rows, _, _ = m.convert(survey, SALT)
    names = set(survey["Name or Nickname (or Student ID)"])
    assert not names & set(rows["user_name"])
    assert rows["user_name"].str.match(r"Student-[0-9a-f]{8}$").all()


def test_rerun_appends_nobody_twice(survey, tmp_path):
    profiles = tmp_path / "profiles.csv"
    pd.read_csv("profiles1.csv").head(5).to_csv(profiles, index=False)
    for expected_new in (13, 0):
        current = m.load_profiles(profiles)
        merged, fresh, _, _ = m.merge(current, m.convert(survey, SALT)[0])
        merged.to_csv(profiles, index=False)
        assert len(fresh) == expected_new
    assert (pd.read_csv(profiles)["Source"] == REAL).sum() == 13


def test_missing_required_answer_is_rejected(survey):
    survey.loc[0, "Do you smoke?"] = None
    _, rejected, _ = m.convert(survey, SALT)
    assert [r for r, _ in rejected] == [2]
