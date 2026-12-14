import pandas as pd
import pytest

from matching import apply_hard_rules, habit_similarity, pet_conflict, pet_similarity, rank_matches
from schema import ensure_schema


def test_cat_and_dog_owners_are_not_a_perfect_pet_match():
    assert pet_similarity("Has Cat", "Has Dog") == 0.5
    assert pet_similarity("Has Cat", "Has Cat") == 1.0


def test_pet_owner_vs_not_pet_friendly_is_a_conflict():
    assert pet_similarity("Has Dog", "Not Pet-Friendly") == 0.0
    assert pet_conflict("Not Pet-Friendly", "Has Cat")
    assert not pet_conflict("Pet-Friendly", "Has Cat")
    assert pet_similarity("Pet-Friendly", "Not Pet-Friendly") == 0.5


def test_smoking_is_scored():
    assert habit_similarity("smoking", "No", "No") == 1.0
    assert habit_similarity("smoking", "No", "Occasionally") == 0.5
    assert habit_similarity("smoking", "No", "Yes") == 0.0


def test_noise_moderate_sits_between_quiet_and_social():
    assert habit_similarity("noise_preference", "Quiet", "Moderate") == 0.5
    assert habit_similarity("noise_preference", "Quiet", "Social") == 0.0


def test_missing_answers_are_skipped_not_guessed():
    assert habit_similarity("smoking", "No", None) is None
    pool = pd.DataFrame([
        {"user_name": "A", "cleanliness": "Organised", "smoking": None},
        {"user_name": "B", "cleanliness": "Organised", "smoking": "Yes"},
    ])
    ranked = rank_matches(pool, {"cleanliness": "Organised", "smoking": "No"}).set_index("user_name")
    assert ranked.loc["A", "Match_Score"] == pytest.approx(100.0)  # only cleanliness compared
    assert ranked.loc["A", "habits_compared"] == 1
    assert ranked.loc["B", "Match_Score"] < 100.0


def test_sleep_schedule_is_scored_not_a_hard_rule():
    pool = pd.DataFrame([
        {"user_name": "Owl", "work_shift": "Morning", "sleep_schedule": "Night Owl"},
        {"user_name": "Bird", "work_shift": "Morning", "sleep_schedule": "Early Bird"},
    ])
    user = {"work_shift": "Morning", "sleep_schedule": "Early Bird"}
    kept = apply_hard_rules(pool, user, ["work_shift"])
    assert len(kept) == 2
    assert rank_matches(kept, user)["user_name"].iloc[0] == "Bird"


def test_hard_rules_shift_and_pet_conflict():
    pool = pd.DataFrame([
        {"user_name": "Night", "work_shift": "Night", "pets": "Pet-Friendly"},
        {"user_name": "Dog", "work_shift": "Morning", "pets": "Has Dog"},
        {"user_name": "Ok", "work_shift": "Morning", "pets": "Not Pet-Friendly"},
    ])
    user = {"work_shift": "Morning", "pets": "Not Pet-Friendly"}
    assert apply_hard_rules(pool, user, ["work_shift", "pets"])["user_name"].tolist() == ["Ok"]


def test_benchmark_rows_get_smoking_and_sleep_schedule():
    df = ensure_schema(pd.DataFrame([
        {"user_name": "x", "smoking_drinking": "Smoker", "bedtime": "10 PM"},
        {"user_name": "y", "smoking_drinking": "Okay with Roommate's Habits", "bedtime": "1 AM"},
    ]))
    assert df["smoking"].tolist()[0] == "Yes" and pd.isna(df["smoking"].tolist()[1])
    assert df["sleep_schedule"].tolist() == ["Early Bird", "Night Owl"]
