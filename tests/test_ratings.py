import pandas as pd
import pytest

import ratings
from ratings import RATED_HABITS, load_ratings, save_rating, suggest_weights


def match(name, score, **sims):
    return {"user_name": name, "Match_Score": score} | {f"sim_{h}": sims.get(h) for h in RATED_HABITS}


def test_save_and_load_keeps_latest_rating_per_match(tmp_path):
    path = tmp_path / "ratings.csv"
    save_rating(match("A", 80.0, smoking=1.0), 2, "s1", path)
    save_rating(match("A", 80.0, smoking=1.0), 5, "s1", path)  # same visitor changes their mind
    save_rating(match("A", 80.0, smoking=1.0), 3, "s2", path)
    got = load_ratings(path)
    assert sorted(got["stars"].tolist()) == [3, 5]
    assert "rater" not in got.columns and set(got["session"]) == {"s1", "s2"}


def test_stars_must_be_1_to_5(tmp_path):
    with pytest.raises(ValueError):
        save_rating(match("A", 50.0), 6, "s1", tmp_path / "r.csv")


def test_no_file_means_no_ratings(tmp_path):
    assert load_ratings(tmp_path / "missing.csv").empty


def test_too_few_ratings_suggest_nothing():
    few = pd.DataFrame([match("A", 50, smoking=1.0) | {"stars": 5}] * 3)
    assert suggest_weights(few) is None


def test_habit_that_goes_with_more_stars_gets_the_top_weight():
    rows = []
    for i in range(12):
        smoke = 1.0 if i % 2 else 0.0                 # matching on smoking -> more stars
        clean = 1.0 if i % 3 == 0 else 0.0            # unrelated to the stars
        rows.append(match(f"P{i}", 50, smoking=smoke, cleanliness=clean, pets=1.0 - smoke)
                    | {"stars": 5 if smoke else 1, "session": f"s{i}"})
    weights = suggest_weights(pd.DataFrame(rows))
    assert weights["smoking"] == ratings.TOP_WEIGHT
    assert weights["pets"] == 0.0                     # matching on pets went with fewer stars
    assert weights["sleep_schedule"] == 0.0           # no data
    assert 0.0 <= weights["cleanliness"] < weights["smoking"]
