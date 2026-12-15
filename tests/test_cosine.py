import numpy as np
import pandas as pd
import pytest

from matching import cosine_similarity, one_hot, rank, rank_by_cosine, score_parts

W = {"cleanliness": 1.0, "smoking": 1.5, "pets": 1.0}


def test_one_hot_blocks_are_scaled_by_sqrt_weight():
    v = one_hot({"smoking": 0.5}, {"smoking": [0.0, 0.5, 1.0]}, {"smoking": 4.0})
    assert v.tolist() == [0.0, 2.0, 0.0]


def test_identical_answers_give_cosine_1():
    a = {"cleanliness": 1.0, "smoking": 0.5, "pets": 0.0}
    assert cosine_similarity(a, dict(a), W) == pytest.approx(1.0)


def test_cosine_of_one_hot_equals_weighted_share_of_identical_answers():
    a = {"cleanliness": 1.0, "smoking": 1.0, "pets": 1.0}
    b = {"cleanliness": 1.0, "smoking": 0.5, "pets": 1.0}   # only smoking differs
    assert cosine_similarity(a, b, W) == pytest.approx((1.0 + 1.0) / 3.5)


def test_unanswered_habits_are_left_out():
    a = {"cleanliness": 1.0, "smoking": None, "pets": 1.0}
    b = {"cleanliness": 1.0, "smoking": 0.0, "pets": 1.0}
    assert cosine_similarity(a, b, W) == pytest.approx(1.0)
    assert cosine_similarity({"pets": None}, {"pets": 1.0}, W) is None


def test_cosine_treats_close_answers_as_different():
    pool = pd.DataFrame([
        {"user_name": "Sometimes", "smoking": "Occasionally", "cleanliness": "Organised"},
        {"user_name": "Smoker", "smoking": "Yes", "cleanliness": "Organised"},
    ])
    user = {"smoking": "No", "cleanliness": "Organised"}
    weighted = rank(pool, user, method="weighted").set_index("user_name")["Match_Score"]
    cosine = rank_by_cosine(pool, user).set_index("user_name")["Match_Score"]
    assert weighted["Sometimes"] > weighted["Smoker"]        # half credit for "close"
    assert cosine["Sometimes"] == cosine["Smoker"] == pytest.approx(100 * 1.0 / 2.5)


def test_cosine_score_parts_add_up():
    pool = pd.DataFrame([{"user_name": "A", "smoking": "Occasionally", "cleanliness": "Organised", "pets": "Pet-Friendly"}])
    user = {"smoking": "No", "cleanliness": "Organised", "pets": "Pet-Friendly"}
    row = rank_by_cosine(pool, user).iloc[0]
    parts = score_parts(row, None, method="cosine")
    assert sum(e for _, e, _ in parts) == pytest.approx(row["Match_Score"])
    assert dict((l, e) for l, e, _ in parts)["Smoking"] == 0.0


def test_empty_pool_is_fine():
    empty = pd.DataFrame(columns=["user_name", "smoking"])
    assert rank_by_cosine(empty, {"smoking": "No"}).empty
