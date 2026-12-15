import numpy as np
import pandas as pd
import pytest

from matching import cosine_similarity, one_hot, rank, rank_by_cosine, scale_vector, score_parts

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
    assert cosine_similarity(a, b, W, scale=False) == pytest.approx((1.0 + 1.0) / 3.5)


def test_scale_encoding_gives_partial_credit():
    a = {"cleanliness": 1.0, "smoking": 1.0, "pets": 1.0}
    b = {"cleanliness": 1.0, "smoking": 0.5, "pets": 1.0}   # smoking one step apart
    assert cosine_similarity(a, b, W) == pytest.approx((1.0 + 1.5 * np.cos(np.pi / 4) + 1.0) / 3.5)
    assert cosine_similarity({"pets": 1.0}, {"pets": 0.0}, W) == pytest.approx(0.0)   # opposite ends


def test_scale_vector_is_one_hot_for_yes_no_questions():
    assert scale_vector({"pets": 1.0}, W) == pytest.approx([0.0, 1.0])
    assert scale_vector({"pets": 0.0}, W) == pytest.approx([1.0, 0.0])


def test_unanswered_habits_are_left_out():
    a = {"cleanliness": 1.0, "smoking": None, "pets": 1.0}
    b = {"cleanliness": 1.0, "smoking": 0.0, "pets": 1.0}
    assert cosine_similarity(a, b, W) == pytest.approx(1.0)
    assert cosine_similarity({"pets": None}, {"pets": 1.0}, W) is None


def test_both_methods_rank_a_close_answer_above_an_opposite_one():
    pool = pd.DataFrame([
        {"user_name": "Smoker", "smoking": "Yes", "cleanliness": "Organised"},
        {"user_name": "Sometimes", "smoking": "Occasionally", "cleanliness": "Organised"},
    ])
    user = {"smoking": "No", "cleanliness": "Organised"}
    weighted = rank(pool, user, method="weighted").set_index("user_name")["Match_Score"]
    cosine = rank_by_cosine(pool, user)
    assert weighted["Sometimes"] > weighted["Smoker"]
    assert cosine["user_name"].tolist() == ["Sometimes", "Smoker"]
    assert cosine.set_index("user_name").loc["Sometimes", "Match_Score"] == pytest.approx(
        100 * (1.0 * np.cos(np.pi / 4) + 2.5) / 3.5)  # default weights: smoking 1, cleanliness 2.5


def test_cosine_score_parts_add_up():
    pool = pd.DataFrame([{"user_name": "A", "smoking": "Occasionally", "cleanliness": "Organised", "pets": "Pet-Friendly"}])
    user = {"smoking": "No", "cleanliness": "Organised", "pets": "Pet-Friendly"}
    row = rank_by_cosine(pool, user).iloc[0]
    parts = score_parts(row, None, method="cosine")
    assert sum(e for _, e, _ in parts) == pytest.approx(row["Match_Score"])
    smoking_earned, smoking_possible = next((e, p) for l, e, p in parts if l == "Smoking")
    assert smoking_earned == pytest.approx(smoking_possible * np.cos(np.pi / 4))  # one step apart


def test_empty_pool_is_fine():
    empty = pd.DataFrame(columns=["user_name", "smoking"])
    assert rank_by_cosine(empty, {"smoking": "No"}).empty
