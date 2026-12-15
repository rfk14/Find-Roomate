import numpy as np
import pandas as pd
import pytest

import evaluate as ev


def test_precision_at_k():
    assert ev.precision_at_k(np.array([1, 1, 0, 0, 1, 1]), k=5) == pytest.approx(0.6)


def test_ndcg_is_1_for_the_best_order_and_lower_otherwise():
    assert ev.ndcg_at_k([0.9, 0.8, 0.5, 0.2, 0.1, 0.0], k=5) == pytest.approx(1.0)
    worse = ev.ndcg_at_k([0.0, 0.1, 0.2, 0.5, 0.8, 0.9], k=5)
    assert 0 < worse < 1


def test_ndcg_by_hand():
    # gains 0.5, 1.0: DCG = 0.5/log2(2) + 1/log2(3); ideal = 1/log2(2) + 0.5/log2(3)
    expected = (0.5 + 1 / np.log2(3)) / (1 + 0.5 / np.log2(3))
    assert ev.ndcg_at_k([0.5, 1.0], k=5) == pytest.approx(expected)


def test_ties_are_broken_at_random_not_by_position():
    rng = np.random.default_rng(0)
    firsts = {int(ev.ranked(np.zeros(3), rng)[0]) for _ in range(50)}
    assert firsts == {0, 1, 2}


def test_both_methods_beat_random_order_on_the_held_out_pairs():
    table = ev.evaluate_pairs(n_lists=200).set_index("Method")
    random = table.loc[ev.METHOD_NAMES["random"]]
    for method in ("weighted", "cosine", "cosine_onehot"):
        row = table.loc[ev.METHOD_NAMES[method]]
        assert row["Precision@5"] > random["Precision@5"] and row["NDCG@5"] > random["NDCG@5"]


def test_pair_scores_match_the_app_formulas():
    pair = pd.DataFrame([{
        "student1_cleanliness": "Very Clean", "student1_noiseTolerance": "Low", "student1_smoking": "No", "student1_petFriendly": "Yes",
        "student2_cleanliness": "Clean", "student2_noiseTolerance": "Low", "student2_smoking": "No", "student2_petFriendly": "No",
        "compatibility_score": 70,
    }])
    s = ev.score_pairs(pair).iloc[0]
    # weights: clean 2.5, noise 1, smoking 1, pets 1 -> total 5.5
    assert s["weighted"] == pytest.approx((2.5 * (2 / 3) + 1 * 1 + 1 * 1 + 1 * 0) / 5.5)
    assert s["cosine_onehot"] == pytest.approx((1 + 1) / 5.5)   # only noise and smoking identical
    # scale encoding: cleanliness one step of 3 apart (cos 30°), pets opposite (cos 90° = 0)
    assert s["cosine"] == pytest.approx((2.5 * np.cos(np.pi / 6) + 1 + 1 + 0) / 5.5)


def test_ratings_evaluation_needs_enough_ratings_per_visitor():
    few = pd.DataFrame({"session": ["a"] * 3, "stars": [5, 1, 3], "sim_smoking": [1.0, 0.0, 0.5]})
    assert ev.evaluate_ratings(few) is None
    many = pd.DataFrame({"session": ["a"] * 8, "stars": [5, 5, 4, 1, 1, 1, 1, 3],
                         "sim_smoking": [1, 1, 1, 0, 0, 0, 0, 0.5], "sim_pets": [1] * 8})
    table = ev.evaluate_ratings(many).set_index("Method")
    assert table.loc[ev.METHOD_NAMES["weighted"], "NDCG@5"] == pytest.approx(1.0)
