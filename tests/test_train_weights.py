import numpy as np
import pandas as pd
import pytest

import train_weights as tw

LEVELS = {"cleanliness": ["Relaxed", "Moderate", "Clean", "Very Clean"],
          "noiseTolerance": ["Very Low", "Low", "Moderate", "High", "Very High"],
          "smoking": ["Yes", "Occasionally", "No"], "petFriendly": ["No", "Yes"]}


def synthetic_pairs(n=400, seed=0):
    """Pairs whose score is 20 + 40 x smoking similarity + 10 x pets similarity."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        row = {f"student{i}_{col}": rng.choice(vals) for i in (1, 2) for col, vals in LEVELS.items()}
        smoke = {"Yes": 0.0, "Occasionally": 0.5, "No": 1.0}
        pets = {"No": 0.0, "Yes": 1.0}
        row["compatibility_score"] = (20 + 40 * (1 - abs(smoke[row["student1_smoking"]] - smoke[row["student2_smoking"]]))
                                      + 10 * (1 - abs(pets[row["student1_petFriendly"]] - pets[row["student2_petFriendly"]])))
        rows.append(row)
    return pd.DataFrame(rows)


def test_fit_recovers_the_points_behind_the_scores():
    points, intercept, n = tw.fit_points(synthetic_pairs())
    assert n == 400
    assert points["smoking"] == pytest.approx(40, abs=1e-6)
    assert points["pets"] == pytest.approx(10, abs=1e-6)
    assert points["cleanliness"] == pytest.approx(0, abs=1e-6)  # never negative, and 0 here
    assert intercept == pytest.approx(20, abs=1e-6)


def test_weights_put_the_strongest_habit_at_the_top_of_the_sliders():
    w = tw.to_weights({"smoking": 40, "pets": 10, "cleanliness": 0, "noise_preference": 22})
    assert w == {"smoking": 2.5, "pets": 0.5, "cleanliness": 0.0, "noise_preference": 1.5}
