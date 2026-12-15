import pandas as pd

from matching import DEFAULT_WEIGHTS
from survey_weights import load_people, score_gains, weights_from_gains


def people(rows):
    return pd.DataFrame(rows, columns=["past_roommate_score", "past_roommate_habits"])


def test_weight_is_one_plus_the_gain_rounded_to_a_half():
    df = people([
        (9, "Clean / Organised"), (8, "Clean / Organised; Non-smoker"),
        (6, "Same sleep schedule"), (5, "Non-smoker"), (None, "Clean / Organised"),
    ])
    gains = score_gains(df).set_index("habit")
    assert gains.loc["cleanliness", "gain"] == 8.5 - 5.5      # blank score is left out
    w = weights_from_gains(gains.reset_index())
    assert w["cleanliness"] == 4.0                             # 1 + 3.0
    assert w["smoking"] == 1.0                                 # negative gain counts as 0
    assert w["pets"] == 1.0                                    # not asked


def test_default_weights_match_the_survey_in_real_students():
    w = weights_from_gains(score_gains(load_people()))
    assert {h: DEFAULT_WEIGHTS[h] for h in w} == w
    assert max(w, key=w.get) == "cleanliness"
