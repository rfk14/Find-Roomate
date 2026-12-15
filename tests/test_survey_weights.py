import pandas as pd

from survey_weights import score_gains, weights_from_gains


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


def test_p_value_is_small_only_for_a_real_difference():
    clear = people([(9, "Clean / Organised")] * 20 + [(3, "")] * 20)
    noise = people([(s, "Clean / Organised" if (i // 4) % 2 else "") for i, s in enumerate([5, 6, 7, 8] * 10)])  # same scores in both groups
    assert score_gains(clear).set_index("habit").loc["cleanliness", "p"] < 0.01
    assert score_gains(noise).set_index("habit").loc["cleanliness", "p"] > 0.2
