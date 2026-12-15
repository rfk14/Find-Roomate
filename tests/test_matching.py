import pandas as pd
import pytest

from matching import apply_hard_rules, habit_similarity, rank, rank_matches, score_parts, tied_at_top
from schema import ensure_schema


def test_pets_same_answer_full_points_different_answer_zero():
    assert habit_similarity("pets", "Pet-Friendly", "Pet-Friendly") == 1.0
    assert habit_similarity("pets", "Not Pet-Friendly", "Not Pet-Friendly") == 1.0
    assert habit_similarity("pets", "Pet-Friendly", "Not Pet-Friendly") == 0.0


def test_benchmark_pet_answers_map_to_the_survey_question():
    assert habit_similarity("pets", "Has Dog", "Pet-Friendly") == 1.0  # owners live with pets
    assert habit_similarity("pets", "Has Cat", "Not Pet-Friendly") == 0.0
    assert habit_similarity("pets", "No Pets", "Pet-Friendly") is None  # says nothing, so skipped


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


def test_hard_rules_shift_and_same_pet_answer():
    pool = pd.DataFrame([
        {"user_name": "Night", "work_shift": "Night", "pets": "Pet-Friendly"},
        {"user_name": "Dog", "work_shift": "Morning", "pets": "Has Dog"},
        {"user_name": "Ok", "work_shift": "Morning", "pets": "Not Pet-Friendly"},
        {"user_name": "Unknown", "work_shift": "Morning", "pets": "No Pets"},
    ])
    user = {"work_shift": "Morning", "pets": "Not Pet-Friendly"}
    assert apply_hard_rules(pool, user, ["work_shift", "pets"])["user_name"].tolist() == ["Ok"]
    user = {"work_shift": "Morning", "pets": "Pet-Friendly"}
    assert apply_hard_rules(pool, user, ["work_shift", "pets"])["user_name"].tolist() == ["Dog"]


def test_benchmark_rows_get_smoking_and_sleep_schedule():
    df = ensure_schema(pd.DataFrame([
        {"user_name": "x", "smoking_drinking": "Smoker", "bedtime": "10 PM"},
        {"user_name": "y", "smoking_drinking": "Okay with Roommate's Habits", "bedtime": "1 AM"},
    ]))
    assert df["smoking"].tolist()[0] == "Yes" and pd.isna(df["smoking"].tolist()[1])
    assert df["sleep_schedule"].tolist() == ["Early Bird", "Night Owl"]


def test_score_parts_add_up_to_the_match_score():
    pool = pd.DataFrame([{"user_name": "A", "cleanliness": "Organised", "smoking": "Occasionally",
                          "pets": "Not Pet-Friendly", "sleep_schedule": "Early Bird"}])
    user = {"cleanliness": "Organised", "smoking": "No", "pets": "Pet-Friendly", "sleep_schedule": "Early Bird"}
    weights = {"cleanliness": 2, "smoking": 3, "pets": 2, "sleep_schedule": 1}
    row = rank_matches(pool, user, weights).iloc[0]
    parts = {label: (earned, possible) for label, earned, possible in score_parts(row, weights)}
    assert sum(p for _, p in parts.values()) == pytest.approx(100.0)
    assert sum(e for e, _ in parts.values()) == pytest.approx(row["Match_Score"])
    assert parts["Smoking"] == pytest.approx((18.75, 37.5))  # 3 of 8 weight, "No" vs "Occasionally" = half
    assert parts["Pets"] == pytest.approx((0.0, 25.0))      # different answer, no points


def test_score_parts_skip_unanswered_and_zero_weight_habits():
    pool = pd.DataFrame([{"user_name": "A", "cleanliness": "Organised", "smoking": None, "pets": "Pet-Friendly"}])
    user = {"cleanliness": "Organised", "smoking": "No", "pets": "Pet-Friendly"}
    weights = {"pets": 0}
    row = rank_matches(pool, user, weights).iloc[0]
    assert [label for label, _, _ in score_parts(row, weights)] == ["Cleanliness"]


def test_blank_answer_does_not_pass_a_deal_breaker():
    pool = pd.DataFrame({"user_name": ["A", "B"], "gender": ["Male", None], "work_shift": ["Morning", "Morning"]})
    kept = apply_hard_rules(pool, {"gender": "Male", "work_shift": "Morning"}, ["work_shift", "gender"])
    assert kept["user_name"].tolist() == ["A"]


def test_load_profiles_has_samples_and_real_students():
    import schema
    everyone = schema.load_profiles()
    counts = everyone[schema.SOURCE_COL].value_counts()
    assert counts[schema.BENCH] == 750 and counts[schema.REAL] == len(pd.read_csv(schema.REAL_PROFILES_PATH))


# ---- ties: equal scores in a random but repeatable order --------------------
def _tied_pool():
    same = {"work_shift": "Morning", "sleep_schedule": "Early Bird", "cleanliness": "Organised",
            "noise_preference": "Quiet", "smoking": "No", "pets": "Pet-Friendly"}
    rows = [{"user_name": f"Same-{i}"} | same for i in range(8)]
    rows.append({"user_name": "Worse"} | same | {"smoking": "Yes"})
    return pd.DataFrame(rows), same


def test_ties_keep_file_order_without_a_seed():
    pool, me = _tied_pool()
    order = rank(pool, me)["user_name"].tolist()
    assert order[:8] == [f"Same-{i}" for i in range(8)]


def test_tie_seed_shuffles_only_the_ties_and_is_repeatable():
    pool, me = _tied_pool()
    a = rank(pool, me, tie_seed=123)["user_name"].tolist()
    assert a == rank(pool, me, tie_seed=123)["user_name"].tolist()  # same visit, same order
    assert a[-1] == "Worse"                                      # a lower score is never moved up
    assert sorted(a[:8]) == sorted(f"Same-{i}" for i in range(8))
    orders = {tuple(rank(pool, me, tie_seed=s)["user_name"][:8]) for s in range(10)}
    assert len(orders) > 1                                       # different visits, different order


def test_tied_at_top_counts_people_sharing_the_best_score():
    pool, me = _tied_pool()
    assert tied_at_top(rank(pool, me)) == 8
    assert tied_at_top(rank(pool.iloc[[0, 8]], me)) == 1
    assert tied_at_top(pool.iloc[0:0].assign(Match_Score=[])) == 0
