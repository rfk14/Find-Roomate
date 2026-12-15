#!/usr/bin/env python3
"""
survey_weights.py - what the class survey says about each habit.

The app's default weights are chosen by training and validation on rated pairs
(train_weights.py, pipeline.py). This script is the check against our own
students: it is how the survey supports or contradicts those weights, and it is
where the sleep-schedule weight is judged (the pairs have no sleep data).

The survey asks two questions about a current or recent roommate:
  * "How compatible were you overall?" (1-10)
  * "Which of these habits did your roommate have?"

For each habit we compare the average score when the roommate had that habit
with the average score when they did not. The difference is the "gain".
p is a permutation test: how often shuffling who had the habit gives a gain at
least that large. p < 0.05 means the gain is unlikely to be chance.

weights_from_gains() is the earlier survey-only rule (weight = 1 + gain,
rounded to the nearest 0.5, a gain below 0 counts as 0). It is kept for
comparison; it is not the app's default any more.

    python survey_weights.py                        # real_students.csv
    python survey_weights.py --survey export.csv    # a Jotform export, read in memory
"""
import argparse

import numpy as np
import pandas as pd

from schema import REAL_PROFILES_PATH

# survey habit -> the app's habit
SURVEY_HABITS = {
    "Clean / Organised": "cleanliness",
    "Same sleep schedule": "sleep_schedule",
    "Quiet": "noise_preference",
    "Non-smoker": "smoking",
}


def permutation_p(scores, had, n=5000, seed=0):
    """Share of random relabellings with a gain at least as large (either direction)."""
    if had.all() or not had.any():
        return float("nan")
    rng = np.random.default_rng(seed)
    s, h = scores.to_numpy(dtype=float), had.to_numpy(dtype=bool)
    observed = abs(s[h].mean() - s[~h].mean())
    hits = sum(abs((p := s[rng.permutation(len(s))])[h].mean() - p[~h].mean()) >= observed - 1e-12 for _ in range(n))
    return (hits + 1) / (n + 1)


def score_gains(people):
    """One row per habit: average score with and without it, the gain and its p-value."""
    rated = people[pd.to_numeric(people["past_roommate_score"], errors="coerce").notna()]
    scores = pd.to_numeric(rated["past_roommate_score"]).astype(float)
    habits = rated["past_roommate_habits"].fillna("").str.split("; ")
    rows = []
    for survey_habit, habit in SURVEY_HABITS.items():
        had = habits.map(lambda listed, h=survey_habit: h in listed)
        with_it, without = scores[had].mean(), scores[~had].mean()
        rows.append({
            "habit": habit, "roommate had": survey_habit,
            "avg with": round(with_it, 2), "n with": int(had.sum()),
            "avg without": round(without, 2), "n without": int((~had).sum()),
            "gain": round(with_it - without, 2),
            "p": round(permutation_p(scores, had), 3),
        })
    return pd.DataFrame(rows)


def weights_from_gains(gains):
    """weight = 1 + gain (a gain below 0, or no data, counts as 0), rounded to the nearest 0.5."""
    weights = {}
    for r in gains.itertuples():
        gain = r.gain if pd.notna(r.gain) and r.gain > 0 else 0.0
        weights[r.habit] = round((1 + gain) * 2) / 2
    return weights | {"pets": 1.0}  # not asked in the survey


def load_people(survey_path=None, real_path=REAL_PROFILES_PATH):
    if survey_path:
        import merge_real_data as m  # only needed for a raw export
        survey = m.oldest_first(pd.read_csv(survey_path, encoding="utf-8-sig", dtype=str))
        rows = m.convert(survey, salt="any")[0]
        return rows.drop_duplicates("user_name", keep="last")  # newest answer per person
    return pd.read_csv(real_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--survey", help="Jotform export CSV (default: real_students.csv)")
    args = ap.parse_args()
    people = load_people(args.survey)
    gains = score_gains(people)
    rated = int(pd.to_numeric(people["past_roommate_score"], errors="coerce").notna().sum())
    print(f"{len(people)} people, {rated} gave a past-roommate score\n")
    print(gains.to_string(index=False))
    print("\nSurvey-only rule (for comparison, not the app's default):", weights_from_gains(gains))
