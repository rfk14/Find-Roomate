"""
matching.py - the whole matching idea in one small, explainable file.

1. Hard rules: work shift must match (optional: same gender, same pet answer ...).
2. Ordinal encoding: each scored habit answer becomes a number from 0.0 to 1.0.
   Pets is yes/no, so it is 1 or 0.
3. Manhattan similarity per habit: 1 - |you - them|  (1.0 = identical).
   For pets this means: same answer = full points, different answer = 0.
4. Match_Score = weighted average of the habit similarities, 0-100.
   A habit that either person did not answer is left out of the average
   rather than guessed.

The score shown in the app is this raw similarity. No calibration is applied.
"""
import pandas as pd

from schema import ENCODINGS

# ---- Tier 1: hard rules ----
HARD_RULES = ["work_shift"]
OPTIONAL_HARD_RULES = ["gender", "pets"]  # pets = keep only people with the same pet answer

# ---- Tier 2: scored habits ----
SOFT_HABITS = ["sleep_schedule", "sleep_type", "cleanliness", "noise_preference", "smoking", "pets"]
DEFAULT_WEIGHTS = {
    "sleep_schedule": 1.0,
    "sleep_type": 0.5,       # benchmark-only answer
    "cleanliness": 1.0,
    "noise_preference": 1.0,
    "smoking": 1.5,          # strongest habit in training_data.csv (r = 0.55 vs 0.38-0.51)
    "pets": 1.0,
}
HABIT_LABELS = {
    "work_shift": "Work shift",
    "gender": "Gender",
    "sleep_schedule": "Sleep schedule",
    "sleep_type": "Sleep type",
    "cleanliness": "Cleanliness",
    "noise_preference": "Noise level",
    "smoking": "Smoking",
    "pets": "Pets",
}


def _text(value):
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    value = str(value).strip()
    return value or None


def encode(habit, value):
    """Ordinal-encode one answer. Missing or unknown -> None (not guessed)."""
    return ENCODINGS[habit].get(_text(value))


def habit_similarity(habit, a, b):
    """Similarity 0-1 for one habit, or None if it cannot be compared."""
    ea, eb = encode(habit, a), encode(habit, b)
    if ea is None or eb is None:
        return None
    return 1.0 - abs(ea - eb)


def same_answer(habit, a, b):
    """Hard-rule check: True when both people gave the same answer.

    Scored habits compare their numbers, so a benchmark "Has Dog" and a survey
    "Pet-Friendly" count as the same pet answer.
    """
    if habit in ENCODINGS:
        return habit_similarity(habit, a, b) == 1.0
    return _text(a) == _text(b)


def apply_hard_rules(pool, user, rules):
    """Keep candidates that pass every rule in `rules` (names from HARD_RULES / OPTIONAL_HARD_RULES)."""
    keep = pd.Series(True, index=pool.index)
    for rule in rules:
        keep &= pool[rule].map(lambda v, r=rule: same_answer(r, user.get(r), v))
    return pool[keep]


def rank_matches(pool, user, weights=None):
    """
    Score every candidate in `pool` against `user` (a dict of habit answers).

    Adds one `sim_<habit>` column per habit (0-1, empty when not comparable),
    `habits_compared` and `Match_Score` (0-100), then returns the pool sorted
    best-first. `weights` maps habit -> importance (missing keys use
    DEFAULT_WEIGHTS). If every weight is 0 the habits count equally.
    """
    weights = DEFAULT_WEIGHTS | (weights or {})
    if sum(weights[h] for h in SOFT_HABITS) <= 0:
        weights = {h: 1.0 for h in SOFT_HABITS}

    out = pool.copy()
    score = pd.Series(0.0, index=out.index)
    used = pd.Series(0.0, index=out.index)
    compared = pd.Series(0, index=out.index)
    for habit in SOFT_HABITS:
        if habit not in out.columns:
            out[habit] = pd.NA
        sims = out[habit].map(lambda v, h=habit: habit_similarity(h, user.get(h), v)).astype(float)
        out[f"sim_{habit}"] = sims
        known = sims.notna()
        score += (weights[habit] * sims).where(known, 0.0)
        used += pd.Series(weights[habit], index=out.index).where(known, 0.0)
        compared += known.astype(int)
    out["habits_compared"] = compared
    out["Match_Score"] = (100.0 * score / used.where(used > 0)).fillna(0.0)
    return out.sort_values(["Match_Score", "habits_compared"], ascending=False, kind="stable")


def breakdown(row, user):
    """Habit-by-habit lines: (label, your value, their value, similarity 0-1 or None)."""
    lines = []
    for habit in HARD_RULES:
        same = same_answer(habit, user.get(habit), row.get(habit))
        lines.append((HABIT_LABELS[habit], user.get(habit), row.get(habit), 1.0 if same else 0.0))
    for habit in SOFT_HABITS:
        sim = row.get(f"sim_{habit}")
        sim = None if sim is None or pd.isna(sim) else float(sim)
        lines.append((HABIT_LABELS[habit], user.get(habit), row.get(habit), sim))
    return lines
