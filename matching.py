"""
matching.py - the whole matching idea in one small, explainable file.

1. Hard rules: work shift must match (optional: same gender, no pet conflict).
2. Ordinal encoding: each scored habit answer becomes a number from 0.0 to 1.0.
3. Manhattan similarity per habit: 1 - |you - them|  (1.0 = identical).
   Pets use a conflict table instead (a pet owner vs "Not Pet-Friendly" = 0).
4. Match_Score = weighted average of the habit similarities, 0-100.
   A habit that either person did not answer is left out of the average
   rather than guessed.

The score shown in the app is this raw similarity. No calibration is applied.
"""
import pandas as pd

from schema import ENCODINGS, PET_OWNERS, PETS_ACCEPTED, PETS_NONE, PETS_REJECTED

# ---- Tier 1: hard rules ----
HARD_RULES = ["work_shift"]
OPTIONAL_HARD_RULES = ["gender", "pets"]  # pets = drop pairs with a pet conflict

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


def _pet_kind(value):
    v = _text(value)
    if v in PET_OWNERS:
        return PET_OWNERS[v]  # "cat" / "dog"
    if v in PETS_ACCEPTED:
        return "accepts"
    if v in PETS_REJECTED:
        return "rejects"
    if v in PETS_NONE:
        return "none"
    return None


def pet_similarity(a, b):
    """Pet compatibility 0-1, or None if either answer is missing/unknown.

    owner vs Not Pet-Friendly -> 0.0  (conflict)
    cat owner vs dog owner    -> 0.5  (two different animals)
    owner vs No Pets          -> 0.5  (benchmark: tolerance not stated)
    Pet-Friendly vs Not       -> 0.5  (neither owns one yet)
    everything else           -> 1.0
    """
    ka, kb = _pet_kind(a), _pet_kind(b)
    if ka is None or kb is None:
        return None
    owners = {"cat", "dog"}
    if ka in owners and kb in owners:
        return 1.0 if ka == kb else 0.5
    if ka in owners or kb in owners:
        other = kb if ka in owners else ka
        return {"rejects": 0.0, "accepts": 1.0, "none": 0.5}[other]
    return 0.5 if {ka, kb} == {"accepts", "rejects"} else 1.0


def pet_conflict(a, b):
    """True when one person owns a pet and the other is Not Pet-Friendly."""
    return pet_similarity(a, b) == 0.0


def habit_similarity(habit, a, b):
    """Similarity 0-1 for one habit, or None if it cannot be compared."""
    if habit == "pets":
        return pet_similarity(a, b)
    ea, eb = encode(habit, a), encode(habit, b)
    if ea is None or eb is None:
        return None
    return 1.0 - abs(ea - eb)


def apply_hard_rules(pool, user, rules):
    """Keep candidates that pass every rule in `rules` (names from HARD_RULES / OPTIONAL_HARD_RULES)."""
    keep = pd.Series(True, index=pool.index)
    for rule in rules:
        if rule == "pets":
            keep &= ~pool["pets"].map(lambda v: pet_conflict(user.get("pets"), v))
        else:
            keep &= pool[rule].map(_text) == _text(user.get(rule))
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
        same = _text(row.get(habit)) == _text(user.get(habit))
        lines.append((HABIT_LABELS[habit], user.get(habit), row.get(habit), 1.0 if same else 0.0))
    for habit in SOFT_HABITS:
        sim = row.get(f"sim_{habit}")
        sim = None if sim is None or pd.isna(sim) else float(sim)
        lines.append((HABIT_LABELS[habit], user.get(habit), row.get(habit), sim))
    return lines
