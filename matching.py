"""
matching.py - the whole matching idea in one small, explainable file.

1. Ordinal encoding : every habit answer becomes a number between 0.0 and 1.0.
2. Manhattan similarity : per habit, similarity = 1 - |you - them|  (1.0 = identical).
3. Weighted average of the habit similarities, scaled to 0-100.

(The OLS linear calibration that maps this raw score onto real compatibility
ratings lives in data_demo.ipynb; no black-box model is used anywhere.)
"""
import pandas as pd

# ---- Tier 1: hard rules (exact match required when switched on) ----
HARD_RULES = {
    "work_shift": ["Morning", "Evening", "Night"],
    "sleep_type": ["Light Sleeper", "Heavy Sleeper"],
}

# ---- Tier 2: soft habits, ordinal-encoded to 0.0 - 1.0 ----
ENCODINGS = {
    "cleanliness": {"Messy": 0.0, "Both": 0.5, "Organised": 1.0},
    "noise_preference": {"Noisy": 0.0, "Quiet": 1.0},
    "pets": {"No Pets": 0.0, "Okay with Roommate's Pets": 0.5, "Has Cat": 1.0, "Has Dog": 1.0},
}
SOFT_HABITS = list(ENCODINGS)
HABIT_LABELS = {
    "work_shift": "Work shift",
    "sleep_type": "Sleep type",
    "cleanliness": "Cleanliness",
    "noise_preference": "Noise level",
    "pets": "Pets",
}
NEUTRAL = 0.5  # used only if a value is missing / unknown


def encode(habit, value):
    """Ordinal-encode one answer (unknown or missing -> neutral 0.5)."""
    return ENCODINGS[habit].get(str(value).strip(), NEUTRAL)


def manhattan_similarity(a, b):
    """1 - |a - b| for two encoded values in [0, 1]."""
    return 1.0 - abs(a - b)


def rank_matches(pool, user, weights=None):
    """
    Score every candidate in `pool` against `user` (a dict with the soft-habit keys).

    Adds one `sim_<habit>` column per habit (0-1) and `Match_Score` (0-100),
    then returns the pool sorted best-first. `weights` maps habit -> importance
    (default: all 1). If every weight is 0 the habits count equally.
    """
    weights = {h: 1.0 for h in SOFT_HABITS} | (weights or {})
    total = sum(weights.values())
    if total <= 0:
        weights, total = {h: 1.0 for h in SOFT_HABITS}, float(len(SOFT_HABITS))

    out = pool.copy()
    score = pd.Series(0.0, index=out.index)
    for habit in SOFT_HABITS:
        encoded = out[habit].map(lambda v, h=habit: encode(h, v)).astype(float)
        out[f"sim_{habit}"] = 1.0 - (encode(habit, user[habit]) - encoded).abs()
        score += weights[habit] * out[f"sim_{habit}"]
    out["Match_Score"] = 100.0 * score / total
    return out.sort_values("Match_Score", ascending=False, kind="stable")


def breakdown(row, user):
    """Habit-by-habit comparison lines: (label, your value, their value, similarity 0-1)."""
    lines = []
    for habit in ("work_shift", "sleep_type"):
        same = str(row[habit]).strip() == str(user[habit]).strip()
        lines.append((HABIT_LABELS[habit], user[habit], row[habit], 1.0 if same else 0.0))
    for habit in SOFT_HABITS:
        lines.append((HABIT_LABELS[habit], user[habit], row[habit], float(row[f"sim_{habit}"])))
    return lines
