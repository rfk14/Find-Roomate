"""
matching.py - the whole matching idea in one small, explainable file.

1. Deal-breakers (hard rules): you pick which answers must be the same
   (work shift is picked by default; gender, cleanliness, noise, smoking and
   pets can be added, and work shift can be removed). Anyone with a different
   answer on a deal-breaker is hidden, not just scored low.
2. Ordinal encoding: each scored habit answer becomes a number from 0.0 to 1.0.
   Pets is yes/no, so it is 1 or 0.
3. Manhattan similarity per habit: 1 - |you - them|  (1.0 = identical).
   For pets this means: same answer = full points, different answer = 0.
4. Match_Score = weighted average of the habit similarities, 0-100.
   A habit that either person did not answer is left out of the average
   rather than guessed.
5. score_parts() splits that score into points per habit, so the app can
   show where the percent comes from.

Second method, a content-based recommender (cosine similarity, k-NN):
6. Scale (angle) encoding: each answer, already a number x from 0 to 1, becomes
   a short arrow [cos(90° x), sin(90° x)]. No = 0° , Occasionally = 45°,
   Yes = 90°: close answers point in close directions. A yes/no question
   (pets) gives [1,0] or [0,1], which is ordinary one-hot encoding.
   Each arrow is multiplied by sqrt(weight) so the weights still count.
7. Cosine similarity of the two people's joined vectors: (u . v) / (|u| |v|).
   Per habit this gives cos(90° x |a - b|): 1 for the same answer, 0.71 for
   one step apart on a 3-point scale, 0 for opposite ends.
8. The k nearest neighbours (highest cosine) are your top k matches.
   (scale=False gives plain one-hot vectors, the first version: only
   identical answers count. evaluate.py keeps it for comparison.)

The score shown in the app is this raw similarity. No calibration is applied.
"""
import numpy as np
import pandas as pd

from schema import ENCODINGS

METHODS = {"weighted": "Weighted habit score", "cosine": "Cosine similarity (k-NN)"}

# ---- Tier 1: deal-breakers (hard rules) ----
DEAL_BREAKER_OPTIONS = ["work_shift", "gender", "cleanliness", "noise_preference", "smoking", "pets"]
DEFAULT_DEAL_BREAKERS = ["work_shift"]

# ---- Tier 2: scored habits ----
SOFT_HABITS = ["sleep_schedule", "sleep_type", "cleanliness", "noise_preference", "smoking", "pets"]
# Chosen by pipeline.py (training, 5-fold validation, test on 1,333 rated pairs):
# weights learned from the pairs did no better on validation than counting every
# habit the same, so the simpler choice wins: every habit starts at 2 (slider 4 of 5).
DEFAULT_WEIGHTS = {
    "cleanliness": 2.0,
    "noise_preference": 2.0,
    "smoking": 2.0,
    "pets": 2.0,
    "sleep_schedule": 2.0,    # not in the pairs; the class survey hints it helps (p = 0.19), so the same as the rest
    "sleep_type": 1.0,        # only the sample profiles have it: half weight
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
    """Keep candidates with the same answer as `user` on every deal-breaker in `rules`.

    A candidate who left a deal-breaker blank does not pass it (we cannot tell).
    """
    keep = pd.Series(True, index=pool.index)
    for rule in rules:
        keep &= pool[rule].map(lambda v, r=rule: same_answer(r, user.get(r), v))
    return pool[keep]


def resolve_weights(weights=None):
    """Fill in missing weights from DEFAULT_WEIGHTS. If every weight is 0, all habits count equally."""
    weights = DEFAULT_WEIGHTS | (weights or {})
    if sum(weights[h] for h in SOFT_HABITS) <= 0:
        weights = {h: 1.0 for h in SOFT_HABITS}
    return weights


def rank_matches(pool, user, weights=None):
    """
    Score every candidate in `pool` against `user` (a dict of habit answers).

    Adds one `sim_<habit>` column per habit (0-1, empty when not comparable),
    `habits_compared` and `Match_Score` (0-100), then returns the pool sorted
    best-first. `weights` maps habit -> importance (missing keys use
    DEFAULT_WEIGHTS). If every weight is 0 the habits count equally.
    """
    weights = resolve_weights(weights)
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
    """Habit-by-habit lines: (label, your value, their value, similarity 0-1 or None).

    Work shift is not scored, but it is shown as Same / Different because it is
    the usual deal-breaker.
    """
    lines = []
    for habit in ["work_shift"]:
        same = same_answer(habit, user.get(habit), row.get(habit))
        lines.append((HABIT_LABELS[habit], user.get(habit), row.get(habit), 1.0 if same else 0.0))
    for habit in SOFT_HABITS:
        sim = row.get(f"sim_{habit}")
        sim = None if sim is None or pd.isna(sim) else float(sim)
        lines.append((HABIT_LABELS[habit], user.get(habit), row.get(habit), sim))
    return lines


def score_parts(row, weights=None, method="weighted"):
    """Where the percent comes from: (label, points earned, points possible) per habit.

    Only habits both people answered count. Each one can give up to its share of
    the total weight, so the possible points add up to 100 and the earned points
    add up to the row's Match_Score.
    Example: with the five survey habits at weight 2 each (total 10), smoking is
    worth 20 points; "No" vs "Occasionally" (similarity 0.5) earns 10 of them.
    With method="cosine" a habit earns cos(90° x distance) of its points:
    all for the same answer, 71% for one step apart on a 3-point scale.
    """
    weights = resolve_weights(weights)
    sims = {}
    for habit in SOFT_HABITS:
        sim = row.get(f"sim_{habit}")
        if sim is not None and not pd.isna(sim) and weights[habit] > 0:
            sims[habit] = float(sim)
    total = sum(weights[h] for h in sims)
    if total <= 0:
        return []
    parts = []
    for habit, sim in sims.items():
        possible = 100.0 * weights[habit] / total
        if method == "cosine":
            earned = possible * float(np.cos(np.pi / 2 * (1.0 - sim)))  # distance |a - b| = 1 - sim
        else:
            earned = possible * sim
        parts.append((HABIT_LABELS[habit], earned, possible))
    return parts


# ------------------------------------------------- method 2: cosine similarity
def scale_vector(codes, weights):
    """One arrow [cos(90° x), sin(90° x)] per habit, scaled by sqrt(weight), joined into one vector."""
    blocks = [np.array([np.cos(np.pi / 2 * x), np.sin(np.pi / 2 * x)]) * np.sqrt(weights[h]) for h, x in codes.items()]
    return np.concatenate(blocks)


def one_hot(codes, categories, weights):
    """Concatenate one one-hot block per habit, scaled by sqrt(weight).

    codes: habit -> encoded answer (from ENCODINGS); categories: habit -> list of
    possible encoded answers. Returns a 1-D numpy vector.
    """
    blocks = []
    for habit, options in categories.items():
        block = np.zeros(len(options))
        block[options.index(codes[habit])] = 1.0
        blocks.append(block * np.sqrt(weights[habit]))
    return np.concatenate(blocks)


def cosine_similarity(codes_a, codes_b, weights, scale=True):
    """Cosine similarity (0-1) of two people's answer vectors, or None.

    scale=True: scale (angle) encoding, close answers get partial credit.
    scale=False: plain one-hot encoding, only identical answers count.
    Only habits both people answered (and with weight > 0) go into the vectors,
    the same "leave it out, don't guess" rule as the weighted score.
    """
    shared = [h for h in codes_a if codes_a[h] is not None and codes_b.get(h) is not None and weights.get(h, 0) > 0]
    if not shared:
        return None
    a = {h: codes_a[h] for h in shared}
    b = {h: codes_b[h] for h in shared}
    if scale:
        u, v = scale_vector(a, weights), scale_vector(b, weights)
    else:
        # Only the answers that occur here get a slot: any other answer would be 0 in
        # both vectors and change nothing.
        categories = {h: sorted({a[h], b[h]}) for h in shared}
        u, v = one_hot(a, categories, weights), one_hot(b, categories, weights)
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def rank_by_cosine(pool, user, weights=None):
    """Like rank_matches, but Match_Score is 100 x cosine similarity (k-NN ranking).

    Keeps the sim_<habit> columns from rank_matches so the app can still show
    Same / Close / Different and save ratings.
    """
    weights = resolve_weights(weights)
    out = rank_matches(pool, user, weights)
    mine = {h: encode(h, user.get(h)) for h in SOFT_HABITS}

    def score(row):
        theirs = {h: encode(h, row[h]) for h in SOFT_HABITS}
        cos = cosine_similarity(mine, theirs, weights)
        return 0.0 if cos is None else 100.0 * cos

    out["Match_Score"] = out.apply(score, axis=1) if len(out) else pd.Series(dtype=float)
    return out.sort_values(["Match_Score", "habits_compared"], ascending=False, kind="stable")


def rank(pool, user, weights=None, method="weighted", tie_seed=None):
    """Rank candidates with either method ("weighted" or "cosine").

    People with the same score cannot be told apart by their answers. Without
    tie_seed they keep file order, which always puts the earliest profiles
    first. With tie_seed (an int) the pool is shuffled first, so ties come out
    in a random order that stays the same for the same seed.
    """
    if tie_seed is not None:
        pool = pool.sample(frac=1, random_state=tie_seed % 2**32)
    return rank_by_cosine(pool, user, weights) if method == "cosine" else rank_matches(pool, user, weights)


def tied_at_top(ranked):
    """How many people share the best Match_Score (rounded so float noise is not a difference)."""
    if ranked.empty:
        return 0
    scores = ranked["Match_Score"].round(6)
    return int((scores == scores.iloc[0]).sum())
