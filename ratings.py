"""
ratings.py - the "Would you live with them?" step.

1. Under each match, a student gives 1 to 5 stars.
2. save_rating() adds one line to match_ratings.csv: the stars, the match
   percent, the match's profile name, and how similar the two people were on
   each habit (0-1). The rater is a random session code, never a name, and
   the file is git-ignored.
3. suggest_weights() looks at all ratings so far: a habit where "more similar"
   goes together with "more stars" should count more. Its weight follows the
   correlation (r) between that habit's similarity and the stars.
"""
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from matching import DEFAULT_WEIGHTS

RATINGS_PATH = Path("match_ratings.csv")
RATED_HABITS = ["sleep_schedule", "cleanliness", "noise_preference", "smoking", "pets"]
COLUMNS = ["rated_at", "session", "match_name", "match_score", "stars"] + [
    f"sim_{h}" for h in RATED_HABITS
]
MIN_RATINGS = 10  # fewer than this is too little to learn from
TOP_WEIGHT = max(DEFAULT_WEIGHTS.values())  # the strongest habit gets the top default weight (cleanliness, 2.5)


def save_rating(match_row, stars, session, path=None):
    """Add one rating (1-5 stars) for a match shown in the app."""
    if not 1 <= int(stars) <= 5:
        raise ValueError("stars must be 1 to 5")
    line = {
        "rated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "session": session,
        "match_name": match_row["user_name"],
        "match_score": round(float(match_row["Match_Score"]), 1),
        "stars": int(stars),
    } | {f"sim_{h}": match_row.get(f"sim_{h}") for h in RATED_HABITS}
    path = Path(path or RATINGS_PATH)
    pd.DataFrame([line], columns=COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False)


def load_ratings(path=None):
    """All ratings, keeping only the latest one when someone re-rates the same match."""
    path = Path(path or RATINGS_PATH)
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    ratings = pd.read_csv(path)
    return ratings.drop_duplicates(["session", "match_name"], keep="last").reset_index(drop=True)


def suggest_weights(ratings, min_ratings=MIN_RATINGS):
    """Weights learned from the stars, or None when there are too few ratings.

    weight = r / (largest r) x TOP_WEIGHT, rounded. A habit with r <= 0 (or no
    data) gets 0, because matching on it did not lead to higher stars.
    """
    if len(ratings) < min_ratings:
        return None
    stars = ratings["stars"].astype(float)
    corr = {}
    for habit in RATED_HABITS:
        sims = pd.to_numeric(ratings[f"sim_{habit}"], errors="coerce")
        r = sims.corr(stars)
        corr[habit] = r if pd.notna(r) and r > 0 else 0.0
    best = max(corr.values())
    if best <= 0:
        return None
    return {h: round(r / best * TOP_WEIGHT, 2) for h, r in corr.items()}
