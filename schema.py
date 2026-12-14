"""
schema.py - the one place that defines profile columns and answer labels.

app.py, matching.py and merge_real_data.py all import from here, so a label
only has to be added once.

Answer labels come from two sources:
  * the Jotform survey real students fill in (Early Bird / Night Owl,
    Quiet / Moderate / Social, Pet-Friendly / Not Pet-Friendly, smoking ...)
  * the 750 synthetic Benchmark profiles (Light / Heavy Sleeper, Has Cat / Has Dog ...)
Both sets are kept as-is; matching.py knows how to compare them.
"""
import pandas as pd

SOURCE_COL, REAL, BENCH = "Source", "Real Student", "Benchmark"

# Original 15 benchmark columns, then the columns the real survey adds.
BASE_COLUMNS = [
    "user_name", "work_shift", "profession", "personality", "cleanliness", "bedtime",
    "wake_time", "sleep_type", "noise_preference", "social_energy_rating",
    "room_type_preference", "privacy_importance", "pets", "smoking_drinking",
    "dietary_restrictions",
]
SURVEY_COLUMNS = ["gender", "sleep_schedule", "smoking", "past_roommate_score", "past_roommate_habits"]
PROFILE_COLUMNS = BASE_COLUMNS + SURVEY_COLUMNS
ALL_COLUMNS = PROFILE_COLUMNS + [SOURCE_COL]
INT_COLUMNS = ["social_energy_rating", "past_roommate_score"]

# ---- answer labels -------------------------------------------------------------
WORK_SHIFTS = ["Morning", "Evening", "Night"]
SLEEP_SCHEDULES = ["Early Bird", "Night Owl"]
SLEEP_TYPES = ["Light Sleeper", "Heavy Sleeper"]
CLEANLINESS = ["Organised", "Both", "Messy"]
NOISE_LEVELS = ["Quiet", "Moderate", "Social", "Noisy"]  # Social = survey, Noisy = benchmark
SMOKING = ["No", "Occasionally", "Yes"]

PET_OWNERS = {"Has Cat": "cat", "Has Dog": "dog"}
PETS_ACCEPTED = ["Pet-Friendly", "Okay with Roommate's Pets"]
PETS_REJECTED = ["Not Pet-Friendly"]
PETS_NONE = ["No Pets"]  # benchmark: owns no pet, tolerance not stated
PET_OPTIONS = PETS_REJECTED + PETS_ACCEPTED + list(PET_OWNERS) + PETS_NONE

PAST_HABITS = ["Clean / Organised", "Quiet", "Same sleep schedule", "Non-smoker"]

# ---- ordinal encodings (0.0 - 1.0) for the scored habits ------------------------
ENCODINGS = {
    "sleep_schedule": {"Early Bird": 1.0, "Night Owl": 0.0},
    "sleep_type": {"Light Sleeper": 1.0, "Heavy Sleeper": 0.0},
    "cleanliness": {"Messy": 0.0, "Both": 0.5, "Organised": 1.0},
    "noise_preference": {"Quiet": 1.0, "Moderate": 0.5, "Social": 0.0, "Noisy": 0.0},
    "smoking": {"No": 1.0, "Occasionally": 0.5, "Yes": 0.0},
}

# Benchmark rows only have smoking_drinking; map the smoking part.
# "Okay with Roommate's Habits" says nothing about their own smoking -> unknown.
BENCH_SMOKING = {
    "Smoker": "Yes", "Both": "Yes",
    "Non-Smoker/Non-Drinker": "No", "Drinker": "No",
}
# Benchmark rows have a bedtime; up to 11 PM counts as Early Bird.
BENCH_EARLY_BEDTIMES = {"8 PM", "9 PM", "10 PM", "11 PM"}


def ensure_schema(df):
    """Return a copy of `df` with every profile column present.

    Old files get the new survey columns added. Benchmark rows get smoking and
    sleep_schedule derived from smoking_drinking and bedtime where those are blank.
    """
    df = df.copy()
    for col in ALL_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    df[SOURCE_COL] = df[SOURCE_COL].fillna(BENCH)
    bench = df[SOURCE_COL] == BENCH

    blank = bench & df["smoking"].isna()
    df.loc[blank, "smoking"] = df.loc[blank, "smoking_drinking"].map(BENCH_SMOKING)

    blank = bench & df["sleep_schedule"].isna() & df["bedtime"].notna()
    df.loc[blank, "sleep_schedule"] = df.loc[blank, "bedtime"].map(
        lambda t: "Early Bird" if str(t).strip() in BENCH_EARLY_BEDTIMES else "Night Owl"
    )
    for col in INT_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")  # keep 2, not 2.0
    return df[ALL_COLUMNS + [c for c in df.columns if c not in ALL_COLUMNS]]
