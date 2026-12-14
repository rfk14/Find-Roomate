"""
app.py - the screen people use.

1. You answer the same questions as the student survey.
2. Optional: pick your must-haves and how much each habit matters.
3. The app ranks everyone with matching.py and shows your top 5 with a short reason.
"""
import pandas as pd
import streamlit as st

from matching import DEFAULT_WEIGHTS, HABIT_LABELS, apply_hard_rules, breakdown, rank_matches
from schema import (
    CLEANLINESS, PET_OPTIONS, REAL, SLEEP_SCHEDULES, SMOKING, SOURCE_COL, WORK_SHIFTS, ensure_schema,
)

PROFILES_PATH = "profiles1.csv"
TOP_N = 5

# The survey's questions and answer options, word for word.
QUESTIONS = {
    "gender": ("Gender", ["Male", "Female"]),
    "work_shift": ("What is your typical work or study shift?", WORK_SHIFTS),
    "sleep_schedule": ("What is your sleep schedule?", SLEEP_SCHEDULES),
    "cleanliness": ("How would you describe your cleanliness level?", CLEANLINESS),
    "noise_preference": ("What is your preferred noise level at home?", ["Quiet", "Moderate", "Social"]),
    "smoking": ("Do you smoke?", SMOKING),
    "pets": ("Are you okay living with pets?", PET_OPTIONS),
}
MUST_HAVE_OPTIONS = ["work_shift", "gender", "cleanliness", "noise_preference", "smoking", "pets"]
WEIGHTED_HABITS = ["sleep_schedule", "cleanliness", "noise_preference", "smoking", "pets"]

st.set_page_config(page_title="Roommate Matchmaker", page_icon="🏠", layout="centered")


# ---------------------------------------------------------------- data helpers
@st.cache_data
def load_data():
    return ensure_schema(pd.read_csv(PROFILES_PATH))


def save_profile(profile):
    """Add one profile to profiles1.csv. Returns False if that nickname is already saved."""
    existing = ensure_schema(pd.read_csv(PROFILES_PATH))
    real = existing[existing[SOURCE_COL] == REAL]
    if (real["user_name"].astype(str) == profile["user_name"]).any():
        return False
    row = {c: pd.NA for c in existing.columns} | profile | {SOURCE_COL: REAL}
    ensure_schema(pd.concat([existing, pd.DataFrame([row]).astype(object)], ignore_index=True)).to_csv(
        PROFILES_PATH, index=False
    )
    load_data.clear()
    return True


# ------------------------------------------------------------- result helpers
def verdict(sim):
    """Turn a 0-1 similarity into a word, so meaning never depends on colour."""
    if sim is None:
        return "Not answered"
    if sim == 1.0:
        return "Same"
    return "Different" if sim == 0.0 else "Close"


def answer_rows(row, me):
    """One row per question you answered: your answer, theirs, and Same / Close / Different."""
    rows = []
    for label, mine, theirs, sim in breakdown(row, me):
        if mine is None:
            continue  # a benchmark-only habit you were not asked about
        theirs = "Not answered" if pd.isna(theirs) else theirs
        rows.append({"Question": label, "You": mine, "Them": theirs, "Match": verdict(sim)})
    return rows


def reason(rows):
    """Short reason, e.g. 'Same: work shift, smoking. Different: pets.'"""
    groups = {}
    for r in rows:
        if r["Match"] != "Not answered":
            groups.setdefault(r["Match"], []).append(r["Question"].lower())
    return " ".join(f"**{word}:** {', '.join(groups[word])}." for word in ["Same", "Close", "Different"] if word in groups)


def show_match(rank, row, me):
    kind = "Real student" if row[SOURCE_COL] == REAL else "Sample profile"
    score = row["Match_Score"]
    rows = answer_rows(row, me)
    with st.container(border=True):
        st.markdown(f"#### {rank}. {row['user_name']}")
        st.caption(kind)
        st.progress(int(round(score)), text=f"{score:.0f}% match")
        st.markdown(reason(rows))
        with st.expander("Compare answers"):
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# ------------------------------------------------------------------- the page
st.title("🏠 Roommate Matchmaker")
st.write(
    "Answer the same questions as the student survey. The app compares your answers with "
    "everyone else's and shows the people you would most likely live well with, and why."
)

with st.form("answers"):
    st.header("1. Your answers")
    me = {habit: st.radio(question, options, horizontal=True, key=habit)
          for habit, (question, options) in QUESTIONS.items()}

    st.header("2. What matters to you")
    st.caption("Optional. The defaults work well.")
    with st.expander("Must-haves: only show people with the same answer"):
        must_haves = [h for h in MUST_HAVE_OPTIONS
                      if st.checkbox(HABIT_LABELS[h], value=(h == "work_shift"), key=f"must_{h}")]
    with st.expander("How much each habit counts"):
        st.caption("0 = ignore it, 5 = very important. Smoking starts highest because it mattered most in the training data.")
        weights = {h: st.slider(HABIT_LABELS[h], 0, 5, int(DEFAULT_WEIGHTS[h] * 2), key=f"weight_{h}")
                   for h in WEIGHTED_HABITS}
    real_only = st.toggle("Only compare with real students (hide the 750 sample profiles)")

    st.divider()
    nickname = st.text_input("Nickname (optional)", help="Use a nickname, not your full name.")
    save = st.checkbox("Save my answers so other students can be matched with me")
    submitted = st.form_submit_button("Find my matches", type="primary", width="stretch")

if submitted:
    st.session_state["searched"] = True
    if save and not nickname.strip():
        st.error("To save your answers, please add a nickname.")
    elif save:
        profile = {"user_name": nickname.strip()} | me
        if save_profile(profile):
            st.success(f"Saved as {nickname.strip()}.")
        else:
            st.info("That nickname is already saved.")

if not st.session_state.get("searched"):
    st.info("Answer the questions above, then press **Find my matches**.")
    st.stop()

# ----------------------------------------------------------------- results
st.header("3. Your top matches")
pool = load_data()
if real_only:
    pool = pool[pool[SOURCE_COL] == REAL]
if nickname.strip():  # do not match you with your own saved profile
    pool = pool[~((pool["user_name"] == nickname.strip()) & (pool[SOURCE_COL] == REAL))]

if pool.empty:
    st.warning("There are no real student profiles yet. Turn off **Only compare with real students** to see sample profiles.")
    st.stop()

passed = apply_hard_rules(pool, me, must_haves)
st.write(f"**{len(passed)}** of {len(pool)} people share your must-haves.")
if passed.empty:
    st.warning("Nobody shares all your must-haves. Open **Must-haves** above, untick one, and search again.")
    st.stop()

ranked = rank_matches(passed, me, weights)
for rank, (_, row) in enumerate(ranked.head(TOP_N).iterrows(), start=1):
    show_match(rank, row, me)

with st.expander("See everyone, ranked"):
    table = ranked[["user_name", SOURCE_COL, "Match_Score", *QUESTIONS]].copy()
    table["Match_Score"] = table["Match_Score"].round().astype(int)
    table = table.rename(columns={"user_name": "Name", "Match_Score": "Match %", **HABIT_LABELS})
    st.dataframe(table, hide_index=True, width="stretch")
