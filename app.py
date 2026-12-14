import pandas as pd
import streamlit as st

from matching import HABIT_LABELS, SOFT_HABITS, apply_hard_rules, breakdown, rank_matches
from schema import (
    BENCH, CLEANLINESS, NOISE_LEVELS, PET_OPTIONS, REAL, SLEEP_SCHEDULES, SMOKING, SOURCE_COL,
    WORK_SHIFTS, ensure_schema,
)

PROFILES_PATH = "profiles1.csv"
GENDERS = ["Male", "Female"]
SURVEY_NOISE = ["Quiet", "Moderate", "Social"]  # the survey's three options

st.set_page_config(page_title="Roommate Matchmaker AI", page_icon="🏠", layout="wide")


# ---------------------------------------------------------------- data helpers
@st.cache_data
def load_data():
    return ensure_schema(pd.read_csv(PROFILES_PATH))


def save_profile(profile):
    """Add one live profile to profiles1.csv. Returns False if that nickname is already saved."""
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


def show_breakdown(row, user):
    for label, mine, theirs, sim in breakdown(row, user):
        if sim is None:
            continue  # one of you did not answer this habit
        icon = "✅" if sim == 1.0 else ("🟡" if sim > 0 else "❌")
        st.markdown(f"{icon} **{label}:** you `{mine}` · them `{theirs}` · {sim * 100:.0f}% similar")


profiles_df = load_data()

# --------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🗂️ Data Source")
    source_view = st.radio("Show candidates from", ["All Profiles", "Real Students Only"])

    st.divider()
    st.header("💾 Save My Profile")
    st.caption("Use a nickname - profiles are written to profiles1.csv. Candidates are ranked right after saving.")
    with st.form("save_profile_form"):
        my_name = st.text_input("Nickname")
        my_gender = st.selectbox("Gender", GENDERS, key="my_gender")
        my_shift = st.selectbox("Work / Study Shift", WORK_SHIFTS, key="my_shift")
        my_sleep = st.selectbox("Sleep Schedule", SLEEP_SCHEDULES, key="my_sleep")
        my_clean = st.selectbox("Cleanliness", CLEANLINESS, key="my_clean")
        my_noise = st.selectbox("Noise Level", SURVEY_NOISE, key="my_noise")
        my_smoke = st.selectbox("Do you smoke?", SMOKING, key="my_smoke")
        my_pets = st.selectbox("Pets", PET_OPTIONS, key="my_pets")
        submitted = st.form_submit_button("Save & Find My Matches", type="primary")

    if submitted:
        if not my_name.strip():
            st.error("Please enter a nickname.")
        else:
            me = {
                "user_name": my_name.strip(), "gender": my_gender, "work_shift": my_shift,
                "sleep_schedule": my_sleep, "cleanliness": my_clean, "noise_preference": my_noise,
                "smoking": my_smoke, "pets": my_pets,
            }
            if save_profile(me):
                st.success("Profile saved!")
            else:
                st.info("That nickname is already saved - showing your matches.")
            st.session_state["my_profile"] = me
            profiles_df = load_data()

# Apply the data-source filter once; everything below uses `pool`.
pool = profiles_df if source_view == "All Profiles" else profiles_df[profiles_df["Source"] == REAL]

st.title("🏠 Roommate Matchmaker AI")
st.caption(
    "Ordinal encoding + Manhattan similarity, with configurable Deal-Breakers (hard rules) and priority weights. "
    "Scores are raw habit similarity; no calibration is applied."
)

if pool.empty:
    st.warning(
        "No Real Student profiles yet. Run `python merge_real_data.py` on the survey export, "
        "save your own profile in the sidebar, or switch to **All Profiles**."
    )
    st.stop()

# ------------------------------------------------- my matches (after Save My Profile)
if "my_profile" in st.session_state:
    me = st.session_state["my_profile"]
    others = pool[~((pool["user_name"] == me["user_name"]) & (pool["Source"] == REAL))]
    with st.container(border=True):
        st.subheader(f"🙋 Top matches for {me['user_name']}")
        ranked_pool = apply_hard_rules(others, me, ["work_shift", "pets"])
        if ranked_pool.empty:
            st.warning("Nobody shares your work shift without a pet conflict in this view, so all profiles are ranked on habits only.")
            ranked_pool = others
        mine = rank_matches(ranked_pool, me)
        if mine.empty:
            st.info("No other profiles to compare with yet.")
        for idx, (_, row) in enumerate(mine.head(5).iterrows(), start=1):
            badge = "🎓 " if row["Source"] == REAL else ""
            with st.expander(f"#{idx} {badge}{row['user_name']} - {row['Match_Score']:.0f}% match", expanded=idx == 1):
                show_breakdown(row, me)
    st.divider()

# ------------------------------------------------------------ control panel
with st.container():
    st.subheader("⚙️ Match Preferences & Decision Logic")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        shift = st.selectbox("Work / Study Shift", WORK_SHIFTS)
        db_shift = st.checkbox("Deal-Breaker? (Hard Rule)", value=True, key="db_shift")
        gender = st.selectbox("Gender", GENDERS)
        db_gender = st.checkbox("Same gender only (Hard Rule)", value=False, key="db_gender")
    with c2:
        sleep = st.selectbox("Sleep Schedule", SLEEP_SCHEDULES)
        w_sleep = st.slider("Sleep Schedule Priority Weight", 0, 5, 3)
        clean = st.selectbox("Cleanliness", CLEANLINESS)
        db_clean = st.checkbox("Deal-Breaker? (Hard Rule)", value=False, key="db_clean")
        w_clean = st.slider("Cleanliness Priority Weight", 0, 5, 3)
    with c3:
        noise = st.selectbox("Noise Preference", NOISE_LEVELS)
        db_noise = st.checkbox("Deal-Breaker? (Hard Rule)", value=False, key="db_noise")
        w_noise = st.slider("Noise Priority Weight", 0, 5, 3)
        smoke = st.selectbox("Do you smoke?", SMOKING)
        db_smoke = st.checkbox("Deal-Breaker? (Hard Rule)", value=False, key="db_smoke")
        w_smoke = st.slider("Smoking Priority Weight", 0, 5, 4)
    with c4:
        pets = st.selectbox("Pets", PET_OPTIONS)
        db_pets = st.checkbox("Deal-Breaker: no pet conflict", value=True, key="db_pets",
                              help="Drops anyone who owns a pet when you are Not Pet-Friendly, and the reverse.")
        w_pets = st.slider("Pets Priority Weight", 0, 5, 3)

st.divider()
user = {
    "work_shift": shift, "gender": gender, "sleep_schedule": sleep, "cleanliness": clean,
    "noise_preference": noise, "smoking": smoke, "pets": pets,
}

# ----------------------------------------------- tier 1: dynamic hard rules
rules = [r for on, r in [(db_shift, "work_shift"), (db_gender, "gender"), (db_clean, "cleanliness"),
                         (db_noise, "noise_preference"), (db_smoke, "smoking"), (db_pets, "pets")] if on]
filtered = apply_hard_rules(pool, user, rules)

m1, m2, m3 = st.columns(3)
m1.metric("Total Candidates in View", f"{len(pool)}")
m2.metric("Passed Hard Rules", f"{len(filtered)}")
m3.metric("Match Rate", f"{len(filtered) / len(pool) * 100:.1f}%")
st.divider()

# ---------------------------------------- tier 2: Manhattan-similarity ranking
if not filtered.empty:
    top = rank_matches(filtered, user, {
        "sleep_schedule": w_sleep, "cleanliness": w_clean, "noise_preference": w_noise,
        "smoking": w_smoke, "pets": w_pets,
    })

    tab1, tab2, tab3 = st.tabs(["🏆 Top Match Cards", "⚖️ Side-by-Side Compare", "📊 Full Candidate Table"])

    with tab1:
        st.subheader("Top Recommended Profiles")
        for idx, (_, row) in enumerate(top.head(5).iterrows(), start=1):
            badge = "🎓 Real Student" if row["Source"] == REAL else BENCH
            with st.expander(f"👤 #{idx} {row['user_name']} - {row['Match_Score']:.1f}% Match Score ({badge})", expanded=True):
                a, b = st.columns([1, 3])
                with a:
                    st.metric("Compatibility", f"{row['Match_Score']:.0f}%")
                    st.progress(int(row["Match_Score"]))
                with b:
                    show_breakdown(row, user)
                st.button(f"Connect with {row['user_name']}", key=f"btn_{idx}")

    with tab2:
        st.subheader("Compare Candidates Head-to-Head")
        names = st.multiselect(
            "Select candidates to compare:", options=top["user_name"].tolist(),
            default=top["user_name"].head(2).tolist(),
        )
        if names:
            cols = ["user_name", "Source", "Match_Score", "work_shift", "gender", "sleep_schedule",
                    "cleanliness", "noise_preference", "smoking", "pets"]
            st.dataframe(top[top["user_name"].isin(names)][cols], width='stretch')

    with tab3:
        st.subheader("Filterable Candidate Database")
        st.dataframe(top.drop(columns=[f"sim_{h}" for h in SOFT_HABITS]), width='stretch')
else:
    st.error("No candidates matched your active deal-breakers! Try unchecking one of the 'Deal-Breaker?' checkboxes above.")
