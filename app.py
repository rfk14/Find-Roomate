import pandas as pd
import streamlit as st

from matching import (
    ENCODINGS, HARD_RULES, HABIT_LABELS, SOFT_HABITS, breakdown, rank_matches,
)

PROFILES_PATH = "profiles1.csv"
REAL, BENCH = "Real Student", "Benchmark"
SHIFTS, SLEEPS = HARD_RULES["work_shift"], HARD_RULES["sleep_type"]
CLEAN_OPTS = list(ENCODINGS["cleanliness"])
NOISE_OPTS = list(ENCODINGS["noise_preference"])
PET_OPTS = ["No Pets", "Okay with Roommate's Pets", "Has Cat", "Has Dog"]

st.set_page_config(page_title="Roommate Matchmaker AI", page_icon="🏠", layout="wide")


# ---------------------------------------------------------------- data helpers
@st.cache_data
def load_data():
    df = pd.read_csv(PROFILES_PATH)
    if "Source" not in df.columns:  # older file without the tag
        df["Source"] = BENCH
    df["Source"] = df["Source"].fillna(BENCH)
    return df


def save_profile(profile):
    """Append one live profile to profiles1.csv. Returns False if it already exists."""
    cols = list(pd.read_csv(PROFILES_PATH, nrows=0).columns)
    if "Source" not in cols:  # one-off migration of an old file
        old = pd.read_csv(PROFILES_PATH)
        old["Source"] = BENCH
        old.to_csv(PROFILES_PATH, index=False)
        cols = list(old.columns)
    existing = pd.read_csv(PROFILES_PATH)
    key = ["user_name", "work_shift", "sleep_type", "cleanliness", "noise_preference", "pets"]
    row = {c: "" for c in cols} | profile | {"Source": REAL}
    if (existing[key].astype(str) == pd.Series({k: str(row[k]) for k in key})).all(axis=1).any():
        return False
    pd.DataFrame([row], columns=cols).to_csv(PROFILES_PATH, mode="a", header=False, index=False)
    load_data.clear()
    return True


def show_breakdown(row, user):
    for label, mine, theirs, sim in breakdown(row, user):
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
        my_shift = st.selectbox("Work Shift", SHIFTS, key="my_shift")
        my_sleep = st.selectbox("Sleep Type", SLEEPS, key="my_sleep")
        my_clean = st.selectbox("Cleanliness", CLEAN_OPTS, index=CLEAN_OPTS.index("Organised"), key="my_clean")
        my_noise = st.selectbox("Noise Level", NOISE_OPTS, index=NOISE_OPTS.index("Quiet"), key="my_noise")
        my_pets = st.selectbox("Pets", PET_OPTS, key="my_pets")
        submitted = st.form_submit_button("Save & Find My Matches", type="primary")

    if submitted:
        if not my_name.strip():
            st.error("Please enter a nickname.")
        else:
            me = {
                "user_name": my_name.strip(), "work_shift": my_shift, "sleep_type": my_sleep,
                "cleanliness": my_clean, "noise_preference": my_noise, "pets": my_pets,
            }
            if save_profile(me):
                st.success("Profile saved!")
            else:
                st.info("That exact profile is already saved - showing your matches.")
            st.session_state["my_profile"] = me
            profiles_df = load_data()

# Apply the data-source filter once; everything below uses `pool`.
pool = profiles_df if source_view == "All Profiles" else profiles_df[profiles_df["Source"] == REAL]

st.title("🏠 Roommate Matchmaker AI")
st.caption("Ordinal encoding + Manhattan similarity, with configurable Deal-Breakers (hard rules) and priority weights.")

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
        ranked_pool = others[(others["work_shift"] == me["work_shift"]) & (others["sleep_type"] == me["sleep_type"])]
        if ranked_pool.empty:
            st.warning("Nobody shares your work shift and sleep type in this view, so all profiles are ranked on habits only.")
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
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        shift = st.selectbox("Work Shift", SHIFTS)
        db_shift = st.checkbox("Deal-Breaker? (Hard Rule)", value=True, key="db_shift")
    with c2:
        sleep = st.selectbox("Sleep Habit", SLEEPS)
        db_sleep = st.checkbox("Deal-Breaker? (Hard Rule)", value=True, key="db_sleep")
    with c3:
        clean = st.selectbox("Cleanliness", CLEAN_OPTS, index=CLEAN_OPTS.index("Organised"))
        db_clean = st.checkbox("Deal-Breaker? (Hard Rule)", value=False, key="db_clean")
        w_clean = st.slider("Cleanliness Priority Weight", 0, 5, 3)
    with c4:
        noise = st.selectbox("Noise Preference", NOISE_OPTS, index=NOISE_OPTS.index("Quiet"))
        db_noise = st.checkbox("Deal-Breaker? (Hard Rule)", value=False, key="db_noise")
        w_noise = st.slider("Quietness Priority Weight", 0, 5, 3)
    with c5:
        pets = st.selectbox("Pets", PET_OPTS)
        db_pets = st.checkbox("Deal-Breaker? (Hard Rule)", value=False, key="db_pets")
        w_pets = st.slider("Pets Priority Weight", 0, 5, 3)

st.divider()
user = {"work_shift": shift, "sleep_type": sleep, "cleanliness": clean, "noise_preference": noise, "pets": pets}

# ----------------------------------------------- tier 1: dynamic hard rules
filtered = pool.copy()
for active, col in [(db_shift, "work_shift"), (db_sleep, "sleep_type"), (db_clean, "cleanliness"),
                    (db_noise, "noise_preference"), (db_pets, "pets")]:
    if active:
        filtered = filtered[filtered[col] == user[col]]

m1, m2, m3 = st.columns(3)
m1.metric("Total Candidates in View", f"{len(pool)}")
m2.metric("Passed Hard Rules", f"{len(filtered)}")
m3.metric("Match Rate", f"{len(filtered) / len(pool) * 100:.1f}%")
st.divider()

# ---------------------------------------- tier 2: Manhattan-similarity ranking
if not filtered.empty:
    top = rank_matches(filtered, user, {"cleanliness": w_clean, "noise_preference": w_noise, "pets": w_pets})

    tab1, tab2, tab3 = st.tabs(["🏆 Top Match Cards", "⚖️ Side-by-Side Compare", "📊 Full Candidate Table"])

    with tab1:
        st.subheader("Top Recommended Profiles")
        for idx, (_, row) in enumerate(top.head(5).iterrows(), start=1):
            badge = "🎓 Real Student" if row["Source"] == REAL else "Benchmark"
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
            cols = ["user_name", "Source", "Match_Score", "work_shift", "sleep_type", "cleanliness", "noise_preference", "pets"]
            st.dataframe(top[top["user_name"].isin(names)][cols], width='stretch')

    with tab3:
        st.subheader("Filterable Candidate Database")
        st.dataframe(top.drop(columns=[f"sim_{h}" for h in SOFT_HABITS]), width='stretch')
else:
    st.error("No candidates matched your active deal-breakers! Try unchecking one of the 'Deal-Breaker?' checkboxes above.")
