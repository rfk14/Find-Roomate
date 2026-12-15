"""
app.py - the screen people use.

Left panel: you answer the same questions as the student survey, pick your
deal-breakers and how much each habit counts, then press Find my matches.

Dashboard (right):
1. Summary numbers: how many people were compared and passed your deal-breakers.
2. Your top 5 matches. Each shows its percent, what is the same or different,
   the points each question gave ("Why 82%?"), and 1-5 stars to rate the match.
3. A table of everyone, ranked, and what the ratings so far suggest, with
   buttons to download the ratings and saved answers.
4. Evaluation: how well each matching method (weighted score or cosine
   similarity) ranks good roommates first, measured on rated pairs, and the
   training / validation / test results behind the default weights.
"""
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

import evaluate
from matching import (
    DEAL_BREAKER_OPTIONS, DEFAULT_DEAL_BREAKERS, DEFAULT_WEIGHTS, HABIT_LABELS, METHODS, apply_hard_rules, breakdown,
    rank, score_parts, tied_at_top,
)
import pipeline
from ratings import MIN_RATINGS, RATED_HABITS, RATINGS_PATH, load_ratings, save_rating, suggest_weights
import schema
from schema import (
    BENCH, CLEANLINESS, PET_OPTIONS, REAL, SLEEP_SCHEDULES, SMOKING, SOURCE_COL, WORK_SHIFTS, ensure_schema,
)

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
WEIGHTED_HABITS = ["sleep_schedule", "cleanliness", "noise_preference", "smoking", "pets"]

st.set_page_config(page_title="Roommate Matchmaker", page_icon="🏠", layout="wide")


# ---------------------------------------------------------------- data helpers
def read_real_students():
    """Real students (codes, no names). Empty if nobody has been imported or saved yet."""
    return schema.read_profiles(schema.REAL_PROFILES_PATH)


@st.cache_data
def load_data(real_file_version):
    """Sample profiles + real students. real_file_version reloads the data when that file changes."""
    return schema.load_profiles()


def real_file_version():
    path = Path(schema.REAL_PROFILES_PATH)
    return str(path), (path.stat().st_mtime if path.exists() else 0)


def save_profile(profile):
    """Add one profile to the real students file. Returns False if that nickname is already saved."""
    real = read_real_students()
    if (real["user_name"].astype(str) == profile["user_name"]).any():
        return False
    row = {c: pd.NA for c in real.columns} | profile | {SOURCE_COL: REAL}
    ensure_schema(pd.concat([real, pd.DataFrame([row]).astype(object)], ignore_index=True)).to_csv(
        schema.REAL_PROFILES_PATH, index=False
    )
    return True


def session_code():
    """A random code for this visit, so re-rating a match replaces the old rating. Not a name."""
    if "session" not in st.session_state:
        st.session_state["session"] = uuid.uuid4().hex[:8]
    return st.session_state["session"]


def on_rate(key, match):
    """Runs when someone clicks the stars under a match."""
    choice = st.session_state.get(key)  # 0-4, or None when the stars are cleared
    if choice is not None:
        save_rating(match, choice + 1, session_code())
        st.session_state["just_rated"] = match["user_name"]


def use_suggested_weights(suggested):
    """Move the sliders to the weights the ratings suggest (sliders go 0-5, weights 0-2.5)."""
    for habit, weight in suggested.items():
        st.session_state[f"weight_{habit}"] = max(0, min(5, round(weight * 2)))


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


def show_match(position, row, me, weights, method, is_best):
    score = row["Match_Score"]
    rows = answer_rows(row, me)
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"#### {position}. {row['user_name']}")
            if is_best:
                st.badge("Best match", icon=":material/star:", color="green")
            if row[SOURCE_COL] == REAL:
                st.badge("Real student", icon=":material/school:", color="blue")
            else:
                st.badge("Sample profile", color="gray")
        st.progress(score / 100, text=f"**{score:.0f}% match**")
        st.markdown(reason(rows))

        with st.expander(f"Why {score:.0f}%?"):
            if method == "cosine":
                st.caption("Cosine similarity: each habit is worth part of 100 points. Same answer = all, one step apart = 71%, opposite = none.")
            else:
                st.caption("Each habit is worth part of 100 points. Same answer = all its points, close = some, different = none.")
            for label, earned, possible in score_parts(row, weights, method):
                st.progress(earned / possible, text=f"{label}: {earned:.0f} of {possible:.0f} points")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        st.caption("Would you live with them?")
        key = f"stars_{row.name}"  # row.name = the profile's row number, unique even if names repeat
        match = {"user_name": row["user_name"], "Match_Score": score} | {
            f"sim_{h}": row.get(f"sim_{h}") for h in RATED_HABITS
        }
        st.feedback("stars", key=key, on_change=on_rate, args=(key, match))


def show_downloads(ratings):
    """Ratings and saved answers live in two files next to the app. Let the owner keep a copy."""
    st.markdown("#### Keep a copy")
    st.caption(
        "Ratings and saved answers are stored in files next to the app. On a free hosted copy "
        "(for example Streamlit Community Cloud) those files go back to the GitHub version when the "
        "app restarts, so download them first."
    )
    real_path = Path(schema.REAL_PROFILES_PATH)
    with st.container(horizontal=True):
        st.download_button(
            "Download ratings (CSV)", ratings.to_csv(index=False), file_name=Path(RATINGS_PATH).name,
            mime="text/csv", icon=":material/download:", disabled=ratings.empty,
        )
        st.download_button(
            "Download saved answers (CSV)", real_path.read_bytes() if real_path.exists() else b"",
            file_name=real_path.name, mime="text/csv", icon=":material/download:", disabled=not real_path.exists(),
        )


def show_ratings_tab(weights):
    ratings = load_ratings()
    left, right = st.columns(2)
    left.metric("Ratings so far", len(ratings), border=True)
    right.metric("Average stars", f"{ratings['stars'].mean():.1f} ★" if len(ratings) else "–", border=True)

    suggested = suggest_weights(ratings)
    if suggested is None:
        st.info(
            f"After {MIN_RATINGS} ratings, this shows which habits matter most to students: "
            "a habit counts more when matching on it goes with more stars."
        )
    else:
        table = pd.DataFrame({
            "Habit": [HABIT_LABELS[h] for h in suggested],
            "Your slider (0-5)": [weights[h] for h in suggested],
            "Suggested by ratings (0-5)": [max(0, min(5, round(w * 2))) for w in suggested.values()],
        })
        st.dataframe(table, hide_index=True, width="stretch")
        st.button("Use these weights", on_click=use_suggested_weights, args=(suggested,), type="primary")
    show_downloads(ratings)


everyone = load_data(real_file_version())
has_real = bool((everyone[SOURCE_COL] == REAL).any())

@st.cache_data
def pair_evaluation():
    return evaluate.evaluate_pairs()


@st.cache_data
def training_results():
    """The weights learned from the training pairs and the saved pipeline.py results."""
    learned = pipeline.learn(pd.read_csv(pipeline.TRAIN_PATH))
    results = pd.read_csv(pipeline.RESULTS_PATH)
    return learned, results


def show_training_section():
    st.markdown("#### Training, validation and test")
    learned, results = training_results()
    table = results.rename(columns={"stage": "Stage", "candidate": "Weights"})[
        ["Stage", "Weights", "weighted P@5", "weighted NDCG@5", "weighted r"]
    ]
    st.dataframe(table.round(3), hide_index=True, width="stretch")
    learned_text = ", ".join(f"{HABIT_LABELS[h].lower()} {w * 2:.0f}" for h, w in learned.items())
    st.write(
        f"Training (non-negative least squares on 1,066 pairs) learned these slider weights: {learned_text}. "
        "5-fold validation scored them against equal weights and two hand-made sets. Learned and equal weights "
        "are a tie (within one standard error), so the simpler equal weights are the default; the survey-only "
        "rule is clearly worse. The test row is the chosen weights on the 267 held-out pairs, used once."
    )
    st.button("Try the learned weights", on_click=use_suggested_weights, args=(learned,),
              help="Moves the sliders under 'How much each habit counts' to the learned weights.")
    st.caption(
        "The rated pairs come from another student roommate dataset, not this class, so these numbers show the "
        "method works on rated data; they are not proof for our students. The star ratings collected in this app "
        "are the way to check it on our own students (Ratings tab)."
    )


def show_evaluation_tab():
    st.markdown("#### Which method ranks good roommates first?")
    st.write(
        f"Tested on {evaluate.N_LISTS:,} random lists of {evaluate.LIST_SIZE} candidates drawn from 267 held-out "
        f"rated pairs. A good match is a pair rated {evaluate.GOOD_MATCH} or more out of 100."
    )
    table = pair_evaluation()
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "Precision@5": st.column_config.ProgressColumn("Precision@5", min_value=0, max_value=1, format="%.2f",
                                                          help="Share of the top 5 that are good matches."),
            "NDCG@5": st.column_config.ProgressColumn("NDCG@5", min_value=0, max_value=1, format="%.2f",
                                                     help="1.0 = the top 5 are in the best possible order."),
        },
    )
    st.caption("Higher is better. With 267 test pairs, differences of about 0.01 are within noise, so the "
               "weighted score and the scaled cosine are a tie here. Run `python evaluate.py` for the same numbers; "
               "method details are in METHODS.md.")
    by_ratings = evaluate.evaluate_ratings(load_ratings())
    if by_ratings is not None:
        st.markdown("#### On your students' star ratings")
        st.dataframe(by_ratings.round(3), hide_index=True, width="stretch")
    show_training_section()


# ------------------------------------------------------------- left panel
with st.sidebar:
    st.title("🏠 Roommate Matchmaker")
    st.caption("Answer like you did in the student survey.")
    with st.form("answers", border=False):
        me = {
            habit: st.segmented_control(question, options, default=options[0], required=True, key=habit, width="stretch")
            for habit, (question, options) in QUESTIONS.items()
        }

        st.divider()
        method = st.segmented_control(
            "Matching method", list(METHODS), default="weighted", required=True, key="method",
            format_func=METHODS.get, width="stretch",
            help="Weighted: 1 minus the distance between answers. Cosine: each answer becomes an arrow on a scale "
                 "and the score is the cosine of the angle between the two people's vectors (k nearest neighbours).",
        )
        deal_breakers = st.pills(
            "Deal-breakers",
            DEAL_BREAKER_OPTIONS,
            selection_mode="multi",
            default=DEFAULT_DEAL_BREAKERS,
            format_func=HABIT_LABELS.get,
            key="deal_breakers",
            help="People with a different answer on these are hidden, not just scored lower.",
        )
        with st.expander("How much each habit counts"):
            st.caption("0 = ignore it, 5 = very important. Every habit starts at 4: training and validation on "
                       "1,066 rated roommate pairs found no gain from weighting them differently. See the Evaluation tab.")
            weights = {h: st.slider(HABIT_LABELS[h], 0, 5, int(DEFAULT_WEIGHTS[h] * 2), key=f"weight_{h}")
                       for h in WEIGHTED_HABITS}
        real_only = st.toggle("Only real students", value=has_real, help="On: match only with students who took the survey. Off: include the 750 sample profiles.")

        st.divider()
        nickname = st.text_input("Nickname (optional)", help="Use a nickname, not your full name.")
        save = st.checkbox("Save my answers so others can match with me")
        submitted = st.form_submit_button("Find my matches", type="primary", width="stretch", icon=":material/search:")

if submitted:
    st.session_state["searched"] = True
    if save and not nickname.strip():
        st.sidebar.error("To save your answers, please add a nickname.")
    elif save:
        if save_profile({"user_name": nickname.strip()} | me):
            st.sidebar.success(f"Saved as {nickname.strip()}.")
        else:
            st.sidebar.info("That nickname is already saved.")

if rated := st.session_state.pop("just_rated", None):
    st.toast(f"Thanks! Your rating for {rated} is saved.", icon="⭐")

# --------------------------------------------------------------- dashboard

if not st.session_state.get("searched"):
    st.title("Find a roommate you'd live well with")
    st.write("The app compares your everyday habits with other students and shows who fits you best, and why.")
    steps = st.columns(3)
    for col, (icon, title, text) in zip(steps, [
        (":material/edit_note:", "1. Answer", "Seven quick questions on the left (on a phone, tap the arrow at the top left)."),
        (":material/block:", "2. Pick deal-breakers", "Anyone who clashes on these is hidden."),
        (":material/star:", "3. See and rate", "Your top 5, the points behind each percent, and 1 to 5 stars."),
    ]):
        with col.container(border=True, height="stretch"):
            st.markdown(f"#### {icon} {title}")
            st.write(text)
    real_count = int((everyone[SOURCE_COL] == REAL).sum())
    stats = st.columns(3)
    stats[0].metric("Profiles", len(everyone), border=True)
    stats[1].metric("Real students", real_count, border=True)
    stats[2].metric("Sample profiles", len(everyone) - real_count, border=True)
    st.stop()

pool = everyone
if real_only:
    pool = pool[pool[SOURCE_COL] == REAL]
if nickname.strip():  # do not match you with your own saved profile
    pool = pool[~((pool["user_name"] == nickname.strip()) & (pool[SOURCE_COL] == REAL))]

st.title("Your matches")
st.caption(f"Method: {METHODS[method]}"
           + (" · Deal-breakers: " + ", ".join(HABIT_LABELS[d] for d in deal_breakers) if deal_breakers else ""))

if pool.empty:
    st.warning("There are no other real students to match with yet. Turn off **Only real students** to see sample profiles.")
    st.stop()

passed = apply_hard_rules(pool, me, deal_breakers)
# The sample profiles have no gender, so a Gender deal-breaker hides every one of them. Say so.
no_gender = int((pool["gender"].isna() & (pool[SOURCE_COL] == BENCH)).sum()) if "gender" in deal_breakers else 0
gender_note = f"The {no_gender} sample profiles have no gender, so the Gender deal-breaker hides them." if no_gender else ""
if passed.empty:
    st.warning(f"Nobody passes all your deal-breakers. {gender_note} Remove one on the left and search again.")
    st.stop()
if gender_note:
    st.info(gender_note, icon=":material/info:")

# Same seed for the whole visit, so the order of tied people does not jump around between clicks.
ranked = rank(passed, me, weights, method, tie_seed=int(session_code(), 16))
top = ranked.head(TOP_N)
n_best = tied_at_top(ranked)

kpis = st.columns(4)
kpis[0].metric("People compared", len(pool), border=True)
kpis[1].metric("Pass your deal-breakers", len(passed), border=True)
kpis[2].metric("Best match", f"{top['Match_Score'].iloc[0]:.0f}%", border=True)
kpis[3].metric(f"Top {len(top)} average", f"{top['Match_Score'].mean():.0f}%", border=True)

if n_best > 1:
    st.info(
        f"{n_best} people share your best score of {top['Match_Score'].iloc[0]:.0f}%. Their answers fit yours "
        "equally well, so the app cannot rank them: they are shown in random order. See them all in **Everyone**.",
        icon=":material/info:",
    )

tab_top, tab_all, tab_ratings, tab_eval = st.tabs([
    ":material/favorite: Top matches", ":material/table: Everyone", ":material/insights: Ratings",
    ":material/science: Evaluation",
])
with tab_top:
    cards = st.columns(2)
    for position, (_, row) in enumerate(top.iterrows(), start=1):
        with cards[(position - 1) % 2]:
            show_match(position, row, me, weights, method, is_best=position <= n_best)

with tab_all:
    table = ranked[["user_name", SOURCE_COL, "Match_Score", *QUESTIONS]].copy()
    table = table.rename(columns={"user_name": "Name", "Match_Score": "Match", **HABIT_LABELS})
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={"Match": st.column_config.ProgressColumn("Match", min_value=0, max_value=100, format="%.0f%%")},
    )

with tab_ratings:
    show_ratings_tab(weights)

with tab_eval:
    show_evaluation_tab()

st.caption("Research prototype. The 750 sample profiles are made up; real students are marked as such.")
