"""Runs the real app.py with the sample profiles, like a person clicking through it."""
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import ratings
import schema

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def app(tmp_path, monkeypatch):
    # never touch the real ratings or real students files
    monkeypatch.setattr(ratings, "RATINGS_PATH", tmp_path / "match_ratings.csv")
    monkeypatch.setattr(schema, "REAL_PROFILES_PATH", str(tmp_path / "real_students.csv"))
    st.cache_data.clear()
    return AppTest.from_file(APP, default_timeout=60).run()


def made_up_student(name, gender, **answers):
    base = {"work_shift": "Morning", "sleep_schedule": "Early Bird", "cleanliness": "Organised",
            "noise_preference": "Quiet", "smoking": "No", "pets": "Pet-Friendly"}
    return {"user_name": name, "gender": gender, "Source": schema.REAL} | base | answers


def test_start_screen_shows_profile_counts(app):
    assert not app.exception
    assert {m.label: m.value for m in app.metric}["Profiles"] == "750"


def test_search_shows_dashboard_and_top_5(app):
    app.button[0].click().run()  # Find my matches
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert "Pass your deal-breakers" in labels and "Best match" in labels
    assert len(app.get("feedback")) == 5  # one star rating per top match


def test_rating_a_match_is_saved(app):
    app.button[0].click().run()
    app.get("feedback")[0].set_value(3).run()  # 4th star = 4 out of 5
    assert not app.exception
    saved = ratings.load_ratings()
    assert saved["stars"].tolist() == [4]


def test_gender_deal_breaker_explains_empty_result(app):
    pills = next(b for b in app.get("button_group") if b.key == "deal_breakers")
    pills.set_value(["work_shift", "gender"])
    app.button[0].click().run()
    assert "no gender" in app.warning[0].value


def test_use_these_weights_moves_the_sliders(app):
    for i in range(12):  # matching on smoking went with 5 stars, everything else with nothing
        smoke = float(i % 2)
        sims = {"smoking": smoke, "cleanliness": 1.0 - smoke}
        ratings.save_rating({"user_name": f"P{i}", "Match_Score": 50} | {f"sim_{h}": sims.get(h) for h in ratings.RATED_HABITS},
                            5 if smoke else 1, f"s{i}")
    app.button[0].click().run()
    next(b for b in app.button if b.label == "Use these weights").click().run()
    assert not app.exception
    sliders = {s.key: s.value for s in app.slider}
    assert sliders["weight_smoking"] == 5 and sliders["weight_cleanliness"] == 0  # top weight 2.5 = slider 5


def test_real_students_are_matched_and_gender_works(tmp_path, monkeypatch):
    real = tmp_path / "real_students.csv"
    pd.DataFrame([made_up_student("Student-aaaa", "Male"), made_up_student("Student-bbbb", "Female"),
                  made_up_student("Student-cccc", "Female", smoking="Yes")]).to_csv(real, index=False)
    monkeypatch.setattr(ratings, "RATINGS_PATH", tmp_path / "match_ratings.csv")
    monkeypatch.setattr(schema, "REAL_PROFILES_PATH", str(real))
    st.cache_data.clear()
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert {m.label: m.value for m in app.metric}["Real students"] == "3"
    assert app.toggle[0].value  # "Only real students" starts on once real students exist
    next(b for b in app.get("button_group") if b.key == "gender").set_value("Female")
    next(b for b in app.get("button_group") if b.key == "deal_breakers").set_value(["work_shift", "gender"])
    app.button[0].click().run()
    assert not app.exception
    assert {m.label: m.value for m in app.metric}["Pass your deal-breakers"] == "2"
    names = [md.value for md in app.markdown if md.value.startswith("#### ")]
    assert names[0] == "#### 1. Student-bbbb"  # same answers, so the best match


def test_cosine_method_and_evaluation_tab(app):
    next(b for b in app.get("button_group") if b.key == "method").set_value("cosine")
    app.button[0].click().run()
    assert not app.exception
    assert any("Cosine similarity (k-NN)" in c.value for c in app.caption)
    tables = [d.value for d in app.dataframe if "NDCG@5" in d.value.columns]
    assert len(tables) == 1 and len(tables[0]) == 4


def test_gender_deal_breaker_says_sample_profiles_are_hidden(tmp_path, monkeypatch):
    real = tmp_path / "real_students.csv"
    pd.DataFrame([made_up_student("Student-aaaa", "Male")]).to_csv(real, index=False)
    monkeypatch.setattr(ratings, "RATINGS_PATH", tmp_path / "match_ratings.csv")
    monkeypatch.setattr(schema, "REAL_PROFILES_PATH", str(real))
    st.cache_data.clear()
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.toggle[0].set_value(False)  # include the sample profiles
    next(b for b in app.get("button_group") if b.key == "deal_breakers").set_value(["work_shift", "gender"])
    app.button[0].click().run()
    assert not app.exception
    assert any("750 sample profiles have no gender" in i.value for i in app.info)
    assert {m.label: m.value for m in app.metric}["Pass your deal-breakers"] == "1"


def test_ratings_tab_offers_downloads(app):
    app.button[0].click().run()
    app.get("feedback")[0].set_value(4).run()
    labels = [b.proto.label for b in app.get("download_button")]
    assert labels == ["Download ratings (CSV)", "Download saved answers (CSV)"]


def test_only_yourself_saved_gives_a_clear_message(app):
    app.text_input[0].input("Sam")
    app.checkbox[0].check()
    app.button[0].click().run()          # saves Sam, the first real student
    app.toggle[0].set_value(True)        # only real students: nobody but Sam
    app.button[0].click().run()
    assert not app.exception
    assert "no other real students" in app.warning[0].value


def test_tied_best_matches_are_all_marked_and_explained(tmp_path, monkeypatch):
    real = tmp_path / "real_students.csv"
    pd.DataFrame([made_up_student(f"Student-{i}", "Male") for i in range(3)]
                 + [made_up_student("Student-x", "Male", smoking="Yes")]).to_csv(real, index=False)
    monkeypatch.setattr(ratings, "RATINGS_PATH", tmp_path / "match_ratings.csv")
    monkeypatch.setattr(schema, "REAL_PROFILES_PATH", str(real))
    st.cache_data.clear()
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.button[0].click().run()  # default answers = the three identical students
    assert not app.exception
    assert any("3 people share your best score of 100%" in i.value for i in app.info)
    badges = [m.value for m in app.markdown if "Best match" in m.value]
    assert len(badges) == 3


def test_evaluation_tab_shows_training_and_can_apply_learned_weights(app):
    app.button[0].click().run()
    assert any("Training, validation and test" in m.value for m in app.markdown)
    next(b for b in app.button if b.label == "Try the learned weights").click().run()
    assert not app.exception
    sliders = {s.key: s.value for s in app.slider}
    assert (sliders["weight_smoking"], sliders["weight_noise_preference"]) == (5, 5)
    assert (sliders["weight_cleanliness"], sliders["weight_pets"]) == (4, 4)
