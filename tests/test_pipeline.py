import numpy as np
import pandas as pd

import pipeline
from matching import DEFAULT_WEIGHTS


def test_folds_are_balanced_and_fixed():
    ids = pipeline.fold_ids(1066)
    assert sorted(np.bincount(ids)) == [213, 213, 213, 213, 214]
    assert (ids == pipeline.fold_ids(1066)).all()


def cv_table(means, spread=0.002):
    """Five folds per candidate around the given mean NDCG@5."""
    return pd.DataFrame([{"candidate": c, "weighted NDCG@5": m + d}
                         for c, m in means.items() for d in np.linspace(-spread, spread, 5)])


def test_simplest_candidate_wins_a_tie():
    chosen, best, _ = pipeline.choose(cv_table({"learned": 0.9560, "equal": 0.9555, "survey rule": 0.940}))
    assert best == "learned" and chosen == "equal"


def test_a_clear_winner_is_chosen_even_if_complex():
    chosen, best, _ = pipeline.choose(cv_table({"learned": 0.97, "equal": 0.95}))
    assert chosen == best == "learned"


def test_app_defaults_follow_the_pipeline():
    train = pd.read_csv(pipeline.TRAIN_PATH)
    cv = pipeline.cross_validate(train, n_lists=100)
    chosen, _, _ = pipeline.choose(cv)
    weights = pipeline.learn(train) if chosen == "learned" else pipeline.FIXED_CANDIDATES[chosen]
    defaults = {h: DEFAULT_WEIGHTS[h] for h in weights}
    # only the ratios matter for the ranking
    assert {h: w / max(weights.values()) for h, w in weights.items()} == \
           {h: w / max(defaults.values()) for h, w in defaults.items()}
