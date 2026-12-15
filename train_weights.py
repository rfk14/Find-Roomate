#!/usr/bin/env python3
"""
train_weights.py - learn habit weights from rated pairs (the training step).

pipeline.py uses this as its "learned" candidate and compares it on validation
folds with simpler weight sets before anything becomes the app's default.

    python train_weights.py

Data: train_pairs.csv, the 1,066 rated pairs (80% of training_data.csv) that
the notebook sets aside for fitting. The 267 held-out pairs in
blind_test_pairs.csv are never used here, so evaluate.py stays an honest test.

Model: the compatibility score (0-100) as a sum of habit similarities,

    score = intercept + sum over habits of  points_h x similarity_h

with similarity_h = 1 - |a_h - b_h| (the app's own encoding) and every
points_h >= 0 (non-negative least squares), so a habit can never count against
a match. points_h is how many compatibility points a perfect match on that
habit is worth. The weights are those points rescaled so the strongest habit
gets 2.5 (the top of the app's sliders), rounded to the nearest 0.5 (the
sliders' step). Only the ratios between weights matter for the ranking.

The pairs cover cleanliness, noise, smoking and pets only.
"""
import numpy as np
import pandas as pd
from scipy.optimize import nnls

import evaluate

TRAIN_PATH = "train_pairs.csv"
TOP_WEIGHT = 2.5   # the app's sliders go 0-5, i.e. weights 0-2.5
STEP = 0.5         # one slider step


def habit_similarities(pairs):
    """One row per pair, one column per habit: 1 - |a - b| (blank if either answer is missing)."""
    rows = []
    for _, row in pairs.iterrows():
        a, b = evaluate.pair_codes(row, "student1"), evaluate.pair_codes(row, "student2")
        rows.append({h: (1 - abs(a[h] - b[h])) if a[h] is not None and b[h] is not None else np.nan
                     for h in evaluate.PAIR_ENCODINGS})
    return pd.DataFrame(rows, index=pairs.index)


def fit_points(pairs):
    """Non-negative least squares: compatibility points per habit, plus the intercept."""
    sims = habit_similarities(pairs)
    keep = sims.notna().all(axis=1)
    X = np.c_[sims[keep].to_numpy(dtype=float), np.ones(int(keep.sum()))]
    y = pairs.loc[keep, "compatibility_score"].to_numpy(dtype=float)
    coef, _ = nnls(X, y)
    return dict(zip(sims.columns, coef[:-1])), float(coef[-1]), int(keep.sum())


def to_weights(points, top=TOP_WEIGHT, step=STEP):
    """Rescale so the strongest habit gets `top`, then round to the nearest `step`."""
    best = max(points.values())
    if best <= 0:
        return {h: 1.0 for h in points}
    return {h: round(top * p / best / step) * step for h, p in points.items()}


if __name__ == "__main__":
    pairs = pd.read_csv(TRAIN_PATH)
    points, intercept, n = fit_points(pairs)
    weights = to_weights(points)
    print(f"Fitted on {n} rated pairs from {TRAIN_PATH} (held-out pairs not used)\n")
    print(f"{'habit':18s} {'points':>7s} {'weight':>7s}")
    for h in points:
        print(f"{h:18s} {points[h]:7.1f} {weights[h]:7.1f}")
    print(f"{'(intercept)':18s} {intercept:7.1f}")
    print("\nRun pipeline.py to see whether these beat simpler weights on validation.")
