#!/usr/bin/env python3
"""
pipeline.py - the whole training / validation / test protocol in one command.

    python pipeline.py

Data: training_data.csv, 1,333 rated pairs of students (another dataset). The
notebook splits it once, 80/20 with a fixed seed:

  * train_pairs.csv       1,066 pairs  -> training and validation
  * blind_test_pairs.csv    267 pairs  -> final test, used once at the end

Step 1, training: learn habit weights from pairs (train_weights.py).

Step 2, validation: 5-fold cross-validation on the 1,066 training pairs. Each
fold in turn is the validation set; the weights are learned on the other four
folds only, then every candidate weight set is ranked on the validation fold
with Precision@5 and NDCG@5 (the same metrics as evaluate.py). The choice uses
the one-standard-error rule: among the candidates whose average validation
NDCG@5 is within one standard error of the best, take the simplest. A more
complex model has to win by more than the noise to be chosen. The test pairs
are not touched in this step.

Step 3, final model: learn the weights again on all 1,066 training pairs.

Step 4, test: score the chosen weights once on the 267 held-out pairs.

Candidates, simplest first:
  * equal         - every habit counts the same (nothing to fit)
  * first version - smoking 1.5, the rest 1 (from a correlation on the training pairs)
  * survey rule   - from the class survey: cleanliness 2.5, the rest 1
  * learned       - weights learned from the training pairs (non-negative least squares)

Results are printed and saved to pipeline_results.csv.
"""
import numpy as np
import pandas as pd

import evaluate
import train_weights

TRAIN_PATH = "train_pairs.csv"
TEST_PATH = "blind_test_pairs.csv"
RESULTS_PATH = "pipeline_results.csv"
FOLDS = 5
SEED = 42
FOLD_LISTS = 300  # simulated candidate lists per validation fold

FIXED_CANDIDATES = {
    "equal": {"cleanliness": 1.0, "noise_preference": 1.0, "smoking": 1.0, "pets": 1.0},
    "first version": {"cleanliness": 1.0, "noise_preference": 1.0, "smoking": 1.5, "pets": 1.0},
    "survey rule": {"cleanliness": 2.5, "noise_preference": 1.0, "smoking": 1.0, "pets": 1.0},
}


def learn(pairs):
    """Weights learned from these pairs (only the four habits the pairs have)."""
    points, _, _ = train_weights.fit_points(pairs)
    return train_weights.to_weights(points)


def fold_ids(n, folds=FOLDS, seed=SEED):
    """A fold number 0..folds-1 for each row, shuffled with a fixed seed."""
    ids = np.arange(n) % folds
    np.random.default_rng(seed).shuffle(ids)
    return ids


def score(pairs, weights, n_lists, seed):
    """Precision@5 and NDCG@5 of the weighted and cosine methods, plus the correlation r."""
    table = evaluate.evaluate_pairs(pairs, n_lists=n_lists, seed=seed, weights=weights).set_index("Method")
    scored = evaluate.score_pairs(pairs, weights)
    truth = pairs["compatibility_score"].to_numpy(dtype=float)
    out = {}
    for key in ("weighted", "cosine"):
        row = table.loc[evaluate.METHOD_NAMES[key]]
        out[f"{key} P@5"] = row["Precision@5"]
        out[f"{key} NDCG@5"] = row["NDCG@5"]
        out[f"{key} r"] = float(np.corrcoef(scored[key], truth)[0, 1])
    return out


def cross_validate(train, folds=FOLDS, n_lists=FOLD_LISTS, seed=SEED):
    """One row per (fold, candidate) with the validation scores."""
    ids = fold_ids(len(train), folds, seed)
    rows = []
    for f in range(folds):
        fit, val = train[ids != f], train[ids == f].reset_index(drop=True)
        candidates = {"learned": learn(fit)} | FIXED_CANDIDATES
        for name, weights in candidates.items():
            rows.append({"fold": f + 1, "candidate": name, "weights": weights}
                        | score(val, weights, n_lists, seed + f))
    return pd.DataFrame(rows)


SIMPLEST_FIRST = ["equal", "first version", "survey rule", "learned"]


def choose(cv, metric="weighted NDCG@5"):
    """One-standard-error rule on the weighted method (the app's default).

    Returns the chosen candidate, the best candidate and the cut-off used."""
    per = cv.groupby("candidate")[metric]
    mean, se = per.mean(), per.std() / np.sqrt(per.count())
    best = mean.idxmax()
    cutoff = mean[best] - se[best]
    close = [c for c in SIMPLEST_FIRST if c in mean.index and mean[c] >= cutoff]
    return close[0], best, cutoff


def main():
    train, test = pd.read_csv(TRAIN_PATH), pd.read_csv(TEST_PATH)
    print(f"Data: {len(train) + len(test)} rated pairs -> {len(train)} train/validation, {len(test)} test\n")

    print(f"Step 1-2: training and {FOLDS}-fold cross-validation on the {len(train)} training pairs")
    cv = cross_validate(train)
    metrics = ["weighted P@5", "weighted NDCG@5", "weighted r", "cosine P@5", "cosine NDCG@5"]
    summary = cv.groupby("candidate")[metrics].agg(["mean", "std"])
    order = cv.groupby("candidate")["weighted NDCG@5"].mean().sort_values(ascending=False).index
    print("Validation, mean (std) over the folds:")
    for name in order:
        cells = "  ".join(f"{m} {summary.loc[name, (m, 'mean')]:.3f} ({summary.loc[name, (m, 'std')]:.3f})"
                          for m in metrics)
        print(f"  {name:14s} {cells}")
    learned_by_fold = cv[cv.candidate == "learned"]["weights"].tolist()
    print("  learned weights per fold:", [dict(w) for w in learned_by_fold])
    chosen, best, cutoff = choose(cv)
    print(f"\nBest on validation: {best}. Within one standard error of it (NDCG@5 >= {cutoff:.4f}), "
          f"the simplest is: {chosen}")

    if chosen == "learned":
        final = learn(train)
        print(f"Step 3: weights learned again on all {len(train)} training pairs: {final}")
    else:
        final = FIXED_CANDIDATES[chosen]
        print(f"Step 3: final weights ({chosen}, nothing to fit): {final}")
        print(f"        for comparison, learned on all {len(train)} training pairs: {learn(train)}")

    test_scores = score(test, final, evaluate.N_LISTS, evaluate.SEED)
    print(f"\nStep 4: test on the {len(test)} held-out pairs (used once):")
    for key in ("weighted", "cosine"):
        print(f"  {key:8s} P@5 {test_scores[f'{key} P@5']:.3f}  NDCG@5 {test_scores[f'{key} NDCG@5']:.3f}  "
              f"r {test_scores[f'{key} r']:.3f}")

    rows = [{"stage": "validation (mean of folds)", "candidate": n,
             **{m: round(summary.loc[n, (m, "mean")], 4) for m in metrics}} for n in order]
    rows.append({"stage": "test", "candidate": chosen, **{m: round(test_scores[m], 4) for m in metrics}})
    pd.DataFrame(rows).to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved {RESULTS_PATH}")
    return chosen, final, test_scores


if __name__ == "__main__":
    main()
