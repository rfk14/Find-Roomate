#!/usr/bin/env python3
"""
evaluate.py - which method ranks good roommates higher? Precision@5 and NDCG@5.

    python evaluate.py

Data: blind_test_pairs.csv, the 267 rated pairs held out by the notebook's
80/20 split (from training_data.csv, 1,333 pairs). Each pair has both students'
cleanliness, noise tolerance, smoking and pets answers and a compatibility
score from 0 to 100. Neither method is trained, so nothing is learned from
these pairs; using the held-out part keeps it comparable with the notebook.

The app shows a student their top 5 out of a list of candidates. The pair
data has no such lists (most students appear in only one pair), so we build
them: draw 20 random held-out pairs, score each with the method, sort, and
look at the top 5. Repeat 1,000 times (fixed seed) and average.

  * Relevant = a "good match": compatibility score of 80 or more.
  * Precision@5 = good matches in the top 5 / 5.
  * NDCG@5 = DCG@5 / ideal DCG@5, with DCG@5 = sum over rank i of
    gain_i / log2(i + 1) and gain = compatibility score / 100.
    1.0 means the top 5 are in the best possible order.
  * Ties are broken at random, so a method gets no credit for luck in order.
  * "Random order" is the baseline: what you get without any method.

If the app has collected enough star ratings, it also ranks each visitor's
rated matches with both methods (relevant = 4 or 5 stars, gain = stars / 5).
"""
import numpy as np
import pandas as pd

from matching import DEFAULT_WEIGHTS, cosine_similarity

PAIRS_PATH = "blind_test_pairs.csv"
GOOD_MATCH = 80      # compatibility score that counts as a good match
LIST_SIZE = 20       # candidates in one simulated list
N_LISTS = 1000       # simulated lists to average over
K = 5                # the app shows the top 5
SEED = 42

# The pair data's answers, as numbers from 0 to 1 (same as the notebook).
PAIR_ENCODINGS = {
    "cleanliness": ("cleanliness", {"Relaxed": 0.0, "Moderate": 1 / 3, "Clean": 2 / 3, "Very Clean": 1.0}),
    "noise_preference": ("noiseTolerance", {"Very Low": 0.0, "Low": 0.25, "Moderate": 0.5, "High": 0.75, "Very High": 1.0}),
    "smoking": ("smoking", {"No": 1.0, "Occasionally": 0.5, "Yes": 0.0}),
    "pets": ("petFriendly", {"Yes": 1.0, "No": 0.0}),
}
WEIGHTS = {h: DEFAULT_WEIGHTS[h] for h in PAIR_ENCODINGS}  # the app's default weights
METHOD_NAMES = {
    "weighted": "Weighted habit score",
    "cosine": "Cosine similarity (k-NN), scale encoding",
    "cosine_onehot": "Cosine similarity, one-hot (first version)",
    "random": "Random order (baseline)",
}


# ------------------------------------------------------------------ the two scores
def pair_codes(row, who):
    """One student's answers in a pair row, encoded 0-1. who = 'student1' or 'student2'."""
    return {habit: mapping.get(row[f"{who}_{column}"]) for habit, (column, mapping) in PAIR_ENCODINGS.items()}


def weighted_score(a, b, weights):
    """The app's main score: weighted average of 1 - |a - b| over habits both answered."""
    shared = [h for h in a if a[h] is not None and b.get(h) is not None]
    total = sum(weights[h] for h in shared)
    return sum(weights[h] * (1 - abs(a[h] - b[h])) for h in shared) / total if total else 0.0


def score_pairs(pairs, weights=WEIGHTS):
    """Add weighted and cosine columns (0-1) to a pair table."""
    out = pairs.copy()
    codes = [(pair_codes(r, "student1"), pair_codes(r, "student2")) for _, r in out.iterrows()]
    out["weighted"] = [weighted_score(a, b, weights) for a, b in codes]
    out["cosine"] = [cosine_similarity(a, b, weights) or 0.0 for a, b in codes]
    out["cosine_onehot"] = [cosine_similarity(a, b, weights, scale=False) or 0.0 for a, b in codes]
    return out


# ------------------------------------------------------------------ the two metrics
def precision_at_k(relevant_in_ranked_order, k=K):
    """Share of the top k that are relevant."""
    return float(np.mean(relevant_in_ranked_order[:k]))


def ndcg_at_k(gains_in_ranked_order, k=K):
    """DCG@k of this order divided by DCG@k of the best possible order."""
    gains = np.asarray(gains_in_ranked_order, dtype=float)
    discounts = 1 / np.log2(np.arange(2, k + 2))  # rank 1 -> 1/log2(2), rank 2 -> 1/log2(3) ...
    dcg = float(np.sum(gains[:k] * discounts[: len(gains[:k])]))
    ideal = np.sort(gains)[::-1][:k]
    idcg = float(np.sum(ideal * discounts[: len(ideal)]))
    return dcg / idcg if idcg > 0 else 0.0


def ranked(scores, rng):
    """Positions sorted best-first, with ties broken at random.

    Scores are rounded to 9 decimals first, so two scores that are equal on paper
    but differ by floating-point noise (1e-16) count as a tie."""
    return np.lexsort((rng.random(len(scores)), -np.round(np.asarray(scores, dtype=float), 9)))


# ------------------------------------------------------------------ evaluations
def evaluate_pairs(pairs=None, n_lists=N_LISTS, list_size=LIST_SIZE, k=K, seed=SEED, weights=None):
    """Average Precision@k and NDCG@k of each method over random candidate lists."""
    if pairs is None:
        pairs = pd.read_csv(PAIRS_PATH)
    scored = score_pairs(pairs, weights or WEIGHTS)
    truth = scored["compatibility_score"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    results = {m: {"p": [], "n": []} for m in METHOD_NAMES}
    for _ in range(n_lists):
        idx = rng.choice(len(scored), size=min(list_size, len(scored)), replace=False)
        for method in METHOD_NAMES:
            scores = np.zeros(len(idx)) if method == "random" else scored[method].to_numpy()[idx]
            order = idx[ranked(scores, rng)]
            results[method]["p"].append(precision_at_k(truth[order] >= GOOD_MATCH, k))
            results[method]["n"].append(ndcg_at_k(truth[order] / 100, k))
    return pd.DataFrame([
        {"Method": METHOD_NAMES[m], f"Precision@{k}": np.mean(r["p"]), f"NDCG@{k}": np.mean(r["n"])}
        for m, r in results.items()
    ])


def evaluate_ratings(ratings, weights=None, min_per_visitor=K + 1, k=K, seed=SEED):
    """Rank each visitor's rated matches with both methods. None if there is too little data.

    The scores are rebuilt from the saved per-habit similarities s (sim_<habit>,
    where s = 1 - |a - b|): weighted = weighted average of s; cosine (scale) =
    weighted average of cos(90° x (1 - s)); cosine one-hot = weighted share of s = 1.
    """
    sims = [c for c in ratings.columns if c.startswith("sim_")]
    weights = weights or {c: DEFAULT_WEIGHTS[c[4:]] for c in sims}
    groups = [g for _, g in ratings.groupby("session") if len(g) >= min_per_visitor]
    if not groups:
        return None
    rng = np.random.default_rng(seed)
    rows = {m: {"p": [], "n": []} for m in METHOD_NAMES}
    for g in groups:
        s = g[sims].apply(pd.to_numeric, errors="coerce")
        w = pd.Series({c: weights[c] for c in sims})
        known = s.notna()
        used = (known * w).sum(axis=1).replace(0, np.nan)
        method_scores = {
            "weighted": ((s.fillna(0) * w).sum(axis=1) / used).fillna(0).to_numpy(),
            "cosine": ((np.cos(np.pi / 2 * (1 - s)).fillna(0) * w).sum(axis=1) / used).fillna(0).to_numpy(),
            "cosine_onehot": (((s == 1.0) * w).sum(axis=1) / used).fillna(0).to_numpy(),
            "random": np.zeros(len(g)),
        }
        stars = g["stars"].to_numpy(dtype=float)
        for method, scores in method_scores.items():
            order = ranked(scores, rng)
            rows[method]["p"].append(precision_at_k(stars[order] >= 4, k))
            rows[method]["n"].append(ndcg_at_k(stars[order] / 5, k))
    return pd.DataFrame([
        {"Method": METHOD_NAMES[m], f"Precision@{k}": np.mean(r["p"]), f"NDCG@{k}": np.mean(r["n"]), "Visitors": len(groups)}
        for m, r in rows.items()
    ])


def main():
    table = evaluate_pairs()
    print(f"Held-out rated pairs ({PAIRS_PATH}): {N_LISTS} random lists of {LIST_SIZE}, "
          f"good match = score {GOOD_MATCH}+")
    print(table.round(3).to_string(index=False))
    table.round(4).to_csv("evaluation_results.csv", index=False)
    print("Saved evaluation_results.csv")

    from ratings import load_ratings
    by_ratings = evaluate_ratings(load_ratings())
    if by_ratings is None:
        print(f"\nStar ratings: not enough yet (each visitor needs {K + 1}+ rated matches).")
    else:
        print("\nStar ratings from the app:")
        print(by_ratings.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
