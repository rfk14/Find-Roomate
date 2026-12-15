# Methods: matching roommates as a recommender system

The app is a **content-based recommender**: it recommends people (items) to a student (the user) from the answers both gave, not from other users' behaviour. It has two ways to score a pair, and an offline evaluation that compares them as ranking methods.

## 1. Pipeline

1. **Input:** the student's answers to the survey (work shift, gender, sleep schedule, cleanliness, noise, smoking, pets).
2. **Hard filters (deal-breakers):** the student picks which answers must be the same (work shift by default; gender, cleanliness, noise, smoking and pets can be added). Candidates with a different or blank answer on a deal-breaker are removed. This is a filter, not a score. The 750 sample profiles have no gender, so a Gender deal-breaker removes all of them, and the app says so.
3. **Scoring:** every remaining candidate gets a similarity from 0 to 100 with one of the two methods below.
4. **Ranking:** candidates are sorted by score, and the top $k = 5$ are shown with the points each habit contributed.
5. **Feedback:** the student can rate each match from 1 to 5 stars. The ratings are stored in `match_ratings.csv`; after 10 ratings the app suggests weights from them (each habit's weight follows the correlation between its similarity and the stars), and the student decides whether to use them.

Scored habits: sleep schedule, cleanliness, noise, smoking and pets. Default weights $w$ come from the student survey: cleanliness 2.5, sleep schedule 2, noise, smoking and pets 1. For each habit, $w = 1 + $ how much higher past-roommate scores (1–10) were when the roommate had that habit, rounded to the nearest 0.5, with a drop counted as 0 (see the README and `survey_weights.py`). A habit that either person left blank is left out instead of guessed.

## 2. Method A: weighted habit score

Each answer is mapped to a number in $[0, 1]$ that keeps its order (ordinal encoding), e.g. smoking: No = 1, Occasionally = 0.5, Yes = 0. For two people $a$ and $b$ and the set $H$ of habits both answered:

$$\text{score}(a, b) = 100 \cdot \frac{\sum_{h \in H} w_h \,\bigl(1 - |a_h - b_h|\bigr)}{\sum_{h \in H} w_h}$$

This is one minus a weighted Manhattan distance. Close answers earn partial points: No vs Occasionally gets half the smoking points.

## 3. Method B: cosine similarity with scale encoding (k-NN)

Each answer, already a number $x \in [0, 1]$ from the ordinal encoding, becomes a short arrow at angle $90° \cdot x$:

$$\phi(x) = \bigl[\cos(\tfrac{\pi}{2} x),\ \sin(\tfrac{\pi}{2} x)\bigr]$$

So smoking No = 0°, Occasionally = 45°, Yes = 90°: close answers point in close directions. For a yes/no question (pets, sleep schedule) the two arrows are $[1, 0]$ and $[0, 1]$, which is ordinary one-hot encoding. Each arrow is multiplied by $\sqrt{w_h}$ and the arrows are joined into one vector per person, $\mathbf{u}$ and $\mathbf{v}$. Then

$$\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\lVert \mathbf{u} \rVert \, \lVert \mathbf{v} \rVert}, \qquad \text{score} = 100 \cdot \cos(\mathbf{u}, \mathbf{v})$$

The top 5 by cosine are the student's **k nearest neighbours** ($k = 5$).

Each arrow has length $\sqrt{w_h}$, and the dot product of two arrows is $w_h \cos\bigl(\tfrac{\pi}{2}|a_h - b_h|\bigr)$, so

$$\cos(\mathbf{u}, \mathbf{v}) = \frac{\sum_{h \in H} w_h \cos\bigl(\tfrac{\pi}{2}\,|a_h - b_h|\bigr)}{\sum_{h \in H} w_h}$$

Per habit: the same answer earns 1, one step apart on a 3-point scale earns $\cos 45° = 0.71$, opposite ends earn 0. Method A gives 1, 0.5 and 0 for the same cases, so the cosine is more generous to near misses.

**First version: plain one-hot.** Before this, each answer was a one-hot block (smoking No / Occasionally / Yes = $[1,0,0]$, $[0,1,0]$, $[0,0,1]$). Then the cosine is the weighted share of identical answers, $\sum_h w_h [a_h = b_h] / \sum_h w_h$, and "Occasionally" is as far from "No" as "Yes" is. That version scored lower (below), which is why the scale encoding replaced it. `cosine_similarity(..., scale=False)` still computes it.

## 4. Evaluation

**Data.** `blind_test_pairs.csv`: the 267 pairs held out by the notebook's 80/20 split of `training_data.csv` (1,333 rated pairs of students with their cleanliness, noise tolerance, smoking and pets answers and a compatibility score from 0 to 100). These are not the class survey students: the survey has no ratings of pairs yet. Neither method is trained on the pairs, so this is a check of the scoring rules themselves.

**Protocol.** The app shows the top 5 of a candidate list. Most students appear in only one pair, so the lists are simulated: draw 20 held-out pairs at random, score them, rank them, and measure the top 5. This is repeated for 1,000 lists (seed 42) and averaged. Ties are broken at random. A random order is the baseline.

**Metrics.** A pair is relevant (a "good match") if its compatibility score is 80 or more (34% of held-out pairs).

$$\text{Precision@}k = \frac{\#\{\text{good matches in the top } k\}}{k}$$

$$\text{DCG@}k = \sum_{i=1}^{k} \frac{g_i}{\log_2(i+1)}, \qquad \text{NDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k}$$

with gain $g_i$ = compatibility score / 100 of the pair at rank $i$, and IDCG@$k$ the DCG of the best possible order. Precision@5 asks "how many of the 5 are good"; NDCG@5 also rewards putting the best ones first (1.0 = perfect order).

**Results** (`python evaluate.py`, also in the app's Evaluation tab and `evaluation_results.csv`):

| Method | Precision@5 | NDCG@5 |
|---|---|---|
| Weighted habit score | 0.768 | 0.947 |
| Cosine similarity, scale encoding | 0.801 | 0.954 |
| Cosine similarity, one-hot (first version) | 0.678 | 0.919 |
| Random order (baseline) | 0.348 | 0.769 |

All methods rank far better than chance. One-hot cosine is clearly behind, because it gives no credit for close answers on ordered scales. With the scale encoding, cosine is ahead of the weighted score on both metrics, and its correlation with the true compatibility score is higher too (0.78 vs 0.75 for weighted, 0.58 for one-hot).

The lead is small but holds up. A paired bootstrap (200 resamples of the 267 pairs, 200 lists each) puts the difference, scaled cosine minus weighted, between +0.002 and +0.014 for NDCG@5 and between +0.005 and +0.072 for Precision@5 (95% intervals); neither includes 0. With the earlier weights (smoking 1.5, the rest 1) the two methods were tied. The weights now follow the class survey (cleanliness 2.5), while this pair data comes from another population where smoking mattered most, so it favours a method that leans less on the weights. The app keeps the weighted score as the default because its points are easier to explain (1 minus the distance) and offers the cosine as a switch.

**Star ratings.** Once the app has collected ratings, `evaluate.py` also ranks each visitor's rated matches with both methods (relevant = 4 or 5 stars, gain = stars / 5). It needs at least 6 rated matches per visitor.

## 5. Assumptions and limitations

- **Different population.** The rated pairs come from another dataset (other universities, four habits, more answer levels). The class survey (75 students) has no pair ratings, so the results show how the methods behave, not how they do on this class.
- **Simulated candidate lists.** Real users rank many candidates; the evaluation builds lists from independent pairs, which is an approximation.
- **Threshold choice.** "Good match = 80+" is a choice. Other thresholds move Precision@5 but not NDCG@5, which uses the scores directly.
- **Simple weights.** The default weights come from a simple rule on the class survey (1 + how much higher past-roommate scores were with each habit), not from training. Those scores describe past roommates, not matches made by the app. After 10 star ratings the app suggests weights (one correlation per habit), but the student decides whether to use them. A properly trained model (e.g. regression on many ratings) is future work.
- **Small sample.** 267 test pairs and 75 survey students: differences of a few points may not hold on new data.
- **Files on a hosted copy.** Saved answers and ratings are plain CSV files next to the app. A free host resets them on restart, so they are downloaded from the Ratings tab; there is no database or login.
- **Self-reported answers.** People describe their own habits, which may not match how they live.
- **Symmetry.** Both scores are symmetric: A's match with B is B's match with A. Real compatibility may not be.
