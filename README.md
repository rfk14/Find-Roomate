# 🏠 Roommate Matchmaker AI

Finds you a compatible roommate. It first removes anyone who breaks your deal-breakers, then scores the rest on everyday living habits.

## Quick Start

```bash
git clone https://github.com/rfk14/Find-Roomate.git
cd Find-Roomate
pip install -r requirements.txt

streamlit run app.py          # the app
python pipeline.py            # training, 5-fold validation and the final test, in one run
python evaluate.py            # Precision@5 and NDCG@5 for both methods on the test pairs
pytest                        # the tests
```

To open the notebook, use VS Code, or `pip install jupyterlab` and then `jupyter lab data_demo.ipynb`.

## How It Works

- **Deal-breakers:** Work shift must match by default. You can also tap gender, cleanliness, noise, smoking or pets to make them must-match, or untap work shift. Anyone with a different answer is hidden, not just scored low. The sample profiles have no gender, so the Gender deal-breaker hides all of them; the app says so when that happens.
- **Habit scoring:** Sleep schedule, cleanliness, noise, smoking and pets each become a number from 0 to 1, and the closer two people are, the higher the score. You choose how much each habit matters. A habit one person didn't answer is left out of their score instead of guessed.
- **Pets:** the survey asks "Are you okay living with pets?" (yes or no). Same answer gets full pet points, different answer gets zero. In the sample profiles, pet owners count as pet-friendly, and "No Pets" is left out because it doesn't answer that question.
- **Default weights:** every habit starts at 2 (slider 4 of 5). This was chosen by training and validation on 1,066 rated roommate pairs: weights learned from the data were no better than equal ones (see "Training, validation and test" below). You can move the sliders.
- **Ties:** with six short questions, several people can get exactly the same score. They are shown in random order (the same order for your whole visit), all of them get the "Best match" badge, and the app tells you how many share the top score. Before, ties came out in file order, which always favoured the first people who answered the survey.
- **Why this score:** each habit is worth part of 100 points (its share of the total weight). Under every match, "Why 82%?" shows how many of those points each habit earned; together they add up to the percent.
- **Rate your match:** under every match you can give 1 to 5 stars for "Would you live with them?". Ratings go to `match_ratings.csv` (git-ignored): the stars, the match's profile name and how similar the two were on each habit. The person rating is only a random visit code, never a name. After 10 ratings, the Ratings tab suggests weights: a habit counts more when matching on it goes with more stars, and one click moves the sliders there.
- **Two matching methods:** the weighted habit score above, or **cosine similarity** (k-nearest neighbours): each answer becomes a small arrow on its scale (No = 0°, Occasionally = 45°, Yes = 90°), so close answers get partial credit, and the top 5 are the closest vectors. Pick one under "Matching method".
- **Evaluation:** `python evaluate.py` compares both methods with Precision@5 and NDCG@5 on the 267 held-out rated pairs (also shown in the app's Evaluation tab). Weighted: 0.80 and 0.96, cosine (scale encoding): 0.82 and 0.96, cosine with plain one-hot (first version): 0.73 and 0.93, random order: 0.35 and 0.77. The two main methods are a tie within noise. See [METHODS.md](METHODS.md) for formulas, protocol and limitations.
- **No black boxes:** Everything is simple enough to explain in a sentence.

### The screen

The left panel holds the survey questions, deal-breakers and weights. The dashboard shows summary numbers, your top 5 matches as cards, a ranked table of everyone, the ratings so far, and the Evaluation tab: the test scores of each method plus the training, validation and test results behind the default weights, with a button to try the learned weights. The theme in `.streamlit/config.toml` follows the device's light or dark mode; people can switch in the menu (top right, Settings).

The percentage in the app is this raw habit similarity. No calibration is applied in the app.

### Saving on a hosted copy

Saved answers go to `real_students.csv` and ratings to `match_ratings.csv`, next to the app. On a free host such as Streamlit Community Cloud, those files go back to the GitHub version whenever the app restarts. The Ratings tab has two download buttons, so download both before a restart (for example after a class session) and commit or keep the files.

### Notebook (separate data)

`data_demo.ipynb` uses the app's own code (`matching.py`, `evaluate.py`). It matches one example student with both methods, shows where a percent comes from, and tests the habit score on `training_data.csv`, 1,333 rated pairs with their own four habits (cleanliness, noise, smoking, pets). It splits them 80/20 and saves the 267 held-out pairs as `blind_test_pairs.csv`, which `evaluate.py` uses. On those 267 pairs (`benchmark_results.csv`):

| Model | Average error (MAE) | Correlation (r) |
|---|---|---|
| Always guess the average | 14.41 | n/a |
| Raw habit similarity | 10.52 | 0.814 |
| Raw similarity + linear fit (`0.66 × raw + 25.35`) | 8.43 | 0.814 |

That linear fit was learned on another dataset, so it is not used to rescale the app's scores. Smoking was the habit most linked to a good pairing in that data (r = 0.56, the others 0.39 to 0.49).

## Training, validation and test

`python pipeline.py` runs the whole protocol on the 1,333 rated pairs in about two seconds and saves `pipeline_results.csv`.

| Part | Pairs | Used for |
|---|---|---|
| Training + validation | 1,066 (`train_pairs.csv`) | learning weights and choosing between weight sets |
| Test | 267 (`blind_test_pairs.csv`) | one final check, nothing is tuned on it |

1. **Training.** `train_weights.py` learns how many compatibility points a perfect match on each habit is worth: `score = base + points × similarity` per habit, with no habit allowed to count against a match (non-negative least squares). On the 1,066 pairs: smoking 19.4, noise 18.4, cleanliness 15.6, pets 14.3 points (base 24.2), which as slider weights is smoking and noise 2.5, cleanliness and pets 2.
2. **Validation.** 5-fold cross-validation: the 1,066 pairs are split into 5 parts; each part in turn is the validation set while the weights are learned on the other 4. Four weight sets are compared on every fold with Precision@5 and NDCG@5.
3. **Choice.** The one-standard-error rule: among the weight sets within one standard error of the best validation score, take the simplest. A more complex model must win by more than the noise.
4. **Test.** The chosen weights are scored once on the 267 held-out pairs.

Validation, mean of the 5 folds (weighted method):

| Weight set (cleanliness / noise / smoking / pets) | Precision@5 | NDCG@5 | Correlation (r) |
|---|---|---|---|
| **Equal (1 / 1 / 1 / 1)** | **0.812** | **0.955** | 0.807 |
| Learned (2 / 2.5 / 2.5 / 2) | 0.811 | 0.955 | 0.811 |
| First version (1 / 1 / 1.5 / 1) | 0.806 | 0.954 | 0.809 |
| Survey rule (2.5 / 1 / 1 / 1) | 0.794 | 0.948 | 0.757 |

Equal and learned weights are a tie (the folds vary by about ±0.004 in NDCG@5 and ±0.03 in Precision@5), so the rule picks **equal weights**, the simplest. The learning step was still useful: it showed that the four habits matter about the same, and it ruled out the survey rule, which is clearly worse. Every fold learned the same weights, so the training is stable.

Test on the 267 held-out pairs (equal weights): weighted score Precision@5 0.804, NDCG@5 0.955, r 0.814; cosine Precision@5 0.816, NDCG@5 0.957, r 0.838. Close to validation, so the model did not overfit.

What this does and does not show: the rated pairs come from another student dataset, not this class, and how their compatibility scores were produced is not recorded here. So these numbers show that the method works on rated data; they are not proof that it works for our students. The star ratings collected in the app are the check on our own students.

## What the survey says

The class survey had 78 rows by Dec 15, 2026. After repeat answers were removed, **75 people** are left (`real_students.csv`): 53 male and 22 female. 69 of them rated a current or recent roommate from 1 to 10 and ticked which habits that roommate had. `python survey_weights.py` rebuilds this table:

| Roommate had | Average score with it | Without it | Gain | p |
|---|---|---|---|---|
| Clean / Organised | 7.58 (31 people) | 6.13 (38) | +1.45 | **0.025** |
| Same sleep schedule | 7.20 (35) | 6.35 (34) | +0.85 | 0.19 |
| Quiet | 6.71 (28) | 6.83 (41) | -0.11 | 0.90 |
| Non-smoker | 5.52 (21) | 7.33 (48) | -1.81 | **0.011** |

p is a permutation test: how often randomly shuffling who had the habit gives a gain at least that large. Below 0.05 means it's unlikely to be chance.

How we use it:

- **Cleanliness:** the survey clearly backs it (p = 0.025). It keeps a full weight, like the other habits.
- **Sleep schedule:** the survey is the only data we have on it. It hints that a shared schedule helps but the hint could be chance (p = 0.19), so it gets the same weight as the others: counted, not boosted.
- **Smoking:** students whose roommate was a non-smoker gave *lower* scores. That goes against common sense and against the 1,066 rated pairs, and with 21 people it is more likely a quirk of this group (for example, who ends up rooming with whom) than a real effect. Rewarding smoking would make no sense, so smoking keeps a full weight.

An earlier version set the weights straight from this table (1 + gain: cleanliness 2.5, sleep 2, the rest 1). In validation it was clearly the worst weight set (above), which is why the weights now come from the pipeline.

Limits: the group is small and mostly male, the scores describe past roommates (not matches made by this app), and a difference in averages doesn't prove the habit caused it. The next check is to send people their top 3 matches and ask "Would you live with this person? 1 to 5"; the app's star ratings do that.

## Adding Real Student Data

1. Download the survey answers from Jotform (Submissions → Download → CSV) into this folder.
2. Preview: `python merge_real_data.py --input <your-file>.csv --dry-run`
3. Add them: `python merge_real_data.py --input <your-file>.csv`

Real students go to `real_students.csv`, which is in the repo so the app works straight from GitHub. It holds a code per person (like `Student-3f9a1c2e`), their answers and gender, but no names and no submission dates; `profiles1.csv` keeps only the 750 sample profiles. People who press "Save my answers" in the app are added to the same file under the nickname they typed, so check new rows before you commit it. Once real students exist, the app starts with **Only real students** switched on.

If someone answered more than once, their newest answers are kept. When the repeats differ, the import prints a note with both row numbers, so you can check whether it is one person changing their answers or two people with the same name.
For two people with the same name, add `--separate <name>` (for example `--separate asad`): each different set of answers under that name then counts as its own person.

The import reads shift, sleep schedule, cleanliness, noise, smoking, pets, gender, the 1-10 past-roommate score and the past-roommate habits. Rows missing a required answer are listed and skipped; the past-roommate questions may be blank.

Names are never written. Each person gets a pseudonym such as `Student-3f9a1c2e`, made from their name with a secret random key stored in `.pseudonym_salt`. That file and survey exports are git-ignored; keep the salt file if you want re-runs to recognise the same people, and never commit it. The codes in `real_students.csv` on GitHub were made with one particular salt file; to add a bigger export later, put that same file in the folder first, or everyone already imported is added a second time under new codes. People already imported are skipped, so it's safe to re-run on a bigger export.

## Tests

```bash
pytest
```

The tests click through the app, check both scoring methods and the evaluation, run the survey import on made-up names, and run the notebook's code.

## Project Files

| File | What it does |
|---|---|
| `app.py` | The Streamlit app |
| `matching.py` | Both scoring methods (weighted score and cosine similarity) and the points per habit |
| `evaluate.py` | Precision@5 and NDCG@5 for both methods; writes `evaluation_results.csv` |
| `METHODS.md` | How both methods and the evaluation work, with formulas and limitations |
| `ratings.py` | Saves the 1-5 star ratings and suggests weights from them |
| `.streamlit/config.toml` | The app's colors, font, and light/dark themes |
| `schema.py` | Column names and answer labels shared by the app, scoring and import |
| `merge_real_data.py` | Adds survey answers to `real_students.csv` as codes, without names |
| `pipeline.py` | Training, 5-fold validation and the final test in one run; writes `pipeline_results.csv` |
| `train_weights.py` | The training step: learns habit weights from the 1,066 training pairs |
| `survey_weights.py` | What the class survey says about each habit, with p-values |
| `real_students.csv` | The real survey answers, one code per student |
| `data_demo.ipynb` | One example match with the app's code, the benchmark on `training_data.csv`, and charts |
| `profiles1.csv` | The 750 sample profiles |
| `training_data.csv` | 1,333 rated pairs (another dataset) for the benchmark |
| `train_pairs.csv`, `blind_test_pairs.csv` | The notebook's 80/20 split of those pairs; `evaluate.py` uses the 267 held-out ones |
| `benchmark_results.csv`, `evaluation_results.csv`, `pipeline_results.csv`, `feature_correlation.png` | Saved results from the notebook and `evaluate.py` |
| `README_PEAS_section.md`, `dataCard.md` | Report sections: problem, PEAS, architecture, and the data card |
| `tests/` | pytest tests; the survey fixture uses made-up names |

## Note

The 750 baseline profiles are synthetic, and rows from real people are tagged `Real Student`. This is a university research prototype, not for real housing decisions.
