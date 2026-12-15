# 🏠 Roommate Matchmaker AI

Finds you a compatible roommate. It first removes anyone who breaks your deal-breakers, then scores the rest on everyday living habits.

## Quick Start

```bash
git clone https://github.com/rfk14/Find-Roomate.git
cd Find-Roomate
pip install -r requirements.txt

streamlit run app.py          # the app
python evaluate.py            # Precision@5 and NDCG@5 for both methods
pytest                        # the tests
```

To open the notebook, use VS Code, or `pip install jupyterlab` and then `jupyter lab data_demo.ipynb`.

## How It Works

- **Deal-breakers:** Work shift must match by default. You can also tap gender, cleanliness, noise, smoking or pets to make them must-match, or untap work shift. Anyone with a different answer is hidden, not just scored low. The sample profiles have no gender, so the Gender deal-breaker hides all of them; the app says so when that happens.
- **Habit scoring:** Sleep schedule, cleanliness, noise, smoking and pets each become a number from 0 to 1, and the closer two people are, the higher the score. You choose how much each habit matters. A habit one person didn't answer is left out of their score instead of guessed.
- **Pets:** the survey asks "Are you okay living with pets?" (yes or no). Same answer gets full pet points, different answer gets zero. In the sample profiles, pet owners count as pet-friendly, and "No Pets" is left out because it doesn't answer that question.
- **Default weights:** set from the class survey (see "What the survey says" below). Cleanliness counts most (2.5), then sleep schedule (2), then noise, smoking and pets (1 each). You can move the sliders.
- **Why this score:** each habit is worth part of 100 points (its share of the total weight). Under every match, "Why 82%?" shows how many of those points each habit earned; together they add up to the percent.
- **Rate your match:** under every match you can give 1 to 5 stars for "Would you live with them?". Ratings go to `match_ratings.csv` (git-ignored): the stars, the match's profile name and how similar the two were on each habit. The person rating is only a random visit code, never a name. After 10 ratings, the Ratings tab suggests weights: a habit counts more when matching on it goes with more stars, and one click moves the sliders there.
- **Two matching methods:** the weighted habit score above, or **cosine similarity** (k-nearest neighbours): each answer becomes a small arrow on its scale (No = 0°, Occasionally = 45°, Yes = 90°), so close answers get partial credit, and the top 5 are the closest vectors. Pick one under "Matching method".
- **Evaluation:** `python evaluate.py` compares both methods with Precision@5 and NDCG@5 on the 267 held-out rated pairs (also shown in the app's Evaluation tab). Weighted: 0.77 and 0.95, cosine (scale encoding): 0.80 and 0.95, cosine with plain one-hot (first version): 0.68 and 0.92, random order: 0.35 and 0.77. With the survey weights the cosine is slightly but clearly ahead on this pair data, which comes from another population. See [METHODS.md](METHODS.md) for formulas, protocol and limitations.
- **No black boxes:** Everything is simple enough to explain in a sentence.

### The screen

The left panel holds the survey questions, deal-breakers and weights. The dashboard shows summary numbers, your top 5 matches as cards, a ranked table of everyone, and the ratings so far. The theme in `.streamlit/config.toml` follows the device's light or dark mode; people can switch in the menu (top right, Settings).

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

That linear fit was learned on another dataset, so it is not used to rescale the app's scores. Smoking was the habit most linked to a good pairing in that data (r = 0.56, the others 0.39 to 0.49), but the app's default weights come from the class survey below, because that is the app's real population.

## What the survey says

The class survey had 78 rows by Dec 15, 2026. After repeat answers were removed, **75 people** are left (`real_students.csv`): 53 male and 22 female. 69 of them rated a current or recent roommate from 1 to 10 and ticked which habits that roommate had.

| Roommate had | Average score with it | Without it | Gain | Weight |
|---|---|---|---|---|
| Clean / Organised | 7.58 (31 people) | 6.13 (38) | +1.45 | **2.5** |
| Same sleep schedule | 7.20 (35) | 6.35 (34) | +0.85 | **2** |
| Quiet | 6.71 (28) | 6.83 (41) | -0.11 | 1 |
| Non-smoker | 5.52 (21) | 7.33 (48) | -1.81 | 1 |

The rule: **weight = 1 + gain, rounded to the nearest 0.5**, and a gain below zero counts as zero. Pets wasn't asked about, so it stays at 1. Run `python survey_weights.py` to rebuild this table from `real_students.csv`.

Smoking used to have the highest weight (1.5), taken from the pair data above. In the class survey, people whose roommate was a non-smoker gave lower scores, which we can't explain with this little data, and it would make no sense to reward smoking. So smoking keeps the base weight of 1.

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
| `survey_weights.py` | Works out the default weights from the survey answers |
| `real_students.csv` | The real survey answers, one code per student |
| `data_demo.ipynb` | One example match with the app's code, the benchmark on `training_data.csv`, and charts |
| `profiles1.csv` | The 750 sample profiles |
| `training_data.csv` | 1,333 rated pairs (another dataset) for the benchmark |
| `train_pairs.csv`, `blind_test_pairs.csv` | The notebook's 80/20 split of those pairs; `evaluate.py` uses the 267 held-out ones |
| `benchmark_results.csv`, `evaluation_results.csv`, `feature_correlation.png` | Saved results from the notebook and `evaluate.py` |
| `README_PEAS_section.md`, `dataCard.md` | Report sections: problem, PEAS, architecture, and the data card |
| `tests/` | pytest tests; the survey fixture uses made-up names |

## Note

The 750 baseline profiles are synthetic, and rows from real people are tagged `Real Student`. This is a university research prototype, not for real housing decisions.
