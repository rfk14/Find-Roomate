# 🏠 Roommate Matchmaker AI

Finds you a compatible roommate. It first removes anyone who breaks your deal-breakers, then scores the rest on everyday living habits.

## Quick Start

```bash
git clone https://github.com/rfk14/Find-Roomate.git
cd Find-Roomate
pip install -r requirements.txt

streamlit run app.py          # the app
jupyter lab data_demo.ipynb   # the notebook
```

## How It Works

- **Deal-breakers:** Work shift must match by default. You can also require the same gender, or make cleanliness, noise, smoking or pets must-match rules.
- **Habit scoring:** Sleep schedule, cleanliness, noise, smoking and pets each become a number from 0 to 1, and the closer two people are, the higher the score. You choose how much each habit matters. A habit one person didn't answer is left out of their score instead of guessed.
- **Pets:** the survey asks "Are you okay living with pets?" (yes or no). Same answer gets full pet points, different answer gets zero. In the sample profiles, pet owners count as pet-friendly, and "No Pets" is left out because it doesn't answer that question.
- **No black boxes:** Everything is simple enough to explain in a sentence.

The percentage in the app is this raw habit similarity. No calibration is applied in the app.

### Notebook benchmark (separate data)

`data_demo.ipynb` tests the same idea on `training_data.csv`, 1,333 rated pairs with their own four habits (cleanliness, noise, smoking, pets). On the 267 pairs held out for testing:

| Model | Average error (MAE) | Correlation (r) |
|---|---|---|
| Always guess the average | 14.41% | n/a |
| Raw habit similarity | 10.53% | 0.814 |
| Raw similarity + linear fit (`0.66 × raw + 25.40`) | 8.43% | 0.814 |

That linear fit was learned on those pairs only, so it is not used to rescale the app's scores. Smoking was the habit most linked to a good pairing in that data (r = 0.55), so it gets the highest default weight.

## Adding Real Student Data

1. Download the survey answers from Jotform (Submissions → Download → CSV) into this folder.
2. Preview: `python merge_real_data.py --input <your-file>.csv --dry-run`
3. Add them: `python merge_real_data.py --input <your-file>.csv`

The import reads shift, sleep schedule, cleanliness, noise, smoking, pets, gender, the 1-10 past-roommate score and the past-roommate habits. Rows missing a required answer are listed and skipped; the past-roommate questions may be blank.

Names are never written. Each person gets a pseudonym such as `Student-3f9a1c2e`, made from their name with a secret random key stored in `.pseudonym_salt`. That file and survey exports are git-ignored; keep the salt file if you want re-runs to recognise the same people, and never commit it. People already imported are skipped, so it's safe to re-run on a bigger export.

## Tests

```bash
pip install pytest
pytest
```

## Project Files

| File | What it does |
|---|---|
| `app.py` | The Streamlit app |
| `matching.py` | The scoring logic |
| `schema.py` | Column names and answer labels shared by the app, scoring and import |
| `merge_real_data.py` | Adds survey answers to `profiles1.csv` |
| `data_demo.ipynb` | Benchmark on `training_data.csv` and charts |
| `profiles1.csv` | Candidate profiles |
| `training_data.csv` | 1,333 rated pairs used for the notebook benchmark |
| `tests/` | pytest tests; the survey fixture uses made-up names |

## Note

The 750 baseline profiles are synthetic, and rows from real people are tagged `Real Student`. This is a university research prototype, not for real housing decisions.
