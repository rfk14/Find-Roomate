# 🏠 Roommate Matchmaker AI

Finds you a compatible roommate. It first removes anyone who breaks your deal-breakers, then scores the rest on everyday living habits. A simple linear regression then adjusts those scores so the percentages reflect how well people actually get along.

## Quick Start

```bash
git clone https://github.com/rfk14/Find-Roomate.git
cd Find-Roomate
pip install -r requirements.txt

streamlit run app.py          # the app
jupyter lab data_demo.ipynb   # the notebook
```

## How It Works

- **Deal-breakers:** Work shift and sleep type must match, and you can add cleanliness, noise or pets as deal-breakers too.
- **Habit scoring:** Each habit answer becomes a number from 0 to 1. The closer two people are, the higher the score. You choose how much each habit matters.
- **Linear calibration:** Raw scores run too high or low, so we fit one straight line on 1,066 rated pairs: `0.66 × raw + 25.40`.
- **No black boxes:** Everything is simple enough to explain in a sentence.

Results on 267 pairs the model never saw:

| Model | Average error (MAE) | Correlation (r) |
|---|---|---|
| Always guess the average | 14.41% | n/a |
| Raw habit similarity | 10.53% | 0.814 |
| **With linear calibration** | **8.43%** | **0.814** |

## Adding Real Student Data

1. Download the survey answers from Jotform (Submissions → Download → CSV) and save the file as `jotform_responses.csv` in this folder.
2. Preview with `python merge_real_data.py --dry-run`.
3. Add the answers with `python merge_real_data.py`.

Duplicates are skipped, so it's safe to re-run. Names are replaced with pseudonyms unless you add `--keep-names`, and this repo is public, so only keep names if people agreed.

## Project Files

| File | What it does |
|---|---|
| `app.py` | The Streamlit app |
| `matching.py` | The scoring logic |
| `merge_real_data.py` | Adds survey answers to `profiles1.csv` |
| `data_demo.ipynb` | Calibration, benchmark and charts |
| `profiles1.csv` | Candidate profiles |
| `training_data.csv` | 1,333 rated pairs used for calibration |

## Note

The 750 baseline profiles are synthetic, and rows from real people are tagged `Real Student`. This is a university research prototype, not for real housing decisions.
