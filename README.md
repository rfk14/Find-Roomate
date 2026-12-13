# 🏠 Roommate Matchmaker AI

A small, fully explainable roommate-matching engine: strict **hard-rule filtering** first, then a
**soft habit similarity score** that is calibrated against real compatibility ratings.
No black-box models - just ordinal encoding, Manhattan similarity and a straight-line (OLS) fit.

---

## 🚀 Setup

```bash
git clone https://github.com/rfk14/Find-Roomate.git
cd Find-Roomate
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # tested on Python 3.12 (3.11+ required)

streamlit run app.py          # the interactive app
jupyter lab data_demo.ipynb   # the notebook (or open it in VS Code)
```

| File | Purpose |
|---|---|
| `app.py` | Streamlit app: deal-breakers, priority weights, live "Save My Profile" |
| `matching.py` | The whole algorithm in one small file (encoding, similarity, ranking) |
| `merge_real_data.py` | Turns the Jotform export into rows of `profiles1.csv` |
| `data_demo.ipynb` | Calibration, 3-row benchmark, feature chart, real-world check |
| `profiles1.csv` | Candidate pool (`Source` = `Benchmark` or `Real Student`) |
| `training_data.csv`, `train_pairs.csv`, `blind_test_pairs.csv` | 1,333 rated pairs and the 80/20 split |
| `real_pairs_template.csv` | Header for your own real rated pairs (`real_pairs.csv`) |
| `benchmark_results.csv` | Latest results written by the notebook |

---

## 🧑‍🎓 Adding real student data

1. Collect answers with the survey form (shift, sleep, tidiness, noise, pets, optional nickname).
2. In Jotform open **Submissions → Download → CSV** and save it as `jotform_responses.csv` in this folder.
3. Run:

```bash
python merge_real_data.py --dry-run    # preview: rejected rows, duplicates, how many are new
python merge_real_data.py              # append to profiles1.csv
```

The script finds the survey columns by keyword, converts answers to the labels below, tags rows
`Source = "Real Student"` and skips duplicates, so it is safe to re-run. Rows with an unrecognised
answer are listed and skipped. Names are replaced by pseudonyms (`Student-ab12cd`) unless you pass
`--keep-names`. The columns the survey does not ask (profession, bedtime, ...) stay blank.

**Privacy:** `profiles1.csv` is committed to a public repo. Only keep real names if people agreed to it.
`jotform_responses.csv` and `real_pairs.csv` are git-ignored.

### Real rated pairs (optional, for the Real-World MAE)

Copy `real_pairs_template.csv` to `real_pairs.csv` and add one row per pair of roommates who rated how well they
get along (0-100). Columns: `student{1,2}_name`, `student{1,2}_cleanliness`, `student{1,2}_noise_preference`,
`student{1,2}_pets` (same labels as below) and `compatibility_score`. The last notebook cell scores them with the
calibration fitted on the training pairs and logs the result.

---

## 📋 Dataset schema (`profiles1.csv`, 750 benchmark rows + real students)

| Column | Values | Used by the algorithm |
|---|---|---|
| `user_name` | text / pseudonym | label only |
| `work_shift` | Morning, Evening, Night | **hard rule** |
| `sleep_type` | Light Sleeper, Heavy Sleeper | **hard rule** |
| `cleanliness` | Messy, Both, Organised | soft score |
| `noise_preference` | Noisy, Quiet | soft score |
| `pets` | No Pets, Okay with Roommate's Pets, Has Cat, Has Dog | soft score |
| `Source` | Benchmark, Real Student | data-source filter |
| `profession`, `personality`, `bedtime`, `wake_time`, `social_energy_rating`, `room_type_preference`, `privacy_importance`, `smoking_drinking`, `dietary_restrictions` | see `dataCard.md` | not used (blank for real students) |

---

## 🧠 How it works (plain English)

1. **Hard rules (Tier 1).** Anyone whose work shift or sleep type differs from yours is removed, if you switch those
   deal-breakers on. In the app you can make cleanliness, noise and pets deal-breakers too.
2. **Ordinal encoding.** Each habit answer becomes a number from 0 to 1, e.g. Messy = 0, Both = 0.5, Organised = 1.
3. **Manhattan similarity (Tier 2).** For each habit, similarity = `1 - |your value - their value|`. The match
   score is the weighted average of these similarities, shown as 0-100%. The sliders in the app are the weights.
4. **Linear calibration (OLS).** A raw similarity of 80 does not mean "80% compatible". Using 1,066 pairs whose
   true compatibility was rated, we fit one straight line, `score = 0.66 × raw + 25.40`, with ordinary least
   squares and clip the result to 0-100. It is fitted on the 80% training split only.

### Results (267 blind-test pairs)

| Model | MAE (%) | Pearson r |
|---|---|---|
| Mean baseline (always predict the average) | 14.41 | n/a |
| Uncalibrated raw similarity | 10.53 | 0.814 |
| **OLS linear calibration** | **8.43** | **0.814** |

Calibration is only a rescale, so it keeps `r` the same and wins by shrinking the average error. Strongest
habits behind compatibility (correlation of the habit similarity with the true score): smoking 0.56,
pets 0.49, noise 0.40, cleanliness 0.39 - chart in `feature_correlation.png`.

**Real-World MAE:** not measured yet - it needs real roommate pairs with a rating (see above). It will be logged
next to the 8.43 blind-test figure in `benchmark_results.csv`. The survey has no smoking question, so real pairs
are scored on 3 habits instead of 4.

---

## ⚠️ Limitations

The 750 profiles and the 1,333 rated pairs are synthetic; only rows tagged `Real Student` come from people.
This is a course prototype and must not be used for real housing decisions. See `dataCard.md` and
`README_PEAS_section.md` for the data card and PEAS specification.
