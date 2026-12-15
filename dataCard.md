## 1. Dataset Overview
- **Filename:** `profiles1.csv`
- **Total Records:** 750 synthetic Benchmark profiles. Imported `Real Student` rows live in `real_students.csv` (same columns, codes instead of names, no dates) and the app loads both.
- **Total Attributes:** 21 columns (15 original, 5 survey columns, `Source`)
- **Purpose:** Primary candidate database used by the Roommate Finder agent for similarity matching and hard-rule filtering.

## 2. Feature Schema & Descriptions
- `user_name`: Candidate name (Benchmark) or pseudonym such as `Student-3f9a1c2e` (Real Student).
- `work_shift`: Work pattern (`Morning`, `Evening`, `Night`).
- `profession`: Occupation type (`Engineer`, `Developer`, `Nurse`, `Supporting Staff`).
- `personality`: `Introvert` vs `Extrovert`.
- `cleanliness`: `Organised`, `Messy`, or `Both`.
- `bedtime` & `wake_time`: Sleeping schedule preferences.
- `sleep_type`: `Light Sleeper` vs `Heavy Sleeper`.
- `noise_preference`: `Quiet`, `Moderate`, `Social` (survey) or `Noisy` (benchmark).
- `social_energy_rating`: Rating from 1 to 10.
- `room_type_preference`: `Private Room` vs `Shared Room`.
- `privacy_importance`: `High`, `Medium`, or `Low`.
- `pets`: `No Pets`, `Okay with Roommate's Pets`, `Has Cat`, `Has Dog` (benchmark) or `Pet-Friendly`, `Not Pet-Friendly` (survey).
- `smoking_drinking`: Habits and tolerance.
- `dietary_restrictions`: Dietary preferences (`Vegetarian`, `Non-Vegetarian`, `Jain`, `No Restrictions`).
- `gender`: Survey answer (blank for Benchmark rows).
- `sleep_schedule`: `Early Bird` or `Night Owl`. Benchmark rows are derived from `bedtime` (11 PM or earlier = Early Bird).
- `smoking`: `No`, `Occasionally`, `Yes`. Benchmark rows are derived from `smoking_drinking`; `Okay with Roommate's Habits` is left blank.
- `past_roommate_score`: 1-10 rating of a current or recent roommate (optional).
- `past_roommate_habits`: habits that roommate had, separated by `; ` (optional).
- `Source`: `Benchmark` (synthetic) or `Real Student` (survey import).

## 3. Data Quality & Limitations
- **Synthetic baseline:** The 750 Benchmark profiles are synthetic. Survey-only columns are blank for them unless derived as noted above.
- **Self-Reported Data:** Real Student rows rely on self-reported survey input.
- **Scope Limit:** Dataset serves as an offline evaluation pool for prototyping.