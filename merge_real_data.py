#!/usr/bin/env python3
"""
merge_real_data.py - fold the exported Jotform survey into profiles1.csv.

    python merge_real_data.py                       # jotform_responses.csv -> profiles1.csv
    python merge_real_data.py --dry-run             # show what would happen, change nothing
    python merge_real_data.py --keep-names          # keep the names people typed (default: pseudonyms)

What it does
  1. Finds the survey columns by keyword (shift / sleep / tidy / noise / pets / name).
  2. Normalises every answer to the exact labels used in profiles1.csv.
  3. Tags rows with Source = "Real Student" (existing rows become "Benchmark").
  4. Appends only rows that are not already present, so re-running is safe.
"""
import argparse
import hashlib
import re
import sys

import pandas as pd

PROFILE_COLUMNS = [
    "user_name", "work_shift", "profession", "personality", "cleanliness", "bedtime",
    "wake_time", "sleep_type", "noise_preference", "social_energy_rating",
    "room_type_preference", "privacy_importance", "pets", "smoking_drinking",
    "dietary_restrictions",
]
SOURCE_COL, REAL, BENCH = "Source", "Real Student", "Benchmark"
# A student is "the same" as an existing row if all of these match.
DEDUPE_COLS = ["user_name", "work_shift", "sleep_type", "cleanliness", "noise_preference", "pets"]

# survey field -> keyword pattern searched for in the column header
HEADER_PATTERNS = {
    "name": r"\bname\b|nickname",
    "work_shift": r"shift",
    "sleep_type": r"sleep",
    "cleanliness": r"tidy|clean",
    "noise_preference": r"noise",
    "pets": r"\bpets?\b",
}
REQUIRED = [f for f in HEADER_PATTERNS if f != "name"]


def _clean(v):
    return str(v).replace("\u2019", "'").strip().lower()


def norm_work_shift(v):
    v = _clean(v)
    for label in ("Morning", "Evening", "Night"):
        if label.lower() in v:
            return label


def norm_sleep_type(v):
    v = _clean(v)
    if "light" in v:
        return "Light Sleeper"
    if "heavy" in v:
        return "Heavy Sleeper"


def norm_cleanliness(v):
    v = _clean(v)
    if re.search(r"organi[sz]ed|tidy|neat", v):
        return "Organised"
    if "messy" in v:
        return "Messy"
    if "both" in v or "mix" in v:
        return "Both"


def norm_noise(v):
    v = _clean(v)
    if "quiet" in v:
        return "Quiet"
    if "noisy" in v or "loud" in v:
        return "Noisy"


def norm_pets(v):
    v = _clean(v)
    if re.search(r"no pets?|none", v):
        return "No Pets"
    if "okay" in v or "ok with" in v or "roommate" in v:
        return "Okay with Roommate's Pets"
    if "cat" in v:
        return "Has Cat"
    if "dog" in v:
        return "Has Dog"


NORMALISERS = {
    "work_shift": norm_work_shift,
    "sleep_type": norm_sleep_type,
    "cleanliness": norm_cleanliness,
    "noise_preference": norm_noise,
    "pets": norm_pets,
}


def find_columns(headers):
    """Map each survey field to the first header that matches its keyword."""
    found, used = {}, set()
    for field, pattern in HEADER_PATTERNS.items():
        for h in headers:
            if h not in used and re.search(pattern, str(h).lower()):
                found[field] = h
                used.add(h)
                break
    id_col = next((h for h in headers if "submission id" in str(h).lower()), None)
    return found, id_col


def pseudonym(person_key, row):
    digest = hashlib.sha1(f"{person_key}|{'|'.join(row)}".encode()).hexdigest()[:6]
    return f"Student-{digest}"


def load_profiles(path):
    df = pd.read_csv(path)
    if SOURCE_COL not in df.columns:
        df[SOURCE_COL] = BENCH
    df[SOURCE_COL] = df[SOURCE_COL].fillna(BENCH)
    return df


def convert(survey, keep_names=False):
    """Return (clean_rows_df, rejected_list) from a raw survey DataFrame."""
    cols, id_col = find_columns(list(survey.columns))
    missing = [f for f in REQUIRED if f not in cols]
    if missing:
        sys.exit(
            f"Could not find survey column(s) for: {', '.join(missing)}\n"
            f"Headers in the file: {list(survey.columns)}"
        )
    rows, rejected = [], []
    for i, rec in survey.iterrows():
        habits, bad = {}, []
        for field, fn in NORMALISERS.items():
            value = fn(rec[cols[field]]) if pd.notna(rec[cols[field]]) else None
            if value is None:
                bad.append(f"{field}={rec[cols[field]]!r}")
            habits[field] = value
        if bad:
            rejected.append((i + 2, "unrecognised " + ", ".join(bad)))  # +2 = spreadsheet row
            continue
        raw_name = str(rec[cols["name"]]).strip() if "name" in cols and pd.notna(rec[cols["name"]]) else ""
        person_key = str(rec[id_col]) if id_col and pd.notna(rec[id_col]) else raw_name
        name = raw_name if (keep_names and raw_name) else pseudonym(person_key, list(habits.values()))
        row = {c: pd.NA for c in PROFILE_COLUMNS}
        row.update(habits, user_name=name)
        row[SOURCE_COL] = REAL
        rows.append(row)
    return pd.DataFrame(rows, columns=PROFILE_COLUMNS + [SOURCE_COL]), rejected


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="jotform_responses.csv")
    ap.add_argument("--profiles", default="profiles1.csv")
    ap.add_argument("--keep-names", action="store_true", help="keep typed names instead of pseudonyms")
    ap.add_argument("--dry-run", action="store_true", help="report only, do not write")
    args = ap.parse_args()

    survey = pd.read_csv(args.input, encoding="utf-8-sig", dtype=str)
    profiles = load_profiles(args.profiles)
    new_rows, rejected = convert(survey, args.keep_names)

    in_file_dupes = new_rows.duplicated(subset=DEDUPE_COLS).sum()
    new_rows = new_rows.drop_duplicates(subset=DEDUPE_COLS)
    existing = set(map(tuple, profiles[DEDUPE_COLS].astype(str).values))
    is_new = [tuple(r) not in existing for r in new_rows[DEDUPE_COLS].astype(str).values]
    fresh = new_rows[is_new]
    already = len(new_rows) - len(fresh)

    merged = pd.concat([profiles, fresh], ignore_index=True)[PROFILE_COLUMNS + [SOURCE_COL]]
    merged["social_energy_rating"] = pd.to_numeric(merged["social_energy_rating"]).astype("Int64")  # keep 2, not 2.0
    if not args.dry_run:
        merged.to_csv(args.profiles, index=False)

    print(f"Survey rows read:           {len(survey)}")
    print(f"Rejected (bad/missing):     {len(rejected)}")
    for row_no, why in rejected:
        print(f"   row {row_no}: {why}")
    print(f"Duplicates inside survey:   {in_file_dupes}")
    print(f"Already in {args.profiles}: {already}")
    print(f"Appended as Real Student:   {len(fresh)}{'  (dry run - nothing written)' if args.dry_run else ''}")
    print(f"{args.profiles} now has {len(merged)} rows "
          f"({(merged[SOURCE_COL] == REAL).sum()} Real Student, {(merged[SOURCE_COL] == BENCH).sum()} Benchmark)")


if __name__ == "__main__":
    main()
