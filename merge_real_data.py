#!/usr/bin/env python3
"""
merge_real_data.py - add the exported Jotform survey to real_students.csv.

    python merge_real_data.py --input Student_Roommate_Compatibility.csv --dry-run
    python merge_real_data.py --input Student_Roommate_Compatibility.csv

What it does
  1. Finds the survey columns by keyword in the question text.
  2. Normalises every answer to the labels in schema.py
     (shift, sleep schedule, cleanliness, noise, smoking, pets, gender,
      past-roommate score 1-10 and the past-roommate habits list).
  3. Replaces the typed name with a pseudonym (keyed hash with a secret, random
     salt kept in .pseudonym_salt, which is never committed). Names are never written.
  4. Tags rows Source = "Real Student" and appends only people not already in the file,
     so re-running on a bigger export is safe. If someone answered more than once,
     their newest answers are kept, and a note lists names whose answers differ.
     If two different people share a name, pass --separate NAME to keep them apart.
  5. Writes to real_students.csv: codes and answers only, no names or dates, so
     it can be pushed. profiles1.csv keeps only the 750 sample profiles.

Rows missing a required answer are listed and skipped. A blank past-roommate
score or habits cell is fine (those questions are optional).
"""
import argparse
import hashlib
import hmac
import re
import secrets
import sys
from pathlib import Path

import pandas as pd

from schema import ALL_COLUMNS, PAST_HABITS, REAL, REAL_PROFILES_PATH, SOURCE_COL, ensure_schema

SALT_PATH = Path(".pseudonym_salt")

# survey field -> keyword pattern searched for in the (lower-cased) column header.
# Order matters: each header is used by at most one field.
HEADER_PATTERNS = {
    "past_roommate_score": r"compatib",
    "past_roommate_habits": r"habits",
    "name": r"\bname\b|nickname|student id",
    "gender": r"\bgender\b|\bsex\b",
    "work_shift": r"\bshift\b",
    "sleep_schedule": r"\bsleep\b",
    "cleanliness": r"clean|tidy",
    "noise_preference": r"\bnoise\b",
    "smoking": r"\bsmok",
    "pets": r"\bpets?\b",
}
REQUIRED = ["work_shift", "sleep_schedule", "cleanliness", "noise_preference", "smoking", "pets"]


def _clean(v):
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return ""
    return str(v).replace("’", "'").replace("–", "-").strip().lower()


def norm_work_shift(v):
    v = _clean(v)
    if "morning" in v or v == "day":
        return "Morning"
    if "evening" in v or "afternoon" in v:
        return "Evening"
    if "night" in v:
        return "Night"


def norm_sleep_schedule(v):
    v = _clean(v)
    if "early" in v:
        return "Early Bird"
    if "owl" in v or "late" in v or "night" in v:
        return "Night Owl"


def norm_cleanliness(v):
    v = _clean(v)
    if "both" in v or "mix" in v or "moderate" in v:
        return "Both"
    if "messy" in v or "relaxed" in v:
        return "Messy"
    if re.search(r"organi[sz]ed|tidy|neat|clean", v):
        return "Organised"


def norm_noise(v):
    v = _clean(v)
    if "quiet" in v:
        return "Quiet"
    if "moderate" in v or "medium" in v:
        return "Moderate"
    if "social" in v or "lively" in v:
        return "Social"
    if "noisy" in v or "loud" in v:
        return "Noisy"


def norm_smoking(v):
    v = _clean(v)
    if "occasion" in v or "sometimes" in v:
        return "Occasionally"
    if re.match(r"(no|never)\b", v) or "non-smok" in v or "non smok" in v:
        return "No"
    if re.match(r"(yes|smoker)\b", v):
        return "Yes"


def norm_pets(v):
    v = _clean(v)
    if re.search(r"\bnot\b|^no\b", v):
        return "Not Pet-Friendly"
    if "friendly" in v or re.match(r"(yes|okay|ok)\b", v):
        return "Pet-Friendly"


def norm_gender(v):
    v = _clean(v)
    if not v:
        return pd.NA
    if re.match(r"(female|woman|f)$", v):
        return "Female"
    if re.match(r"(male|man|m)$", v):
        return "Male"
    return v.title()


def norm_score(v):
    """Past-roommate score 1-10. Blank -> NA. Returns (value, problem_or_None)."""
    v = _clean(v)
    if not v:
        return pd.NA, None
    m = re.search(r"\d+", v)
    if m and 1 <= int(m.group()) <= 10:
        return int(m.group()), None
    return pd.NA, f"past_roommate_score={v!r} ignored (expected 1-10)"


def norm_habits(v):
    """Multi-answer cell (one answer per line) -> 'A; B; C'. Blank -> NA."""
    parts = [p.strip() for p in re.split(r"[\r\n;]+", "" if _clean(v) == "" else str(v)) if p.strip()]
    out = []
    for p in parts:
        low = p.lower()
        label = next((h for h, key in zip(PAST_HABITS, ("clean", "quiet", "sleep", "non")) if key in low), p)
        if label not in out:
            out.append(label)
    return "; ".join(out) if out else pd.NA


NORMALISERS = {
    "work_shift": norm_work_shift,
    "sleep_schedule": norm_sleep_schedule,
    "cleanliness": norm_cleanliness,
    "noise_preference": norm_noise,
    "smoking": norm_smoking,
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


def load_salt(path=SALT_PATH):
    """Secret random salt for pseudonyms; created on first run, never committed."""
    if path.exists():
        return path.read_text().strip()
    salt = secrets.token_hex(16)
    path.write_text(salt + "\n")
    return salt


def pseudonym(person_key, salt):
    digest = hmac.new(salt.encode(), person_key.encode(), hashlib.sha256).hexdigest()[:8]
    return f"Student-{digest}"


def load_profiles(path):
    if not Path(path).exists():
        return ensure_schema(pd.DataFrame(columns=ALL_COLUMNS))
    return ensure_schema(pd.read_csv(path))


def oldest_first(survey):
    """Put submissions oldest first, so "keep the last answer" keeps the newest.

    Jotform exports newest first. Rows keep their original numbers for messages.
    """
    date_col = next((c for c in survey.columns if "submission date" in str(c).lower()), None)
    if date_col is None:
        return survey
    dates = pd.to_datetime(survey[date_col], errors="coerce", format="mixed")
    if dates.notna().any() and dates.dropna().iloc[0] > dates.dropna().iloc[-1]:
        survey, dates = survey.iloc[::-1], dates.iloc[::-1]
    return survey.loc[dates.sort_values(kind="stable", na_position="first").index]


def convert(survey, salt, separate=()):
    """Return (clean_rows_df, rejected, warnings) from a raw survey DataFrame (read with dtype=str).

    `separate` lists names shared by different people (e.g. two students called Asad).
    For those names, each different set of answers counts as its own person.
    """
    separate = {_clean(n) for n in separate}
    cols, id_col = find_columns(list(survey.columns))
    missing = [f for f in REQUIRED if f not in cols]
    if missing:
        sys.exit(
            f"Could not find survey column(s) for: {', '.join(missing)}\n"
            f"Headers in the file: {list(survey.columns)}"
        )
    get = lambda rec, field: rec[cols[field]] if field in cols else None  # noqa: E731

    rows, rejected, warnings = [], [], []
    seen = {}  # person_key -> (row number, answers) of their earlier submission
    for i, rec in survey.iterrows():
        row_no = i + 2  # spreadsheet row (header is row 1)
        habits, bad = {}, []
        for field, fn in NORMALISERS.items():
            value = fn(get(rec, field))
            if value is None:
                bad.append(f"{field}={get(rec, field)!r}")
            habits[field] = value
        if bad:
            rejected.append((row_no, "unrecognised or blank " + ", ".join(bad)))
            continue

        score, problem = norm_score(get(rec, "past_roommate_score"))
        if problem:
            warnings.append((row_no, problem))

        raw_name = _clean(get(rec, "name"))
        sub_id = _clean(rec[id_col]) if id_col else ""
        if sub_id:
            person_key = "id:" + sub_id
        elif raw_name in separate:
            person_key = "name:" + raw_name + "|" + "|".join(habits.values())
        elif raw_name:
            person_key = "name:" + raw_name
        else:
            person_key = "row:" + secrets.token_hex(8)
            warnings.append((row_no, "no name or ID, so this row cannot be de-duplicated on re-runs"))

        answers = (habits, _clean(get(rec, "gender")))
        if person_key in seen and seen[person_key][1] != answers:
            warnings.append((row_no, f"same name as row {seen[person_key][0]} but different answers; "
                                     "the newer one is kept (check it is the same person)"))
        seen[person_key] = (row_no, answers)

        row = {c: pd.NA for c in ALL_COLUMNS}
        row.update(habits)
        row.update(
            user_name=pseudonym(person_key, salt),
            gender=norm_gender(get(rec, "gender")),
            past_roommate_score=score,
            past_roommate_habits=norm_habits(get(rec, "past_roommate_habits")),
        )
        row[SOURCE_COL] = REAL
        rows.append(row)
    return pd.DataFrame(rows, columns=ALL_COLUMNS), rejected, warnings


def merge(profiles, new_rows):
    """Append people not already in `profiles`. Returns (merged, appended, in_file_dupes, already)."""
    in_file_dupes = int(new_rows.duplicated(subset="user_name", keep="last").sum())
    new_rows = new_rows.drop_duplicates(subset="user_name", keep="last")  # latest answer wins
    existing = set(profiles.loc[profiles[SOURCE_COL] == REAL, "user_name"].astype(str))
    fresh = new_rows[~new_rows["user_name"].isin(existing)]
    merged = ensure_schema(pd.concat([profiles, fresh.astype(object)], ignore_index=True))
    return merged, fresh, in_file_dupes, len(new_rows) - len(fresh)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="jotform_responses.csv", help="survey CSV exported from Jotform")
    ap.add_argument("--profiles", default=REAL_PROFILES_PATH, help="where real students are kept (codes, no names)")
    ap.add_argument("--dry-run", action="store_true", help="report only, do not write")
    ap.add_argument("--separate", nargs="*", default=[], metavar="NAME",
                    help="names that belong to more than one person, e.g. --separate asad")
    args = ap.parse_args(argv)

    if not Path(args.input).exists():
        sys.exit(f"Survey file not found: {args.input}\nPass the export with --input <file.csv>.")
    survey = oldest_first(pd.read_csv(args.input, encoding="utf-8-sig", dtype=str))
    profiles = load_profiles(args.profiles)
    new_rows, rejected, warnings = convert(survey, load_salt(), args.separate)
    merged, fresh, in_file_dupes, already = merge(profiles, new_rows)

    if not args.dry_run:
        merged.to_csv(args.profiles, index=False)

    print(f"Survey rows read:           {len(survey)}")
    print(f"Rejected (bad/missing):     {len(rejected)}")
    for row_no, why in rejected:
        print(f"   row {row_no}: {why}")
    for row_no, why in warnings:
        print(f"   note, row {row_no}: {why}")
    print(f"Repeat answers in survey:   {in_file_dupes} (same name or ID; latest kept)")
    print(f"Already in {args.profiles}: {already}")
    print(f"Appended as Real Student:   {len(fresh)}{'  (dry run - nothing written)' if args.dry_run else ''}")
    print(f"{args.profiles} now has {len(merged)} rows "
          f"({(merged[SOURCE_COL] == REAL).sum()} Real Student, {(merged[SOURCE_COL] != REAL).sum()} Benchmark)")
    return merged, rejected


if __name__ == "__main__":
    main()
