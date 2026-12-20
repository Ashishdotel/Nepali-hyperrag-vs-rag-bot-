"""
Turn a reviewed translation sheet into checked datasets: questions whose
translation was marked y/yes get verified=true; the others stay in the file
with verified=false (so a verified-only run leaves them out).

    python -m evaluation.apply_translation_review \
        --review evaluation/datasets/hard75_translation_review_checked.csv \
        --prefix evaluation/datasets/hard75 --reviewer "Ashish Dotel"

Reads <prefix>_en.json and <prefix>_mixed.json, writes <prefix>_en_checked.json
and <prefix>_mixed_checked.json. The input files are not modified.
"""

import argparse
import csv
import datetime
import json

YES, NO = {"y", "yes"}, {"n", "no"}
COLUMNS = {"en": "english_ok (y/n)", "mixed": "mixed_ok (y/n)"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--review", required=True)
    p.add_argument("--prefix", required=True)
    p.add_argument("--reviewer", required=True)
    a = p.parse_args(argv)
    with open(a.review, encoding="utf-8-sig") as f:
        rows = {r["question_id"]: r for r in csv.DictReader(f)}
    today = datetime.date.today().isoformat()
    for variant, col in COLUMNS.items():
        with open(f"{a.prefix}_{variant}.json", encoding="utf-8") as f:
            data = json.load(f)
        counts = {"yes": 0, "no": 0, "blank_or_invalid": 0}
        for q in data["questions"]:
            row = rows.get(q["question_id"])
            mark = (row or {}).get(col, "").strip().lower()
            if row and row.get("english" if variant == "en" else "code_mixed") != q["question"]:
                raise SystemExit(f"{q['question_id']}: sheet text differs from {variant} dataset")
            q["verified"] = mark in YES
            counts["yes" if mark in YES else "no" if mark in NO else "blank_or_invalid"] += 1
            q["translation_review"] = {"mark": mark, "comment": (row or {}).get("comment", "")}
            if q["verified"]:
                q["verified_by"] = f"human-review ({a.reviewer}, translation check)"
                q["verified_date"] = today
        data["note"] = (data.get("note", "") + f" Translations reviewed by {a.reviewer} ({today}): "
                        f"{counts['yes']} approved, {counts['no']} rejected, "
                        f"{counts['blank_or_invalid']} blank/invalid; only approved ones are verified.")
        with open(f"{a.prefix}_{variant}_checked.json", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"{a.prefix}_{variant}_checked.json: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
