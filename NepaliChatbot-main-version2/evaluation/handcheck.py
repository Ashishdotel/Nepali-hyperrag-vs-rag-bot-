"""
handcheck.py - a blind hand-check sheet for judged answers, and the agreement once it is filled in.

    python -m evaluation.handcheck make RUN_DIR OUT_PREFIX [--n 50] [--seed 42]
    python -m evaluation.handcheck score OUT_PREFIX [--sheet FILLED_SHEET.csv]

`make` samples N judged answers at random (fixed seed) over all systems and writes
OUT_PREFIX_sheet.csv (question, gold answer, model answer; blank column your_correct) and
OUT_PREFIX_key.csv (system and the judge/automatic scores). The sheet does not show the system or
the scores, so the marking is blind. Fill your_correct with 1 (right) or 0 (wrong).
`score` reports, against your marks: agreement and Cohen's kappa of judge_correct and answer_correct,
and your correct rate per system.
"""

import argparse
import csv
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.analyze_results import load_run  # noqa: E402


def make(run_dir, prefix, n=50, seed=42):
    _, runs = load_run(run_dir)
    recs = sorted((r for rs in runs.values() for r in rs), key=lambda r: (r["question_id"], r["system"]))
    pick = random.Random(seed).sample(recs, min(n, len(recs)))
    with open(prefix + "_sheet.csv", "w", newline="", encoding="utf-8-sig") as fs, \
            open(prefix + "_key.csv", "w", newline="", encoding="utf-8-sig") as fk:
        s, k = csv.writer(fs), csv.writer(fk)
        s.writerow(["item", "question", "gold_answer", "model_answer", "your_correct", "notes"])
        k.writerow(["item", "question_id", "system", "judge_correct", "answer_correct"])
        for i, r in enumerate(pick, 1):
            m = r.get("metrics") or {}
            s.writerow([i, r["question"], r.get("expected_answer", ""), r.get("answer", ""), "", ""])
            k.writerow([i, r["question_id"], r["system"], (m.get("llm_judged") or {}).get("judge_correct", ""),
                        (m.get("automatic") or {}).get("answer_correct", "")])
    return len(pick)


def _read(path):
    with open(path, encoding="utf-8-sig") as f:
        return {row["item"]: row for row in csv.DictReader(f)}


def kappa(pairs):
    """Cohen's kappa for two binary raters; None if undefined."""
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def score(prefix, sheet_path=None):
    sheet, key = _read(sheet_path or prefix + "_sheet.csv"), _read(prefix + "_key.csv")
    marked = [i for i, row in sheet.items() if row["your_correct"].strip() in ("0", "1")]
    you = {i: int(sheet[i]["your_correct"]) for i in marked}
    out = {"marked": len(marked), "items": len(sheet), "blank": sorted(set(sheet) - set(marked), key=int)}
    for col in ("judge_correct", "answer_correct"):
        pairs = [(you[i], round(float(key[i][col]))) for i in marked if key[i][col] != ""]
        out[col] = {"agreement": sum(a == b for a, b in pairs) / len(pairs) if pairs else None,
                    "kappa": kappa(pairs), "rate": sum(b for _, b in pairs) / len(pairs) if pairs else None,
                    "you_1_it_0": sum(a > b for a, b in pairs), "you_0_it_1": sum(a < b for a, b in pairs)}
    out["your_correct_rate"] = sum(you.values()) / len(you) if you else None
    by = {}
    for i in marked:
        by.setdefault(key[i]["system"], []).append(you[i])
    out["your_correct_by_system"] = {s: (sum(v) / len(v), len(v)) for s, v in sorted(by.items())}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("run_dir")
    m.add_argument("prefix")
    m.add_argument("--n", type=int, default=50)
    m.add_argument("--seed", type=int, default=42)
    s = sub.add_parser("score")
    s.add_argument("prefix")
    s.add_argument("--sheet", help="filled sheet, if saved under another name")
    a = p.parse_args(argv)
    if a.cmd == "make":
        print(f"wrote {make(a.run_dir, a.prefix, a.n, a.seed)} items")
    else:
        print(score(a.prefix, a.sheet))


if __name__ == "__main__":
    main()
