"""Validate the corpus and question files before any experiment.

    python -m evaluation.validate_dataset
    python -m evaluation.validate_dataset --corpus evaluation/datasets/corpus.json \
        --questions evaluation/datasets/nepali_qa.json --max-errors 50

Exit code 0 = no errors (warnings may still be printed), 1 = errors found.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evaluation.dataset import load_json, validate  # noqa: E402

DEFAULT_CORPUS = os.path.join("evaluation", "datasets", "corpus.json")
DEFAULT_QA = os.path.join("evaluation", "datasets", "nepali_qa.json")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS)
    parser.add_argument("--questions", default=DEFAULT_QA)
    parser.add_argument("--max-errors", type=int, default=30,
                        help="how many error lines to print (all are counted)")
    parser.add_argument("--json", help="also write the full report to this path")
    args = parser.parse_args(argv)

    errors, warnings, stats = validate(load_json(args.corpus), load_json(args.questions))

    print(f"Documents: {stats['documents']}   Questions: {stats['questions']}   "
          f"Verified: {stats['verified']}")
    print("By type:      ", stats["by_type"])
    print("By split:     ", stats["by_split"])
    print("By language:  ", stats["by_language"])
    print("Verified/type:", stats["verified_by_type"])
    print("Share vs target:")
    for t, v in stats["type_share_vs_target"].items():
        print(f"  {t:13s} {v['actual']:.0%} (target {v['target']:.0%})")

    print(f"\nWarnings ({len(warnings)}):")
    for w in warnings:
        print("  -", w)
    print(f"\nErrors ({len(errors)}):")
    for e in errors[: args.max_errors]:
        print("  -", e)
    if len(errors) > args.max_errors:
        print(f"  ... {len(errors) - args.max_errors} more")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"errors": errors, "warnings": warnings, "stats": stats},
                      f, ensure_ascii=False, indent=2)
    print("\nRESULT:", "OK" if not errors else "FAILED")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
