"""Convert the Nepali Q&A CSV into corpus.json and nepali_qa.json.

The CSV is read only; it is never modified. Expected columns:
    title, title_en, title_bn, full_context, context_2line,
    question_2line, cluster, is_cultural

Mapping (one row = one entity):
    corpus document   doc_id d00001..., title, text = cleaned full_context
    question          question_2line
    expected_answer   title (each question asks for the row's entity)
    answer_aliases    title_en, the title without a "(...)" qualifier,
                      and the anusvara / chandrabindu spelling variant
    evidence          context_2line, located in the cleaned document and
                      stored as the document's own exact span
    question_type     single-hop (the CSV has no other kind)
    created_by        csv-import  (origin of the questions is unknown)
    verified          false       (a person must check each one)
    split             dev / test, stratified by cluster, fixed seed

Rows are left out, with the reason recorded in the conversion report, when
the evidence cannot be found in the document, when the answer appears in
the question, or when the question text is a duplicate.

    python -m evaluation.convert_csv --csv path/to/nepali_qa.csv
    python -m evaluation.convert_csv --csv data.csv --clusters locations
"""

import argparse
import csv
import os
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import date

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.services.nepali_text import clean_text, find_span, normalize_for_match  # noqa: E402
from evaluation.dataset import save_json  # noqa: E402

OUT_DIR = os.path.join("evaluation", "datasets")
REQUIRED_COLUMNS = {"title", "title_en", "full_context", "context_2line", "question_2line"}


def spelling_variants(title: str):
    """Common Devanagari spelling variants used as answer aliases."""
    variants = set()
    if "\u0902" in title:          # anusvara ं  -> chandrabindu ँ
        variants.add(title.replace("\u0902", "\u0901"))
    if "\u0901" in title:
        variants.add(title.replace("\u0901", "\u0902"))
    stripped = re.sub(r"\s*\([^)]*\)\s*", " ", title).strip()
    if stripped and stripped != title:
        variants.add(stripped)
    variants.discard(title)
    return sorted(variants)


def convert(csv_path: str, out_dir: str = OUT_DIR, clusters=None, dev_share: float = 0.2,
            seed: int = 42, source: str = "unknown", url: str = "", license_: str = "unknown",
            version: str = "0.1.0"):
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("CSV is empty")
    missing = REQUIRED_COLUMNS - set(rows[0].keys())
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")

    documents, questions, skipped = [], [], []
    seen_questions = {}
    wanted = set(clusters) if clusters else None

    for row_no, row in enumerate(rows, start=2):  # row 1 is the header
        cluster = (row.get("cluster") or "").strip()
        if wanted and cluster not in wanted:
            continue
        title = clean_text(row["title"])
        text = clean_text(row["full_context"])
        if not title or not text:
            skipped.append({"csv_row": row_no, "title": title, "reason": "empty title or context"})
            continue

        doc_id = f"d{len(documents) + 1:05d}"
        documents.append({
            "doc_id": doc_id,
            "title": title,
            "title_en": clean_text(row.get("title_en")),
            "text": text,
            "source": source,
            "url": url,
            "license": license_,
            "language": "ne",
            "cluster": cluster,
            "is_cultural": (row.get("is_cultural") or "").strip().lower() == "true",
            "csv_row": row_no,
        })

        question = clean_text(row["question_2line"])
        evidence = find_span(text, clean_text(row["context_2line"]))
        aliases = [a for a in [clean_text(row.get("title_en"))] + spelling_variants(title) if a]
        reason = None
        if not question:
            reason = "empty question"
        elif evidence is None:
            reason = "context_2line not found in full_context"
        elif any(normalize_for_match(a) and normalize_for_match(a) in normalize_for_match(question)
                 for a in [title] + aliases):
            reason = "answer appears in the question"
        elif normalize_for_match(question) in seen_questions:
            reason = f"duplicate of {seen_questions[normalize_for_match(question)]}"
        if reason:
            skipped.append({"csv_row": row_no, "doc_id": doc_id, "title": title, "reason": reason})
            continue

        qid = f"q{len(questions) + 1:05d}"
        seen_questions[normalize_for_match(question)] = qid
        questions.append({
            "question_id": qid,
            "question": question,
            "expected_answer": title,
            "answer_aliases": aliases,
            "question_type": "single-hop",
            "language": "ne",
            "supporting_document_ids": [doc_id],
            "supporting_evidence": [{"doc_id": doc_id, "text": evidence}],
            "split": None,  # assigned below
            "created_by": "csv-import",
            "verified": False,
            "cluster": cluster,
            "csv_row": row_no,
        })

    # Stratified dev/test split by cluster, reproducible with the seed.
    rng = random.Random(seed)
    by_cluster = defaultdict(list)
    for q in questions:
        by_cluster[q["cluster"]].append(q)
    for cluster in sorted(by_cluster):
        group = by_cluster[cluster]
        rng.shuffle(group)
        n_dev = round(len(group) * dev_share)
        for i, q in enumerate(group):
            q["split"] = "dev" if i < n_dev else "test"

    today = date.today().isoformat()
    corpus = {
        "name": "HyperNepaliRAG corpus",
        "version": version,
        "language": "ne",
        "created": today,
        "built_from": os.path.basename(csv_path),
        "clusters": sorted(wanted) if wanted else "all",
        "documents": documents,
    }
    qa = {
        "name": "HyperNepaliRAG Nepali QA",
        "version": version,
        "language": "ne",
        "corpus_version": version,
        "created": today,
        "split_seed": seed,
        "dev_share": dev_share,
        "note": "Converted from CSV. Every question is unverified until a person checks it.",
        "questions": questions,
    }
    report = {
        "csv": os.path.basename(csv_path),
        "csv_rows": len(rows),
        "documents": len(documents),
        "questions": len(questions),
        "skipped": len(skipped),
        "skipped_by_reason": dict(Counter(s["reason"].split(" of ")[0] for s in skipped)),
        "split": dict(Counter(q["split"] for q in questions)),
        "skipped_rows": skipped,
    }
    save_json(os.path.join(out_dir, "corpus.json"), corpus)
    save_json(os.path.join(out_dir, "nepali_qa.json"), qa)
    save_json(os.path.join(out_dir, "conversion_report.json"), report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True)
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--clusters", nargs="*", help="only keep these clusters, e.g. locations")
    p.add_argument("--dev-share", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--source", default="unknown")
    p.add_argument("--url", default="")
    p.add_argument("--license", dest="license_", default="unknown")
    p.add_argument("--version", default="0.1.0")
    a = p.parse_args(argv)
    report = convert(a.csv, a.out_dir, a.clusters, a.dev_share, a.seed, a.source, a.url, a.license_, a.version)
    print({k: v for k, v in report.items() if k != "skipped_rows"})


if __name__ == "__main__":
    main()
