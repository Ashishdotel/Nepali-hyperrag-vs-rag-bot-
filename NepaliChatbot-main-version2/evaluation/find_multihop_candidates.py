"""List document pairs that could support hand-written multi-hop questions.

A pair (A, B) is listed when document A mentions the title of document B.
The match is plain text matching, not the hypergraph, so the question set
does not favour HyperRAG. Titles that appear in many documents (hubs such
as नेपाल) are skipped because they make weak bridges.

The output is a worklist for a person. Nothing here is a question or a
gold answer: write the question by hand, confirm that neither document
alone answers it, copy the evidence from both documents, and set
verified to true only after checking.

    python -m evaluation.find_multihop_candidates
    python -m evaluation.find_multihop_candidates --max-title-docs 10 --limit 300
"""

import argparse
import csv
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.services.nepali_text import split_sentences  # noqa: E402
from evaluation.dataset import load_json  # noqa: E402

DEFAULT_CORPUS = os.path.join("evaluation", "datasets", "corpus.json")
DEFAULT_OUT = os.path.join("evaluation", "datasets", "multihop_candidates.csv")


def find_pairs(documents, min_title_len=3, max_title_docs=15):
    titles = {}
    for d in documents:
        t = re.sub(r"\s*\([^)]*\)\s*", " ", d["title"]).strip()
        if len(t) >= min_title_len:
            titles[d["doc_id"]] = t

    # Title must start at a word boundary; Nepali case endings such as
    # -मा, -को, -ले may follow, so the end is left open.
    patterns = {doc_id: re.compile(r"(?:^|[\s\"'(])" + re.escape(t)) for doc_id, t in titles.items()}

    mentions = defaultdict(list)  # doc_b -> [(doc_a, sentence)]
    for a in documents:
        sentences = split_sentences(a["text"])
        for b_id, pat in patterns.items():
            if b_id == a["doc_id"]:
                continue
            for s in sentences:
                if pat.search(s):
                    mentions[b_id].append((a["doc_id"], s))
                    break

    by_id = {d["doc_id"]: d for d in documents}
    rows = []
    for b_id, hits in mentions.items():
        if len(hits) > max_title_docs:
            continue  # hub title
        for a_id, sentence in hits:
            rows.append({
                "doc_a": a_id, "title_a": by_id[a_id]["title"],
                "doc_b": b_id, "title_b": by_id[b_id]["title"],
                "b_mentioned_in_docs": len(hits),
                "sentence_in_a": sentence,
                "cluster_a": by_id[a_id].get("cluster", ""),
                "cluster_b": by_id[b_id].get("cluster", ""),
            })
    rows.sort(key=lambda r: (r["b_mentioned_in_docs"], r["doc_a"], r["doc_b"]))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", default=DEFAULT_CORPUS)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--max-title-docs", type=int, default=15)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args(argv)
    rows = find_pairs(load_json(a.corpus)["documents"], max_title_docs=a.max_title_docs)
    if a.limit:
        rows = rows[: a.limit]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["doc_a"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} candidate pairs written to {a.out}")


if __name__ == "__main__":
    main()
