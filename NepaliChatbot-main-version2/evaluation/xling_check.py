"""
xling_check.py - entity linking for English / code-mixed questions, measured
against the entities found in the original Nepali question.

    python -m evaluation.xling_check --index bge-m3 --questions evaluation/datasets/multihop_dev54_en.json \
        [--questions ...] [--thresholds 0.6 0.7 0.8] [--split dev]

For each question with a `source_question` (the Nepali original), the
reference set is what the ordinary Nepali matcher finds in the original; the
translated question is linked with: off (the Nepali matcher only), alias, and
alias+embed at each threshold. Reports per setting: seeded (share of
questions with at least one entity), precision, recall and F1 against the
reference (micro-averaged). Retrieval is not run. Prints Markdown.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.config import settings  # noqa: E402


def score(pairs):
    tp = sum(len(ref & got) for ref, got in pairs)
    n_got = sum(len(got) for _, got in pairs)
    n_ref = sum(len(ref) for ref, _ in pairs)
    p = tp / n_got if n_got else 0.0
    r = tp / n_ref if n_ref else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    seeded = sum(1 for _, got in pairs if got) / len(pairs) if pairs else 0.0
    return seeded, p, r, f


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="bge-m3")
    ap.add_argument("--questions", nargs="+", required=True)
    ap.add_argument("--corpus", default=os.path.join("evaluation", "datasets", "corpus.json"))
    ap.add_argument("--split")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.6, 0.65, 0.7, 0.75, 0.8, 0.85])
    a = ap.parse_args(argv)

    from backend.services import hybrid_retrieval as hr
    from backend.services import rag_service
    store = os.path.join(settings.eval_store_dir, a.index)
    with open(os.path.join(store, "index_stats.json"), encoding="utf-8") as f:
        settings.rag_embedding_model = json.load(f)["config"]["embedding_model"]
    graph = hr.load_graph(store)
    with open(a.corpus, encoding="utf-8") as f:
        graph.set_english_titles(json.load(f)["documents"])

    settings_list = [("off", None), ("alias", {"mode": "alias"})] + [
        (f"alias+embed {t}", {"mode": "alias+embed", "threshold": t, "embed_fn": rag_service.embed_texts})
        for t in a.thresholds]
    for path in a.questions:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        qs = data["questions"] if isinstance(data, dict) else data
        qs = [q for q in qs if q.get("source_question") and (not a.split or q.get("split") == a.split)]
        refs = [set(graph.query_entities(q["source_question"])) for q in qs]
        print(f"`{os.path.basename(path)}` - {len(qs)} questions; reference seeded "
              f"{sum(1 for r in refs if r) / max(len(refs), 1):.2f}\n")
        print("| Linking | seeded | precision | recall | F1 |")
        print("|---|---|---|---|---|")
        for label, xl in settings_list:
            got = [set(graph.query_entities(q["question"], xling=xl)) for q in qs]
            s, p, r, f1 = score(list(zip(refs, got)))
            print(f"| {label} | {s:.2f} | {p:.2f} | {r:.2f} | {f1:.2f} |")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
