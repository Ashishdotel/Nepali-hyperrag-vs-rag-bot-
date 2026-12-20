"""
subset_report.py - retrieval metrics and paired tests vs RAG, for a whole run
and for a subset of its questions (for example the 3-document chains).

    python -m evaluation.subset_report RUN_DIR [RUN_DIR ...] \
        --questions evaluation/datasets/multihop_hard.json --min-docs 3

For every run: mean R@3, R@5, all-gold@3, all-gold@5, doc_hit, MRR per system,
then paired bootstrap / permutation tests of every other system against RAG.
Holm correction is applied per metric over the comparisons against RAG only
(analyze_results.py also includes hybrid vs hyperrag in the family).
Prints Markdown tables; writes nothing.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import metrics as M  # noqa: E402
from evaluation.analyze_results import _metric, load_run  # noqa: E402

TABLE_METRICS = ["recall@3", "recall@5", "all_gold@3", "all_gold@5", "doc_hit", "mrr"]
TEST_METRICS = ["recall@3", "recall@5", "all_gold@3", "all_gold@5", "mrr"]
ANSWER_METRICS = ["answer_correct", "exact_match", "token_f1"]  # added when the run generated answers
BASELINE = "rag"


def _from_ranking(rec, metric):
    """recall@k / all_gold@k for any k, from the stored ranking (for k beyond the run's metric_ks)."""
    name, k = metric.split("@")
    gold = set(rec.get("gold_doc_ids") or [])
    if not gold:
        return None
    hit = gold & set(rec.get("retrieved_doc_ids", [])[: int(k)])
    return len(hit) / len(gold) if name == "recall" else float(hit == gold)


def _vals(by_q, qids, metric):
    out = []
    for q in qids:
        v = _metric(by_q[q], metric)
        if v is None and "@" in metric:
            v = _from_ranking(by_q[q], metric)
        out.append(None if v is None else float(v))
    return out


def report(run_dir: str, keep=None, extra_ks=(), baseline: str = BASELINE) -> str:
    config, records = load_run(run_dir)
    table_metrics = TABLE_METRICS + [f"{m}@{k}" for k in extra_ks for m in ("recall", "all_gold")]
    test_metrics = TEST_METRICS + [f"{m}@{k}" for k in extra_ks for m in ("recall", "all_gold")]
    if config["llm"].get("generate"):
        table_metrics = ANSWER_METRICS + table_metrics
        test_metrics = ANSWER_METRICS + test_metrics
    systems = [s["name"] for s in config["systems"]]
    by_q = {s: {r["question_id"]: r for r in records[s] if r["status"] == "ok"} for s in systems}
    qids = sorted(set.intersection(*(set(v) for v in by_q.values())))
    if keep is not None:
        qids = [q for q in qids if q in keep]
    lines = [f"Run `{os.path.basename(run_dir.rstrip('/'))}` - index `{config['index']['name']}`, "
             f"split {config['dataset']['split']}, n = {len(qids)}", "",
             "| System | " + " | ".join(table_metrics) + " |",
             "|---" * (len(table_metrics) + 1) + "|"]
    for s in systems:
        cells = []
        for m in table_metrics:
            v = [x for x in _vals(by_q[s], qids, m) if x is not None]
            cells.append(f"{sum(v) / len(v):.3f}" if v else "-")
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    lines += ["", "| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |", "|---|---|---|---|---|---|"]
    for m in test_metrics:
        fam = {}
        base = _vals(by_q[baseline], qids, m)
        for s in systems:
            if s == baseline:
                continue
            other = _vals(by_q[s], qids, m)
            boot = M.paired_bootstrap(base, other)
            perm = M.paired_permutation(base, other)
            fam[f"{s} vs {baseline}"] = {**boot, "p_permutation": perm["p_value"]}
        adj = M.holm({k: v["p_permutation"] for k, v in fam.items()})
        for k, v in fam.items():
            p_h = adj[k]
            star = " *" if p_h is not None and p_h < 0.05 else ""
            lines.append(f"| {m} | {k} | {v['diff']:+.3f} | [{v['ci_low']:+.3f}, {v['ci_high']:+.3f}] "
                         f"| {v['p_permutation']:.3f} | {p_h:.3f}{star} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--questions", help="question file, needed with --min-docs")
    ap.add_argument("--min-docs", type=int, default=0,
                    help="keep only questions with at least this many supporting documents")
    ap.add_argument("--ks", type=int, nargs="*", default=[],
                    help="extra cut-offs for recall@k / all_gold@k, computed from the stored ranking")
    ap.add_argument("--baseline", default=BASELINE,
                    help="system every other system is compared with (default: rag)")
    args = ap.parse_args(argv)
    keep = None
    if args.min_docs:
        with open(args.questions, encoding="utf-8") as f:
            qs = json.load(f)["questions"]
        keep = {q["question_id"] for q in qs if len(q.get("supporting_document_ids") or []) >= args.min_docs}
    for run in args.runs:
        print(report(run, keep, args.ks, args.baseline))
        print()


if __name__ == "__main__":
    main()
