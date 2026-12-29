"""
answer_compare.py - answer-quality comparison of judged runs (automatic and LLM-judged metrics).

    python -m evaluation.answer_compare BASE_RUN OTHER_RUN

For every system: means in both runs of answer_correct, token_f1, answer_support and the
llama-judge scores (metrics.llm_judged), the paired bootstrap 95% CI of the difference, the paired
permutation p-value and Holm over the systems per metric. Then, inside OTHER_RUN, HyperRAG and
Hybrid against RAG (Holm over the two comparisons per metric). Prints Markdown; writes nothing.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import metrics as M  # noqa: E402
from evaluation.analyze_results import load_run  # noqa: E402

AUTO = ["answer_correct", "token_f1", "answer_support"]
JUDGED = ["judge_correct", "judge_faithful", "judge_relevant"]


def value(r, metric):
    m = r.get("metrics") or {}
    v = (m.get("llm_judged") if metric in JUDGED else m.get("automatic") or {}) or {}
    v = v.get(metric)
    return None if v is None else float(v)


def paired(a, b, qids, metric):
    pairs = [(value(a[q], metric), value(b[q], metric)) for q in qids]
    pairs = [p for p in pairs if None not in p]
    va, vb = [p[0] for p in pairs], [p[1] for p in pairs]
    return len(pairs), M.mean(va), M.mean(vb), M.paired_bootstrap(va, vb), M.paired_permutation(va, vb)["p_value"]


def table(title, comparisons):
    """comparisons: list of (label, recs_a, recs_b)."""
    f = lambda x: "-" if x is None else f"{x:.3f}"
    lines = [f"### {title}", ""]
    for metric in AUTO + JUDGED:
        rows, pv = [], {}
        for label, a, b in comparisons:
            qids = sorted(set(a) & set(b))
            n, ma, mb, bs, p = paired(a, b, qids, metric)
            if not n:
                continue
            pv[label] = p
            rows.append((label, n, ma, mb, bs))
        if not rows:
            continue
        adj = M.holm(pv)
        lines += [f"**{metric}**", "", "| Comparison | n | A | B | B - A [95% CI] | p | p_Holm |", "|---|---|---|---|---|---|---|"]
        for label, n, ma, mb, bs in rows:
            lines.append(f"| {label} | {n} | {f(ma)} | {f(mb)} | {f(bs['diff'])} [{f(bs['ci_low'])}, {f(bs['ci_high'])}] "
                         f"| {f(pv[label])} | {f(adj[label])} |")
        lines.append("")
    return lines


def refusals(recs):
    """Answers that refuse (automatic 'refused' flag) on answerable questions."""
    return sum(1 for r in recs if ((r.get("metrics") or {}).get("automatic") or {}).get("refused")
               and r.get("question_type") != "unanswerable")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("base")
    p.add_argument("other")
    a = p.parse_args(argv)
    _, base = load_run(a.base)
    _, other = load_run(a.other)
    by = lambda recs: {r["question_id"]: r for r in recs}
    name = lambda d: os.path.basename(d.rstrip("/\\"))
    out = [f"A = `{name(a.base)}`, B = `{name(a.other)}`", "",
           "Refusals on answerable questions (A -> B): " + ", ".join(
               f"{s} {refusals(base.get(s, []))} -> {refusals(other.get(s, []))}" for s in other), ""]
    out += table("Same system, A vs B", [(s, by(base[s]), by(other[s])) for s in other if s in base])
    if "rag" in other:
        out += table("Inside B, against RAG (A = RAG)",
                     [(f"{s} vs rag", by(other["rag"]), by(other[s])) for s in other if s != "rag"])
    print("\n".join(out))


if __name__ == "__main__":
    main()
