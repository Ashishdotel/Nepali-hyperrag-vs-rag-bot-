"""Aggregate a run: tables, statistics, failure analysis and thesis charts.

    python -m evaluation.analyze_results evaluation/results/<run folder>
    python -m evaluation.analyze_results <run> --no-charts

Reads <run>/config.json and <run>/raw/*.jsonl, writes into the same folder:
    summary.json              everything below, machine-readable
    summary_overall.csv       one row per system: answer, retrieval and
                              performance metrics with 95% bootstrap CIs
    summary_by_type.csv       per question type
    summary_by_language.csv   per question language
    significance.json / .csv  paired bootstrap CI + paired permutation
                              p-value, Holm-adjusted, per metric
    failures.csv              one row per failed record with its category
                              and an empty manual_label column for review
    failure_examples.json     up to 3 examples per category and system
    charts/*.png              if matplotlib is installed

Metric families are reported separately: "automatic", "llm_judged"
(only if judge.py was run) and "human" (verified questions, manual labels).
A difference is called significant only when the Holm-adjusted p-value of
the paired permutation test is below 0.05 AND at least 30 paired questions
exist; otherwise the report says "not significant" or "too few questions".
"""

import argparse
import csv
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evaluation import metrics as M  # noqa: E402
from evaluation.experiment import read_jsonl  # noqa: E402

ANSWER_METRICS = ["answer_correct", "exact_match", "token_f1", "contains_gold", "answer_support",
                  "refusal_correct"]
RETRIEVAL_METRICS = ["recall@1", "recall@3", "recall@5", "precision@1", "precision@3", "precision@5",
                     "all_gold@1", "all_gold@3", "all_gold@5", "mrr", "doc_hit", "evidence_hit"]
# Holm correction is applied per metric (over the system pairs), so adding a
# metric does not change the p-values of the others.
SIGNIFICANCE_METRICS = ["answer_correct", "token_f1", "exact_match", "recall@3", "recall@5", "all_gold@3",
                        "mrr", "doc_hit"]
MIN_PAIRS = 30

FAILURE_ORDER = [
    "execution_error", "empty_retrieval", "unanswerable_mishandled", "false_refusal",
    "entity_not_extracted", "gold_not_retrieved", "gold_ranked_too_low", "unhelpful_expansion",
    "duplicate_retrieval", "evidence_ignored_by_llm", "unsupported_answer", "other_wrong_answer",
]
FAILURE_HELP = {
    "execution_error": "the retriever or the LLM raised an error",
    "empty_retrieval": "no passage was returned",
    "unanswerable_mishandled": "unanswerable question, but the model gave an answer",
    "false_refusal": "answerable question, but the model said it does not know",
    "entity_not_extracted": "graph-based system; no question entity found in the graph, or the gold "
                            "document has no hyperedge, and the gold document was missed",
    "gold_not_retrieved": "no gold document among the passages, nor in the top 20",
    "gold_ranked_too_low": "a gold document is in the top 20 but outside the passage budget",
    "unhelpful_expansion": "expansion added passages, none from a gold document, and the gold "
                           "document was missed",
    "duplicate_retrieval": "near-identical passages took space in the context",
    "evidence_ignored_by_llm": "gold evidence was in the context but the answer is wrong",
    "unsupported_answer": "wrong answer whose words are mostly not in the context",
    "other_wrong_answer": "wrong answer not covered above (incorrect hyperedges need manual review)",
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_run(run_dir: str):
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    records = {}
    for s in config["systems"]:
        records[s["name"]] = read_jsonl(os.path.join(run_dir, "raw", f"{s['name']}.jsonl"))
    return config, records


def _metric(rec: Dict, name: str, family: str = "automatic"):
    return ((rec.get("metrics") or {}).get(family) or {}).get(name)


# ---------------------------------------------------------------------------
# Failure analysis
# ---------------------------------------------------------------------------

def is_success(rec: Dict, generated: bool) -> bool:
    if rec["status"] != "ok":
        return False
    if generated:
        return _metric(rec, "answer_correct") == 1.0
    # retrieval-only run: success = every gold document retrieved
    hit = _metric(rec, "doc_hit")
    return hit is None or hit == 1.0


def classify_failure(rec: Dict, retriever: str, generated: bool) -> Optional[str]:
    if is_success(rec, generated):
        return None
    if rec["status"] != "ok":
        return "execution_error"
    if not rec.get("n_passages"):
        return "empty_retrieval"
    qtype = rec.get("question_type")
    if generated and qtype == "unanswerable":
        return "unanswerable_mishandled"
    if generated and _metric(rec, "refused"):
        return "false_refusal"
    diag = rec.get("diagnostics") or {}
    gold_hit = _metric(rec, "doc_hit")
    if gold_hit is not None and gold_hit < 1.0:
        if retriever in ("hypergraph", "hybrid") and (
                not diag.get("query_entities") or diag.get("gold_docs_have_edges") is False):
            return "entity_not_extracted"
        if retriever in ("hypergraph", "hybrid") and diag.get("expanded_passages") and \
                not diag.get("expanded_gold_passages"):
            return "unhelpful_expansion"
        deep = diag.get("deep_gold_rank")
        if deep is None:
            return "gold_not_retrieved"
        return "gold_ranked_too_low"
    if rec.get("duplicate_passages"):
        return "duplicate_retrieval"
    if not generated:
        return "other_wrong_answer"
    if (_metric(rec, "evidence_hit") or 0) > 0:
        return "evidence_ignored_by_llm"
    support = _metric(rec, "answer_support")
    if support is not None and support < 0.5:
        return "unsupported_answer"
    return "other_wrong_answer"


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _pct(values: List[float], q: float) -> Optional[float]:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    idx = min(len(vals) - 1, max(0, int(round(q * (len(vals) - 1)))))
    return vals[idx]


def aggregate(records: List[Dict], with_ci: bool = True) -> Dict:
    ok = [r for r in records if r["status"] == "ok"]
    out: Dict = {"questions": len(records), "ok": len(ok),
                 "success_rate": len(ok) / len(records) if records else None,
                 "error_rate": (len(records) - len(ok)) / len(records) if records else None,
                 "empty_retrieval_rate": M.mean(float(not r.get("n_passages")) for r in ok)}
    auto = {}
    for name in ANSWER_METRICS + RETRIEVAL_METRICS:
        vals = [_metric(r, name) for r in ok]
        vals = [float(v) for v in vals if v is not None]
        if not vals:
            continue
        entry = {"mean": sum(vals) / len(vals), "n": len(vals)}
        if with_ci:
            entry["ci_low"], entry["ci_high"] = M.bootstrap_ci(vals)
        auto[name] = entry
    out["automatic"] = auto
    judged = defaultdict(list)
    for r in ok:
        for k, v in ((r.get("metrics") or {}).get("llm_judged") or {}).items():
            if isinstance(v, (int, float)):
                judged[k].append(float(v))
    if judged:
        out["llm_judged"] = {k: {"mean": sum(v) / len(v), "n": len(v)} for k, v in judged.items()}
    out["human"] = {"verified_questions": sum(1 for r in records if r.get("verified") is True)}
    perf = {}
    for field in ("retrieval_ms", "generation_ms", "total_ms", "n_passages", "context_words",
                  "context_chars", "prompt_tokens", "completion_tokens", "answer_words"):
        vals = [r.get(field) for r in ok if r.get(field) is not None]
        if vals:
            perf[field] = {"mean": statistics.fmean(vals), "median": statistics.median(vals),
                           "p95": _pct(vals, 0.95)}
    out["performance"] = perf
    return out


def significance(records: Dict[str, List[Dict]], pairs: List[tuple]) -> Dict:
    """Paired tests per metric over questions present (status ok) in both systems."""
    by_q = {s: {r["question_id"]: r for r in recs if r["status"] == "ok"} for s, recs in records.items()}
    results = {}
    for metric in SIGNIFICANCE_METRICS:
        family = {}
        for a, b in pairs:
            common = sorted(set(by_q[a]) & set(by_q[b]))
            xa = [_metric(by_q[a][q], metric) for q in common]
            xb = [_metric(by_q[b][q], metric) for q in common]
            xa = [None if v is None else float(v) for v in xa]
            xb = [None if v is None else float(v) for v in xb]
            boot = M.paired_bootstrap(xa, xb)
            perm = M.paired_permutation(xa, xb)
            family[f"{b} vs {a}"] = {**boot, "p_permutation": perm["p_value"]}
        adjusted = M.holm({k: v["p_permutation"] for k, v in family.items()})
        for k, v in family.items():
            v["p_holm"] = adjusted[k]
            if v["n"] < MIN_PAIRS or v["p_holm"] is None:
                v["verdict"] = "too few questions"
            elif v["p_holm"] < 0.05:
                v["verdict"] = "significant"
            else:
                v["verdict"] = "not significant"
        if any(v["n"] for v in family.values()):
            results[metric] = family
    return results


def _comparison_pairs(names: List[str], ablation: Optional[str]) -> List[tuple]:
    if ablation or len(names) != 3:
        return [(names[0], n) for n in names[1:]]  # each variant against the first
    return [(names[0], names[1]), (names[0], names[2]), (names[1], names[2])]


def analyze(run_dir: str, charts: bool = True) -> Dict:
    config, records = load_run(run_dir)
    generated = bool(config["llm"]["generate"])
    systems = [s["name"] for s in config["systems"]]
    retriever_of = {s["name"]: s["retriever"] for s in config["systems"]}

    summary: Dict = {"run": os.path.basename(run_dir.rstrip("/")), "config": config,
                     "generated_answers": generated, "overall": {}, "by_type": {}, "by_language": {}}
    for s in systems:
        recs = records[s]
        summary["overall"][s] = aggregate(recs)
        by_type, by_lang = defaultdict(list), defaultdict(list)
        for r in recs:
            by_type[r.get("question_type")].append(r)
            by_lang[r.get("language")].append(r)
        summary["by_type"][s] = {t: aggregate(v, with_ci=False) for t, v in sorted(by_type.items())}
        summary["by_language"][s] = {lang: aggregate(v, with_ci=False) for lang, v in sorted(by_lang.items())}

    summary["significance"] = significance(records, _comparison_pairs(systems, config.get("ablation")))

    # failures
    fail_rows, counts, examples = [], {}, defaultdict(lambda: defaultdict(list))
    for s in systems:
        c = Counter()
        for r in records[s]:
            cat = classify_failure(r, retriever_of[s], generated)
            if cat is None:
                continue
            c[cat] += 1
            fail_rows.append({
                "system": s, "question_id": r["question_id"], "question_type": r.get("question_type"),
                "category": cat, "question": r.get("question"), "expected_answer": r.get("expected_answer"),
                "answer": r.get("answer", ""), "gold_doc_ids": " ".join(r.get("gold_doc_ids") or []),
                "retrieved_doc_ids": " ".join(str(d) for d in r.get("retrieved_doc_ids") or []),
                "error": r.get("error") or "", "manual_label": "",
            })
            if len(examples[s][cat]) < 3:
                examples[s][cat].append({k: r.get(k) for k in (
                    "question_id", "question", "expected_answer", "answer", "gold_doc_ids",
                    "retrieved", "diagnostics", "error")})
        counts[s] = {cat: c.get(cat, 0) for cat in FAILURE_ORDER}
    summary["failures"] = {"counts": counts, "definitions": FAILURE_HELP}

    _write(run_dir, summary, fail_rows, examples, systems)
    if charts:
        try:
            make_charts(run_dir, summary, systems)
        except ImportError:
            print("matplotlib not installed: charts skipped (pip install matplotlib)")
    return summary


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _fmt(v, digits=4):
    return "" if v is None else round(v, digits)


def _write(run_dir: str, summary: Dict, fail_rows: List[Dict], examples, systems: List[str]) -> None:
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    metric_names = ANSWER_METRICS + RETRIEVAL_METRICS
    perf_fields = ["retrieval_ms", "generation_ms", "total_ms", "n_passages", "context_words", "prompt_tokens",
                   "answer_words"]
    with open(os.path.join(run_dir, "summary_overall.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        header = ["system", "questions", "success_rate", "error_rate", "empty_retrieval_rate"]
        for m in metric_names:
            header += [m, f"{m}_ci_low", f"{m}_ci_high"]
        for p in perf_fields:
            header += [f"{p}_mean", f"{p}_median", f"{p}_p95"]
        w.writerow(header)
        for s in systems:
            o = summary["overall"][s]
            row = [s, o["questions"], _fmt(o["success_rate"]), _fmt(o["error_rate"]),
                   _fmt(o["empty_retrieval_rate"])]
            for m in metric_names:
                e = o["automatic"].get(m, {})
                row += [_fmt(e.get("mean")), _fmt(e.get("ci_low")), _fmt(e.get("ci_high"))]
            for p in perf_fields:
                e = o["performance"].get(p, {})
                row += [_fmt(e.get("mean"), 1), _fmt(e.get("median"), 1), _fmt(e.get("p95"), 1)]
            w.writerow(row)

    for key, fname in (("by_type", "summary_by_type.csv"), ("by_language", "summary_by_language.csv")):
        with open(os.path.join(run_dir, fname), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["system", key[3:], "questions"] + metric_names + ["retrieval_ms_median", "total_ms_median"])
            for s in systems:
                for group, o in summary[key][s].items():
                    w.writerow([s, group, o["questions"]]
                               + [_fmt(o["automatic"].get(m, {}).get("mean")) for m in metric_names]
                               + [_fmt(o["performance"].get("retrieval_ms", {}).get("median"), 1),
                                  _fmt(o["performance"].get("total_ms", {}).get("median"), 1)])

    with open(os.path.join(run_dir, "significance.json"), "w", encoding="utf-8") as f:
        json.dump(summary["significance"], f, ensure_ascii=False, indent=2)
    with open(os.path.join(run_dir, "significance.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "comparison", "n", "mean_difference", "ci_low", "ci_high",
                    "p_bootstrap", "p_permutation", "p_holm", "verdict"])
        for metric, fam in summary["significance"].items():
            for comp, v in fam.items():
                w.writerow([metric, comp, v["n"], _fmt(v["diff"]), _fmt(v["ci_low"]), _fmt(v["ci_high"]),
                            _fmt(v["p_value"]), _fmt(v["p_permutation"]), _fmt(v["p_holm"]), v["verdict"]])

    with open(os.path.join(run_dir, "failures.csv"), "w", encoding="utf-8-sig", newline="") as f:
        fields = ["system", "question_id", "question_type", "category", "question", "expected_answer",
                  "answer", "gold_doc_ids", "retrieved_doc_ids", "error", "manual_label"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(fail_rows)
    with open(os.path.join(run_dir, "failure_examples.json"), "w", encoding="utf-8") as f:
        json.dump({s: dict(v) for s, v in examples.items()}, f, ensure_ascii=False, indent=2)


def print_main_table(summary: Dict) -> None:
    gen = summary["generated_answers"]
    cols = (["answer_correct", "token_f1", "exact_match"] if gen else []) + ["recall@1", "recall@3", "recall@5",
                                                                          "all_gold@3", "mrr", "doc_hit"]
    print(f"\n{'system':24s}" + "".join(f"{c:>15s}" for c in cols) + f"{'total_ms(med)':>15s}")
    for s, o in summary["overall"].items():
        vals = [o["automatic"].get(c, {}).get("mean") for c in cols]
        med = o["performance"].get("total_ms", {}).get("median")
        print(f"{s:24s}" + "".join(f"{'' if v is None else f'{v:.3f}':>15s}" for v in vals)
              + f"{'' if med is None else f'{med:.0f}':>15s}")


# ---------------------------------------------------------------------------
# Charts (static PNGs for the thesis)
# ---------------------------------------------------------------------------

# Categorical slots 1-3 (blue, orange, aqua) of the validated default
# palette, assigned to systems in run order; more systems use slots 4-8.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _grouped_bars(ax, groups, systems, value_fn, err_fn=None, fmt="{:.2f}"):
    import numpy as np
    n = len(systems)
    width = 0.8 / max(n, 1)
    x = np.arange(len(groups))
    for i, s in enumerate(systems):
        vals = [value_fn(s, g) for g in groups]
        heights = [v if v is not None else 0 for v in vals]
        pos = x - 0.4 + width * (i + 0.5)
        bars = ax.bar(pos, heights, width * 0.9, color=SERIES[i % len(SERIES)], label=s,
                      edgecolor="white", linewidth=1)
        if err_fn:
            lows, highs = [], []
            for g, v in zip(groups, vals):
                lo, hi = err_fn(s, g)
                lows.append(max(0, (v or 0) - lo) if lo is not None else 0)
                highs.append(max(0, hi - (v or 0)) if hi is not None else 0)
            ax.errorbar(pos, heights, yerr=[lows, highs], fmt="none", ecolor=TEXT2, elinewidth=1, capsize=2)
        if n <= 4:
            for b, v in zip(bars, vals):
                if v is not None:
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, fmt.format(v),
                            ha="center", va="bottom", fontsize=7, color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, color=TEXT)


def make_charts(run_dir: str, summary: Dict, systems: List[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = os.path.join(run_dir, "charts")
    os.makedirs(out, exist_ok=True)
    gen = summary["generated_answers"]
    overall = summary["overall"]

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(out, name), dpi=200, facecolor="white")
        plt.close(fig)

    # 1. Main comparison with 95% bootstrap CIs
    metrics = (["answer_correct", "token_f1", "exact_match"] if gen else []) + ["recall@1", "recall@5", "mrr", "doc_hit"]
    metrics = [m for m in metrics if any(m in overall[s]["automatic"] for s in systems)]
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(metrics) + 2), 3.8))
    _grouped_bars(ax, metrics, systems,
                  lambda s, m: overall[s]["automatic"].get(m, {}).get("mean"),
                  lambda s, m: (overall[s]["automatic"].get(m, {}).get("ci_low"),
                                overall[s]["automatic"].get(m, {}).get("ci_high")))
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("score (0 to 1)", color=TEXT2, fontsize=9)
    ax.set_title("Answer and retrieval quality, mean with 95% bootstrap CI", color=TEXT, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=len(systems), loc="upper left", bbox_to_anchor=(0, -0.12))
    save(fig, "main_comparison.png")

    # 2. By question type: the headline metric per type
    head = "answer_correct" if gen else "recall@5"
    types = sorted({t for s in systems for t in summary["by_type"][s]})
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(types) + 2), 3.6))
    _grouped_bars(ax, types, systems,
                  lambda s, t: summary["by_type"][s].get(t, {}).get("automatic", {}).get(head, {}).get("mean"))
    ax.set_ylim(0, 1.12)
    ax.set_ylabel(head, color=TEXT2, fontsize=9)
    ax.set_title(f"{head} by question type", color=TEXT, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=len(systems), loc="upper left", bbox_to_anchor=(0, -0.12))
    save(fig, "by_question_type.png")

    # 3. Latency: median retrieval and generation time
    stages = ["retrieval_ms"] + (["generation_ms"] if gen else [])
    fig, ax = plt.subplots(figsize=(6, 3.4))
    _grouped_bars(ax, stages, systems,
                  lambda s, f: overall[s]["performance"].get(f, {}).get("median"), fmt="{:.0f}")
    ax.set_ylabel("median milliseconds per question", color=TEXT2, fontsize=9)
    ax.set_title("Latency (median)", color=TEXT, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=len(systems), loc="upper left", bbox_to_anchor=(0, -0.12))
    save(fig, "latency.png")

    # 4. Failure categories (counts), only categories that occur
    counts = summary["failures"]["counts"]
    cats = [c for c in FAILURE_ORDER if any(counts[s].get(c) for s in systems)]
    if cats:
        fig, ax = plt.subplots(figsize=(7, 0.45 * len(cats) * max(1, len(systems) / 2) + 1.5))
        import numpy as np
        y = np.arange(len(cats))
        h = 0.8 / len(systems)
        for i, s in enumerate(systems):
            vals = [counts[s].get(c, 0) for c in cats]
            ax.barh(y - 0.4 + h * (i + 0.5), vals, h * 0.9, color=SERIES[i % len(SERIES)], label=s,
                    edgecolor="white", linewidth=1)
        ax.set_yticks(y)
        ax.set_yticklabels([c.replace("_", " ") for c in cats], color=TEXT, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("failed questions", color=TEXT2, fontsize=9)
        ax.set_title("Failure categories", color=TEXT, fontsize=11, loc="left")
        from matplotlib.ticker import MaxNLocator
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(axis="x", colors=TEXT2, labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8, ncol=len(systems), loc="upper left", bbox_to_anchor=(0, -0.25))
        save(fig, "failures.png")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--no-charts", action="store_true")
    a = p.parse_args(argv)
    summary = analyze(a.run_dir, charts=not a.no_charts)
    print_main_table(summary)
    print("\nFailure counts:")
    for s, c in summary["failures"]["counts"].items():
        print(f"  {s}: " + ", ".join(f"{k}={v}" for k, v in c.items() if v))


if __name__ == "__main__":
    main()
