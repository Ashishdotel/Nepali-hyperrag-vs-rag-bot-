"""Evaluation metrics for HyperNepaliRAG.

Three kinds of metric are kept apart everywhere (record keys and reports):

automatic      computed from strings and ids, no model involved
               answer:    exact_match, token_f1, contains_gold, refusal_correct,
                          answer_support (share of answer tokens found in the
                          retrieved context; a faithfulness proxy, not a judge)
               retrieval: recall@k, precision@k, mrr, doc_hit (all gold
                          documents retrieved), evidence_hit (share of gold
                          evidence sentences present in the retrieved text)
llm_judged     produced by a separate judge model (see judge.py); optional
human          the dataset's verified flag and manual review labels

Nepali text is normalised with nepali_text.normalize_for_match: NFC, Latin
lower-cased, punctuation removed by Unicode category (the danda included),
vowel signs and virama untouched.
"""

import math
import random
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from backend.services.nepali_text import compact, normalize_for_match

REFUSAL_MARKERS = [
    "मलाई थाहा छैन", "थाहा छैन", "जानकारी छैन", "उल्लेख छैन", "पाइँदैन", "पाइदैन",
    "i don't know", "i do not know", "not mentioned", "not in the context",
]


# ---------------------------------------------------------------------------
# Answer metrics
# ---------------------------------------------------------------------------

def is_refusal(answer: str) -> bool:
    a = normalize_for_match(answer)
    return any(normalize_for_match(m) in a for m in REFUSAL_MARKERS)


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_for_match(prediction) == normalize_for_match(gold))


def token_f1(prediction: str, gold: str) -> float:
    p, g = normalize_for_match(prediction).split(), normalize_for_match(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def contains_gold(prediction: str, gold: str) -> float:
    g = normalize_for_match(gold)
    return float(bool(g) and g in normalize_for_match(prediction))


def best_over_aliases(fn, prediction: str, gold: str, aliases: Iterable[str] = ()) -> float:
    return max(fn(prediction, a) for a in [gold] + [x for x in aliases if x])


def answer_support(prediction: str, context: str) -> Optional[float]:
    """Share of the answer's tokens that occur in the retrieved context."""
    tokens = normalize_for_match(prediction).split()
    if not tokens:
        return None
    ctx = set(normalize_for_match(context).split())
    return sum(1 for t in tokens if t in ctx) / len(tokens)


def answer_metrics(prediction: str, question: Dict, context: str) -> Dict:
    gold = question["expected_answer"]
    aliases = question.get("answer_aliases") or []
    refused = is_refusal(prediction)
    if question.get("question_type") == "unanswerable":
        correct = float(refused)
        return {"exact_match": correct, "token_f1": correct, "contains_gold": correct,
                "refused": refused, "refusal_correct": correct, "answer_correct": correct,
                "answer_support": None}
    em = best_over_aliases(exact_match, prediction, gold, aliases)
    f1 = best_over_aliases(token_f1, prediction, gold, aliases)
    cg = best_over_aliases(contains_gold, prediction, gold, aliases)
    return {
        "exact_match": em,
        "token_f1": round(f1, 4),
        "contains_gold": cg,
        "refused": refused,
        "refusal_correct": None,
        # automatic correctness: the gold answer (or an alias) is in the reply
        # and the reply is not a refusal
        "answer_correct": float(cg == 1.0 and not refused),
        "answer_support": None if refused else answer_support(prediction, context),
    }


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------

def retrieval_metrics(retrieved_doc_ids: Sequence[str], retrieved_texts: Sequence[str],
                      question: Dict, ks: Sequence[int] = (1, 3, 5)) -> Dict:
    """Document-level metrics; passages are mapped to their doc_id.

    recall@k     share of gold documents among the first k passages
    precision@k  share of the first k passages that come from a gold document
    mrr          1 / rank of the first passage from a gold document
    all_gold@k   1 if every gold document is among the first k passages
                 (for multi-hop: all hops found within a small budget)
    doc_hit      1 if every gold document is among the retrieved passages
    evidence_hit share of gold evidence sentences found in the retrieved text
    Unanswerable questions have no gold documents; their retrieval metrics
    are None and they are left out of retrieval averages.
    """
    gold = list(dict.fromkeys(question.get("supporting_document_ids") or []))
    out: Dict = {"retrieved": len(retrieved_doc_ids), "empty_retrieval": len(retrieved_doc_ids) == 0}
    if not gold:
        for k in ks:
            out[f"recall@{k}"] = None
            out[f"precision@{k}"] = None
            out[f"all_gold@{k}"] = None
        out.update({"mrr": None, "doc_hit": None, "evidence_hit": None, "gold_rank": None})
        return out
    gold_set = set(gold)
    for k in ks:
        top = list(retrieved_doc_ids[:k])
        out[f"recall@{k}"] = len(gold_set & set(top)) / len(gold_set)
        out[f"precision@{k}"] = (sum(1 for d in top if d in gold_set) / k) if k else None
        out[f"all_gold@{k}"] = float(gold_set <= set(top))
    first = next((i for i, d in enumerate(retrieved_doc_ids, start=1) if d in gold_set), None)
    out["gold_rank"] = first
    out["mrr"] = 1.0 / first if first else 0.0
    out["doc_hit"] = float(gold_set <= set(retrieved_doc_ids))
    joined = compact(" ".join(retrieved_texts))
    evidence = [e.get("text", "") for e in question.get("supporting_evidence") or [] if e.get("text")]
    out["evidence_hit"] = (sum(1 for e in evidence if compact(e) in joined) / len(evidence)
                           if evidence else None)
    return out


# ---------------------------------------------------------------------------
# Aggregation and statistics
# ---------------------------------------------------------------------------

def mean(values: Iterable) -> Optional[float]:
    vals = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(vals) / len(vals) if vals else None


def bootstrap_ci(values: Sequence[float], n_resamples: int = 2000, seed: int = 42,
                 alpha: float = 0.05) -> Tuple[Optional[float], Optional[float]]:
    vals = [v for v in values if v is not None]
    if len(vals) < 2:
        return None, None
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    return means[int(alpha / 2 * n_resamples)], means[int((1 - alpha / 2) * n_resamples) - 1]


def paired_bootstrap(a: Sequence[Optional[float]], b: Sequence[Optional[float]],
                     n_resamples: int = 10000, seed: int = 42, alpha: float = 0.05) -> Dict:
    """Paired bootstrap of mean(b - a) over questions both systems answered.

    Returns the observed difference, a (1 - alpha) confidence interval and
    a two-sided p-value (share of resampled differences on the other side
    of zero, doubled).
    """
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    n = len(pairs)
    if n < 2:
        return {"n": n, "diff": None, "ci_low": None, "ci_high": None, "p_value": None}
    diffs = [y - x for x, y in pairs]
    observed = sum(diffs) / n
    rng = random.Random(seed)
    samples = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    low = samples[int(alpha / 2 * n_resamples)]
    high = samples[int((1 - alpha / 2) * n_resamples) - 1]
    if observed == 0 and all(d == 0 for d in diffs):
        p = 1.0
    else:
        below = sum(1 for s in samples if s <= 0) / n_resamples
        above = sum(1 for s in samples if s >= 0) / n_resamples
        p = min(1.0, 2 * min(below, above))
    return {"n": n, "diff": observed, "ci_low": low, "ci_high": high, "p_value": p}


def paired_permutation(a: Sequence[Optional[float]], b: Sequence[Optional[float]],
                       n_resamples: int = 10000, seed: int = 42) -> Dict:
    """Paired sign-flip permutation test on mean(b - a); two-sided p-value."""
    diffs = [y - x for x, y in zip(a, b) if x is not None and y is not None]
    n = len(diffs)
    if n < 2:
        return {"n": n, "p_value": None}
    observed = abs(sum(diffs) / n)
    if observed == 0:
        return {"n": n, "p_value": 1.0}
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_resamples):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs) / n
        if abs(s) >= observed - 1e-12:
            extreme += 1
    return {"n": n, "p_value": (extreme + 1) / (n_resamples + 1)}


def holm(p_values: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """Holm–Bonferroni adjusted p-values for a family of comparisons."""
    items = sorted(((k, p) for k, p in p_values.items() if p is not None), key=lambda kv: kv[1])
    m = len(items)
    adjusted, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[k] = running
    for k, p in p_values.items():
        adjusted.setdefault(k, None)
    return adjusted
