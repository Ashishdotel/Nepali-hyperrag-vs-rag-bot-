"""
power_analysis.py - how many paired questions a comparison would need.

    python -m evaluation.power_analysis RUN [RUN ...] [--metrics recall@5 all_gold@5 mrr]
                                        [--power 0.8] [--alpha 0.05] [--comparisons 2]

For every system against the baseline (rag): the observed mean paired
difference d, the standard deviation s of the per-question differences, the
approximate power of the current sample, and the number of questions n needed
to detect a difference of size d with the given power, using the normal
approximation for a paired two-sided test at alpha / comparisons (the
Bonferroni bound for the smallest Holm-adjusted p), and the smallest
difference the current sample could detect with that power:

    n = ((z_(1 - a/2) + z_power) * s / |d|)^2        mde = (z_(1 - a/2) + z_power) * s / sqrt(n)

The observed d is used as the effect size, so n answers "how many questions
would make a difference this large detectable", not "is there a difference".
Prints Markdown; writes nothing.
"""

import argparse
import math
import os
import sys
from statistics import NormalDist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.analyze_results import load_run  # noqa: E402
from evaluation.subset_report import _vals  # noqa: E402

Z = NormalDist()


def required_n(d: float, s: float, alpha: float, power: float) -> float:
    if d == 0:
        return math.inf
    if s == 0:
        return 2.0
    return ((Z.inv_cdf(1 - alpha / 2) + Z.inv_cdf(power)) * s / abs(d)) ** 2


def achieved_power(d: float, s: float, n: int, alpha: float) -> float:
    if n < 2 or s == 0:
        return 1.0 if d else 0.0
    shift = abs(d) / (s / math.sqrt(n))
    zc = Z.inv_cdf(1 - alpha / 2)
    return (1 - Z.cdf(zc - shift)) + Z.cdf(-zc - shift)


def analyse(run_dir, metrics, baseline="rag", alpha=0.05, power=0.8, comparisons=2):
    _, records = load_run(run_dir)
    by = {s: {r["question_id"]: r for r in recs if r.get("status") == "ok"} for s, recs in records.items()}
    rows = []
    a = alpha / comparisons
    for metric in metrics:
        for system in by:
            if system == baseline:
                continue
            qids = sorted(set(by[baseline]) & set(by[system]))
            pairs = [(x, y) for x, y in zip(_vals(by[baseline], qids, metric), _vals(by[system], qids, metric))
                     if x is not None and y is not None]
            n = len(pairs)
            if n < 2:
                continue
            diffs = [y - x for x, y in pairs]
            d = sum(diffs) / n
            s = math.sqrt(sum((v - d) ** 2 for v in diffs) / (n - 1))
            rows.append({"metric": metric, "system": system, "n": n, "d": d, "s": s,
                         "power_now": achieved_power(d, s, n, a), "n_needed": required_n(d, s, a, power),
                         "mde": (Z.inv_cdf(1 - a / 2) + Z.inv_cdf(power)) * s / math.sqrt(n)})
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--metrics", nargs="+", default=["recall@5", "all_gold@5", "mrr"])
    p.add_argument("--baseline", default="rag")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--power", type=float, default=0.8)
    p.add_argument("--comparisons", type=int, default=2)
    a = p.parse_args(argv)
    print(f"Power {a.power:.0%}, two-sided alpha {a.alpha} / {a.comparisons} comparisons "
          f"(normal approximation, observed difference as effect size)\n")
    for run in a.runs:
        print(f"Run `{os.path.basename(run.rstrip('/'))}`\n")
        print("| Metric | Comparison | n | diff | SD of diff | power now | n for target power | detectable diff now |")
        print("|---|---|---|---|---|---|---|---|")
        for r in analyse(run, a.metrics, a.baseline, a.alpha, a.power, a.comparisons):
            need = "never (diff = 0)" if math.isinf(r["n_needed"]) else f"{math.ceil(r['n_needed'])}"
            print(f"| {r['metric']} | {r['system']} vs {a.baseline} | {r['n']} | {r['d']:+.3f} | {r['s']:.3f} "
                  f"| {r['power_now']:.2f} | {need} | {r['mde']:.3f} |")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
