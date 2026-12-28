"""
repro_check.py - compare the newest repro-* runs with the original result folders.

    python -m evaluation.repro_check

For each pair, every summary metric of every system must match (to 1e-9).
Prints "same" or "DIFF" with the changed metrics, then a count.
"""
import csv, os, sys
R = "evaluation/results"
PAIRS = {
 "repro-bge-m3-sh-test": "tuned-bge-m3-sh-test-test-20261218-235603",
 "repro-bge-m3-mh-test": "tuned-bge-m3-mh-test-test-20261218-235551",
 "repro-bge-m3-hard75-test": "hardv2ver75-ent-test-test-20261219-230714",
 "repro-bge-m3-llm-norm-cooc-sh-test": "tuned-bge-m3-llm-norm-cooc-sh-test-test-20261218-235702",
 "repro-bge-m3-llm-norm-cooc-mh-test": "tuned-bge-m3-llm-norm-cooc-mh-test-test-20261218-235647",
 "repro-bge-m3-llm-norm-cooc-hard75-test": "hardv2ver75-fact-test-test-20261219-230732",
 "repro-lang-2hop-en-checked": "lang-2hop-en-checked-test-20261221-055400",
 "repro-lang-2hop-mixed-checked": "lang-2hop-mixed-checked-test-20261221-055422",
 "repro-lang-hard75-en-checked": "lang-hard75-en-checked-test-20261221-055411",
 "repro-lang-hard75-mixed-checked": "lang-hard75-mixed-checked-test-20261221-055431",
 "repro-abl-2hop-dev": "abl-2hop-dev-dev-20261221-042529",
 "repro-abl-2hop-test": "abl-2hop-test-20261221-042509",
 "repro-abl-hard75-test": "abl-hard75-test-20261221-042445",
 "repro-b10-ent-hard75": "b10-ent-ver75-test-20261220-013541",
 "repro-b10-fact-hard75": "b10-fact-ver75-test-20261220-013602",
 "repro-rerank-sh-test": "rerankfinal-sh-test-20261229-021537",
 "repro-rerank-mh-test": "rerankfinal-mh-test-20261229-021659",
 "repro-rerank-hard75-test": "rerankfinal-hard75-test-20261229-021725",
 "repro-xling-2hop-en": "xlingfinal-2hop-en-test-20261229-022143",
 "repro-xling-2hop-mixed": "xlingfinal-2hop-mixed-test-20261229-022152",
 "repro-xling-hard75-en": "xlingfinal-hard75-en-test-20261229-022201",
 "repro-xling-hard75-mixed": "xlingfinal-hard75-mixed-test-20261229-022214",
}
M = ["recall@1", "recall@3", "recall@5", "all_gold@3", "all_gold@5", "mrr", "doc_hit"]
def load(d):
    return {r["system"]: r for r in csv.DictReader(open(os.path.join(d, "summary_overall.csv"), encoding="utf-8-sig"))}
same = diff = missing = 0
for prefix, orig in PAIRS.items():
    found = sorted(x for x in os.listdir(R) if x.startswith(prefix + "-") and os.path.isdir(os.path.join(R, x)))
    if not found:
        print(f"MISSING {prefix}"); missing += 1; continue
    a, b = load(os.path.join(R, orig)), load(os.path.join(R, found[-1]))
    bad = []
    for s in a:
        for m in M:
            if m in a[s] and s in b and abs(float(a[s][m]) - float(b[s].get(m, "nan"))) > 1e-9:
                bad.append(f"{s}.{m} {float(a[s][m]):.3f}->{float(b[s][m]):.3f}")
        if s not in b: bad.append(f"{s} missing")
    if bad: diff += 1; print(f"DIFF {prefix}: " + "; ".join(bad[:8]))
    else: same += 1; print(f"same {prefix} ({found[-1]})")
print(f"\n{same} identical, {diff} different, {missing} missing")
