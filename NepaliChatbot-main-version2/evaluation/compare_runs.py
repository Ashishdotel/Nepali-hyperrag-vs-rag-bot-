"""
compare_runs.py - the same questions in another form (e.g. English or code-mixed
versions), compared with the base run, system by system.

    python -m evaluation.compare_runs BASE_RUN OTHER_RUN [OTHER_RUN ...]

Questions are paired by question_id. For every system and metric: mean in the
base run, mean in each other run, the difference with a paired bootstrap 95% CI,
and a paired permutation p-value; Holm correction per metric over all
(other run x system) comparisons. Also reports, for hypergraph systems, the
share of questions where the gazetteer found a query entity (graph seeding).
Prints Markdown; writes nothing.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import metrics as M  # noqa: E402
from evaluation.analyze_results import load_run  # noqa: E402
from evaluation.subset_report import _vals  # noqa: E402

METRICS = ["recall@3", "recall@5", "all_gold@5", "mrr"]


def _fmt(x, d=3):
    return "-" if x is None else f"{x:.{d}f}"


def compare(base_dir, other_dirs):
    _, base = load_run(base_dir)
    others = [(os.path.basename(d.rstrip("/\\")), load_run(d)[1]) for d in other_dirs]
    lines = [f"Base: `{os.path.basename(base_dir.rstrip('/'))}`", ""]
    for metric in METRICS:
        rows, pvals = [], {}
        for oname, orecs in others:
            for system, recs in base.items():
                if system not in orecs:
                    continue
                b = {r["question_id"]: r for r in recs}
                o = {r["question_id"]: r for r in orecs[system]}
                qids = sorted(set(b) & set(o))
                vb, vo = _vals(b, qids, metric), _vals(o, qids, metric)
                bs = M.paired_bootstrap(vb, vo)
                pp = M.paired_permutation(vb, vo)
                key = f"{oname}|{system}"
                pvals[key] = pp["p_value"]
                rows.append((key, oname, system, len(qids), M.mean(vb), M.mean(vo), bs))
        adj = M.holm(pvals)
        lines += [f"**{metric}**", "",
                  "| Run | System | n | base | other | diff [95% CI] | p | p_Holm |",
                  "|---|---|---|---|---|---|---|---|"]
        for key, oname, system, n, mb, mo, bs in rows:
            lines.append(f"| {oname} | {system} | {n} | {_fmt(mb)} | {_fmt(mo)} | "
                         f"{_fmt(bs['diff'])} [{_fmt(bs['ci_low'])}, {_fmt(bs['ci_high'])}] | "
                         f"{_fmt(pvals[key])} | {_fmt(adj[key])} |")
        lines.append("")
    lines += ["**Graph seeding: questions in which the gazetteer found at least one query entity "
              "(the base run restricted to the same questions)**", "",
              "| Run | n | share | base share | mean entities | base mean |", "|---|---|---|---|---|---|"]

    def seeds(recs, qids):
        rs = [r for r in next(iter(recs.values())) if r["question_id"] in qids]
        ents = [(r.get("diagnostics") or {}).get("query_entities") or [] for r in rs]
        n = max(len(ents), 1)
        return len(ents), sum(1 for e in ents if e) / n, sum(len(e) for e in ents) / n

    for oname, orecs in others:
        qids = {r["question_id"] for r in next(iter(orecs.values()))}
        n, share, ment = seeds(orecs, qids)
        _, bshare, bment = seeds(base, qids)
        lines.append(f"| {oname} | {n} | {share:.2f} | {bshare:.2f} | {ment:.2f} | {bment:.2f} |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("base")
    p.add_argument("others", nargs="+")
    a = p.parse_args(argv)
    print(compare(a.base, a.others))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
