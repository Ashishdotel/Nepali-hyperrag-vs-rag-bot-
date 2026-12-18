"""Tune the retrieval settings of each system on the DEV split only.

    python -m evaluation.tune_dev --index bge-m3

Every system gets its own small grid, at the same passage budget:
    rag       lexical rerank on/off
    hyperrag  entity_weight x expand_limit x hops
    hybrid    fusion (RRF / weighted 0.3, 0.5, 0.7) x candidate pool, on
              the graph settings chosen for hyperrag
Objective (fixed before any run): mean of multi-hop dev recall@3 and
single-hop dev recall@3; ties go to higher multi-hop MRR, then to the
earlier (simpler) config in the grid. The test split is never loaded.

Writes evaluation/results/tune-<index>-<time>/grid.csv and systems.json;
pass systems.json to run_eval with --systems-config for the one test run.
"""

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.config import settings  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")


def grids(budget: int):
    rag = [{"name": "rag", "retriever": "vector", "k": budget, "rerank": r} for r in ("none", "lexical")]
    hyp = []
    for ew in (0.0, 0.3, 0.6, 1.0):
        for lim in (0, 1, 2, 3):
            for hops in ((1,) if lim == 0 else (1, 2)):
                hyp.append({"name": "hyperrag", "retriever": "hypergraph", "seed_k": max(budget - lim, 1),
                            "hops": hops, "expand_limit": lim, "passages": budget, "entity_weight": ew})
    return rag, hyp


def hybrid_grid(budget: int, graph_cfg: dict):
    out = []
    for method, w in (("rrf", 0.5), ("weighted", 0.3), ("weighted", 0.5), ("weighted", 0.7)):
        for cand in (budget, 2 * budget):
            out.append({"name": "hybrid", "retriever": "hybrid", "k": budget, "candidates": cand,
                        "method": method, "vector_weight": w, "seed_k": graph_cfg["seed_k"],
                        "hops": graph_cfg["hops"], "expand_limit": graph_cfg["expand_limit"],
                        "entity_weight": graph_cfg["entity_weight"]})
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", required=True)
    p.add_argument("--multihop", default=os.path.join(HERE, "datasets", "multihop_drafts.json"))
    p.add_argument("--singlehop", default=os.path.join(HERE, "datasets", "nepali_qa.json"))
    p.add_argument("--singlehop-limit", type=int, default=200)
    p.add_argument("--budget", type=int, default=5)
    a = p.parse_args(argv)

    from backend.services import hybrid_retrieval as hr
    from backend.services import rag_service
    from evaluation import experiment
    from evaluation import metrics as M
    from evaluation.dataset import load_json, select_questions

    store = os.path.join(settings.eval_store_dir, a.index)
    with open(os.path.join(store, "index_stats.json"), encoding="utf-8") as f:
        index_stats = json.load(f)
    settings.rag_embedding_model = index_stats["config"]["embedding_model"]
    rag_service.load_store(store)
    graph = hr.load_graph(store)

    sets = {
        "mh": select_questions(load_json(a.multihop), split="dev", verified_only=True),
        "sh": select_questions(load_json(a.singlehop), split="dev", verified_only=False)[: a.singlehop_limit],
    }
    for name, qs in sets.items():
        assert all(q.get("split") == "dev" for q in qs), "tuning must use dev questions only"
        sets[name] = [q for q in qs if q.get("supporting_document_ids")]
    print({k: len(v) for k, v in sets.items()}, "dev questions")
    vecs = {k: rag_service.embed_texts([q["question"] for q in v]) for k, v in sets.items()}

    def score(system):
        row = {}
        for name, qs in sets.items():
            agg = {}
            for q, v in zip(qs, vecs[name]):
                passages = experiment.retrieve(system, q["question"], store, v, graph)
                m = M.retrieval_metrics([x.get("doc_id") for x in passages],
                                        [x.get("text", "") for x in passages], q)
                for key in ("recall@1", "recall@3", "recall@5", "all_gold@3", "mrr", "doc_hit"):
                    agg.setdefault(key, []).append(m[key])
            for key, vals in agg.items():
                row[f"{name}_{key}"] = round(sum(vals) / len(vals), 4)
        row["objective"] = round((row["mh_recall@3"] + row["sh_recall@3"]) / 2, 4)
        return row

    def best(rows):
        # max objective, then multi-hop MRR; the first config wins remaining ties
        return max(enumerate(rows), key=lambda t: (t[1]["objective"], t[1]["mh_mrr"], -t[0]))[1]

    rag_grid, hyp_grid = grids(a.budget)
    rows = []
    t0 = time.perf_counter()
    for group in (rag_grid, hyp_grid):
        for s in group:
            rows.append({"system": s["name"], "config": json.dumps({k: v for k, v in s.items() if k != "name"}),
                         **score(s)})
    best_rag = best([r for r in rows if r["system"] == "rag"])
    best_hyp = best([r for r in rows if r["system"] == "hyperrag"])
    hyp_cfg = json.loads(best_hyp["config"])
    for s in hybrid_grid(a.budget, hyp_cfg):
        rows.append({"system": s["name"], "config": json.dumps({k: v for k, v in s.items() if k != "name"}),
                     **score(s)})
    best_hyb = best([r for r in rows if r["system"] == "hybrid"])
    print(f"{len(rows)} configs in {time.perf_counter() - t0:.0f}s")

    out = os.path.join(RESULTS_DIR, f"tune-{a.index}-{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(out)
    with open(os.path.join(out, "grid.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    chosen = [dict(json.loads(r["config"]), name=n) for n, r in
              (("rag", best_rag), ("hyperrag", best_hyp), ("hybrid", best_hyb))]
    with open(os.path.join(out, "systems.json"), "w", encoding="utf-8") as f:
        json.dump({"index": a.index, "index_version": index_stats["index_version"], "budget": a.budget,
                   "objective": "mean(mh dev recall@3, sh dev recall@3)",
                   "dev_questions": {k: [q["question_id"] for q in v] for k, v in sets.items()},
                   "systems": chosen,
                   "dev_scores": {n: r for n, r in (("rag", best_rag), ("hyperrag", best_hyp),
                                                    ("hybrid", best_hyb))}}, f, ensure_ascii=False, indent=2)
    for n, r in (("rag", best_rag), ("hyperrag", best_hyp), ("hybrid", best_hyb)):
        print(n, r["config"], {k: r[k] for k in ("objective", "mh_recall@3", "mh_all_gold@3", "mh_mrr",
                                                 "sh_recall@3", "sh_mrr")})
    print(f"Written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
