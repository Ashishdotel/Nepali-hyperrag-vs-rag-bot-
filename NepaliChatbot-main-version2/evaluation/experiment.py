"""Run RAG, HyperRAG and Hybrid RAG on the same questions under the same conditions.

Fixed for every system in a run: the experiment index (same chunks, same
embeddings, same graph), the query embedding (computed once per question),
the answer prompt (evaluation/prompts.py), the LLM and its settings
(llm.generate: temperature, seed, max tokens) and the passage budget.

A "system" is a small dict, for example
    {"name": "rag", "retriever": "vector", "k": 5}
    {"name": "hyperrag", "retriever": "hypergraph", "seed_k": 3, "hops": 1,
     "expand_limit": 2, "passages": 5}
    {"name": "hybrid", "retriever": "hybrid", "k": 5, "candidates": 5,
     "method": "rrf", "seed_k": 3, "hops": 1, "expand_limit": 2}

Each (question, system) pair produces one record, also when it fails: the
error is stored with status "error", nothing is skipped silently.

Iterative retrieval (off unless a system has an "iterative" entry):
    {"name": "hybrid-iter", "retriever": "hybrid", ..., "iterative":
     {"read": "llm", "keep": 3, "query": "next"}}
Round 1 is the system's normal retrieval. A reader then looks at the top
passages and names what is still missing (the bridge): "llm" asks the same
generator model (same temperature and seed) for a short follow-up query;
"entities" uses graph entities named in the passages but not in the
question, skipping hubs. Round 2 retrieves for that query with the same
retriever. The prompt still gets the same passage budget: the first "keep"
passages of round 1, then new passages of round 2, then the rest of round 1.
"query": "next" searches the follow-up alone, "question+next" appends it to
the question. Because the budget does not change, iterative and plain runs
are compared at the same context size.
"""

import json
import os
import re
import platform
import subprocess
import time
from typing import Callable, Dict, List, Optional

from backend.config import settings
from backend.services import hybrid_retrieval as hr
from backend.services import rag_service
from evaluation import metrics as M
from evaluation import prompts

KS = (1, 3, 5)
DEEP_K = 20  # diagnostic depth used to tell "not retrieved" from "ranked too low"


def main_systems(budget: int = 5, expand_limit: int = 2, hops: int = 1, fusion: str = "rrf") -> List[Dict]:
    """The headline comparison: three systems with the same passage budget."""
    seed_k = max(budget - expand_limit, 1)
    return [
        {"name": "rag", "retriever": "vector", "k": budget},
        {"name": "hyperrag", "retriever": "hypergraph", "seed_k": seed_k, "hops": hops,
         "expand_limit": expand_limit, "passages": budget},
        {"name": "hybrid", "retriever": "hybrid", "k": budget, "candidates": budget, "method": fusion,
         "seed_k": seed_k, "hops": hops, "expand_limit": expand_limit},
    ]


def ablation_systems(name: str, budget: int = 5) -> List[Dict]:
    """Separate experiments, one variable at a time (run them on the dev split)."""
    seed = lambda e: max(budget - e, 1)  # noqa: E731
    if name == "expansion":       # HyperRAG with and without graph expansion
        return [{"name": "hyperrag-no-expansion", "retriever": "hypergraph", "seed_k": budget, "hops": 0,
                 "expand_limit": 0, "passages": budget},
                {"name": "hyperrag-expansion", "retriever": "hypergraph", "seed_k": seed(2), "hops": 1,
                 "expand_limit": 2, "passages": budget}]
    if name == "hops":
        return [{"name": f"hyperrag-hops{h}", "retriever": "hypergraph", "seed_k": seed(2) if h else budget,
                 "hops": h, "expand_limit": 2 if h else 0, "passages": budget} for h in (0, 1, 2)]
    if name == "expand-limit":
        return [{"name": f"hyperrag-limit{n}", "retriever": "hypergraph", "seed_k": seed(n), "hops": 1,
                 "expand_limit": n, "passages": budget} for n in (1, 2, 4)]
    if name == "seeds":           # seed passages 2/4/6, two expansions each
        return [{"name": f"hyperrag-seeds{s}", "retriever": "hypergraph", "seed_k": s, "hops": 1,
                 "expand_limit": 2, "passages": s + 2} for s in (2, 4, 6)]
    if name == "fusion":          # RRF versus weighted fusion
        out = [{"name": "hybrid-rrf", "retriever": "hybrid", "k": budget, "candidates": budget,
                "method": "rrf", "seed_k": seed(2), "hops": 1, "expand_limit": 2}]
        for w in (0.3, 0.5, 0.7):
            out.append({"name": f"hybrid-weighted{w}", "retriever": "hybrid", "k": budget, "candidates": budget,
                        "method": "weighted", "vector_weight": w, "seed_k": seed(2), "hops": 1,
                        "expand_limit": 2})
        return out
    if name == "rerank":
        return [{"name": "rag", "retriever": "vector", "k": budget},
                {"name": "rag-rerank", "retriever": "vector", "k": budget, "rerank": "lexical"}]
    if name == "topk":
        out = []
        for k in (3, 5, 8):
            out += [dict(s, name=f"{s['name']}@{k}") for s in main_systems(budget=k, expand_limit=min(2, k - 1))]
        return out
    raise ValueError(f"unknown ablation '{name}'")


ABLATIONS = ("expansion", "hops", "expand-limit", "seeds", "fusion", "rerank", "topk")


def retrieve(system: Dict, question: str, store_dir: str, query_vector, graph, deep: bool = False) -> List[Dict]:
    """Run one system's retriever. deep=True widens the budget for diagnostics."""
    r = system["retriever"]
    if r == "vector":
        return hr.retrieve_vector(question, k=DEEP_K if deep else system["k"], store_dir=store_dir,
                                  query_vector=query_vector[None, :], rerank=system.get("rerank", "none"))
    if r == "hypergraph":
        passages = DEEP_K if deep else system["passages"]
        seed_k = DEEP_K - system["expand_limit"] if deep else system["seed_k"]
        return hr.retrieve_hypergraph(question, top_k=max(seed_k, 1), hops=system["hops"],
                                      expand_limit=system["expand_limit"], passages=passages,
                                      store_dir=store_dir, query_vector=query_vector, graph=graph,
                                      entity_weight=system.get("entity_weight"), xling=system.get("xling"),
                                      rerank="none" if deep else system.get("rerank", "none"))
    if r == "hybrid":
        k = DEEP_K if deep else system["k"]
        return hr.retrieve_hybrid(question, k=k, store_dir=store_dir, query_vector=query_vector,
                                  method=system.get("method", "rrf"), rrf_k=system.get("rrf_k", 60),
                                  vector_weight=system.get("vector_weight", 0.5),
                                  candidates=k if deep else system.get("candidates", k), graph=graph,
                                  hops=system["hops"], expand_limit=system["expand_limit"],
                                  seed_k=(k - system["expand_limit"]) if deep else system["seed_k"],
                                  entity_weight=system.get("entity_weight"), xling=system.get("xling"),
                                  rerank="none" if deep else system.get("rerank", "none"))
    raise ValueError(f"unknown retriever {r}")


READ_PROMPT = """A search system is answering a Nepali question that needs several documents.

Question: {question}

Passages found so far:
{passages}

Which person, place, thing or event must still be looked up to answer the question?
Reply with JSON only: {{"next_query": "<a short Nepali search query for it>"}}"""

ITERATIVE_DEFAULTS = {"read": "llm", "keep": 3, "query": "next", "read_passages": 3,
                      "max_entities": 3, "max_degree": 50}


def budget_of(system: Dict) -> int:
    return system.get("passages") or system.get("k") or 5


def follow_up_query(question: str, passages: List[Dict], cfg: Dict, graph=None,
                    reader: Optional[Callable[..., Dict]] = None) -> Dict:
    """Read round-1 passages and return {"next_query", ...} for round 2."""
    top = passages[: cfg["read_passages"]]
    if cfg["read"] == "llm":
        if reader is None:
            from backend import llm
            reader = llm.generate
        prompt = READ_PROMPT.format(question=question, passages=prompts.format_passages(top))
        t0 = time.perf_counter()
        out = reader(prompt, json_mode=True, max_tokens=64)
        try:
            nq = str(json.loads(out.get("text") or "{}").get("next_query", ""))
        except json.JSONDecodeError:
            nq = ""
        return {"next_query": re.sub(r"\s+", " ", nq).strip(),
                "reader_ms": round((time.perf_counter() - t0) * 1000, 1)}
    if cfg["read"] == "entities":
        if graph is None or not graph.nodes:
            return {"next_query": "", "entities": []}
        in_question = set(graph.query_entities(question))
        index = graph._index()
        picked = []
        for p in top:
            for e in graph.query_entities(p.get("text", "")):
                if e in in_question or e in picked or len(index.get(e, [])) > cfg["max_degree"]:
                    continue
                picked.append(e)
        picked = picked[: cfg["max_entities"]]
        labels = [graph.nodes[e].get("label", e) for e in picked]
        return {"next_query": " ".join(labels), "entities": labels}
    raise ValueError(f"unknown iterative reader '{cfg['read']}'")


def merge_rounds(first: List[Dict], second: List[Dict], budget: int, keep: int) -> List[Dict]:
    """Top `keep` of round 1, then new passages of round 2, then the rest of round 1."""
    out, seen = [], set()
    for p, rnd in [(p, 1) for p in first[:keep]] + [(p, 2) for p in second] + [(p, 1) for p in first[keep:]]:
        if len(out) >= budget:
            break
        key = hr.passage_key(p)
        if key in seen:
            continue
        seen.add(key)
        out.append(dict(p, rank=len(out) + 1, round=rnd))
    return out


def retrieve_iterative(system: Dict, question: str, store_dir: str, query_vector, graph,
                       embed: Callable, reader: Optional[Callable[..., Dict]] = None):
    """Two-round retrieval for a system with an "iterative" entry; returns (passages, info)."""
    cfg = dict(ITERATIVE_DEFAULTS, **system["iterative"])
    base = {k: v for k, v in system.items() if k != "iterative"}
    first = retrieve(base, question, store_dir, query_vector, graph)
    info = follow_up_query(question, first, cfg, graph, reader)
    info.update({"read": cfg["read"], "query_mode": cfg["query"], "keep": cfg["keep"]})
    if not info["next_query"]:
        info["new_passages"] = 0
        return first, info
    q2 = info["next_query"] if cfg["query"] == "next" else f"{question} {info['next_query']}"
    second = retrieve(base, q2, store_dir, embed([q2])[0], graph)
    passages = merge_rounds(first, second, budget_of(system), cfg["keep"])
    info["new_passages"] = sum(1 for p in passages if p.get("round") == 2)
    return passages, info


def with_iterative(systems: List[Dict], read: str = "llm", keep: int = 3, query: str = "next") -> List[Dict]:
    """Copies of the systems with iterative retrieval on (names get an -iter suffix)."""
    return [dict(s, name=f"{s['name']}-iter", iterative={"read": read, "keep": keep, "query": query})
            for s in systems]


def _passage_summary(p: Dict) -> Dict:
    keep = ("rank", "doc_id", "title", "chunk_key", "score", "found_by", "vector_rank", "graph_rank",
            "expanded", "hop", "via", "round")
    out = {k: p.get(k) for k in keep if p.get(k) is not None}
    if p.get("facts"):
        out["facts"] = [{"kind": f.get("kind"), "relation": f.get("relation"), "text": f.get("text"),
                         "entities": f.get("entities")} for f in p["facts"][:3]]
    return out


def evaluate_question(q: Dict, systems: List[Dict], store_dir: str, graph,
                      generate: Optional[Callable[..., Dict]], embed: Callable, diagnostics: bool = True,
                      reader: Optional[Callable[..., Dict]] = None) -> List[Dict]:
    """All systems on one question; returns one record per system."""
    records = []
    t0 = time.perf_counter()
    try:
        qvec = embed([q["question"]])[0]
        embed_ms = (time.perf_counter() - t0) * 1000
        embed_error = None
    except Exception as exc:  # noqa: BLE001
        qvec, embed_ms, embed_error = None, None, f"{type(exc).__name__}: {exc}"
    gold_docs = set(q.get("supporting_document_ids") or [])
    q_entities = graph.query_entities(q["question"]) if graph is not None and graph.nodes else []
    gold_has_edges = None
    if graph is not None and gold_docs:
        docs_with_edges = {e.get("doc_id") for e in graph.hyperedges}
        gold_has_edges = all(d in docs_with_edges for d in gold_docs)

    for system in systems:
        rec = {
            "question_id": q["question_id"], "system": system["name"], "question": q["question"],
            "question_type": q.get("question_type"), "language": q.get("language"),
            "split": q.get("split"), "verified": q.get("verified"), "expected_answer": q["expected_answer"],
            "gold_doc_ids": sorted(gold_docs), "status": "ok", "error": None,
        }
        try:
            if embed_error:
                raise RuntimeError(f"query embedding failed: {embed_error}")
            t1 = time.perf_counter()
            if system.get("iterative"):
                passages, rec["iterative"] = retrieve_iterative(system, q["question"], store_dir, qvec,
                                                                graph, embed, reader)
            else:
                passages = retrieve(system, q["question"], store_dir, qvec, graph)
            retrieval_ms = (time.perf_counter() - t1) * 1000 + embed_ms
            doc_ids = [p.get("doc_id") for p in passages]
            texts = [p.get("text", "") for p in passages]
            context = prompts.format_passages(passages)
            rec.update({
                "retrieved": [_passage_summary(p) for p in passages],
                "retrieved_doc_ids": doc_ids,
                "n_passages": len(passages),
                "duplicate_passages": len(texts) - len({M.normalize_for_match(t) for t in texts}),
                "context": context,
                "context_chars": len(context),
                "context_words": len(context.split()),
                "retrieval_ms": round(retrieval_ms, 2),
                "metrics": {"automatic": M.retrieval_metrics(doc_ids, texts, q, KS)},
            })
            if diagnostics and gold_docs:
                plain = {k: v for k, v in system.items() if k != "iterative"}
                deep = retrieve(plain, q["question"], store_dir, qvec, graph, deep=True)
                deep_ids = [p.get("doc_id") for p in deep]
                rec["diagnostics"] = {
                    "deep_gold_rank": next((i for i, d in enumerate(deep_ids, 1) if d in gold_docs), None),
                    "query_entities": q_entities,
                    "gold_docs_have_edges": gold_has_edges,
                    "expanded_passages": sum(1 for p in passages if p.get("expanded")),
                    "expanded_gold_passages": sum(1 for p in passages if p.get("expanded")
                                                  and p.get("doc_id") in gold_docs),
                }
            if generate is not None:
                prompt = prompts.build_prompt(q["question"], passages)
                t2 = time.perf_counter()
                out = generate(prompt, system=prompts.SYSTEM)
                gen_ms = (time.perf_counter() - t2) * 1000
                answer = (out.get("text") or "").strip()
                rec.update({
                    "answer": answer,
                    "answer_words": len(answer.split()),
                    "prompt_tokens": out.get("prompt_tokens"),
                    "completion_tokens": out.get("completion_tokens"),
                    "generation_ms": round(gen_ms, 2),
                    "total_ms": round(retrieval_ms + gen_ms, 2),
                })
                rec["metrics"]["automatic"].update(M.answer_metrics(answer, q, " ".join(texts)))
            else:
                rec["total_ms"] = rec["retrieval_ms"]
        except Exception as exc:  # noqa: BLE001 - recorded, never skipped
            rec["status"] = "error"
            rec["error"] = f"{type(exc).__name__}: {exc}"
        records.append(rec)
    return records


def git_commit() -> Optional[str]:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def run_config(systems: List[Dict], index_stats: Dict, qa: Dict, split: Optional[str],
               verified_only: bool, n_questions: int, generate: bool, extra: Dict) -> Dict:
    return {
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "systems": systems,
        "llm": {"model": settings.ollama_model, "temperature": settings.llm_temperature,
                "seed": settings.llm_seed, "max_tokens": settings.ollama_max_tokens,
                "generate": generate, "prompt_version": prompts.PROMPT_VERSION},
        "embedding_model": index_stats.get("config", {}).get("embedding_model"),
        "index": {"name": index_stats.get("name"), "version": index_stats.get("index_version"),
                  "config": index_stats.get("config")},
        "dataset": {"name": qa.get("name"), "version": qa.get("version"),
                    "corpus_version": qa.get("corpus_version"), "split": split or "all",
                    "verified_only": verified_only, "questions": n_questions},
        "metric_ks": list(KS),
        "diagnostic_depth": DEEP_K,
        "git_commit": git_commit(),
        "python": platform.python_version(),
        **extra,
    }


def write_jsonl(path: str, rows: List[Dict], mode: str = "a") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, mode, encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> List[Dict]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
