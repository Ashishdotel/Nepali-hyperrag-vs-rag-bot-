"""Vector, hypergraph and hybrid retrieval for HyperNepaliRAG.

Modes (settings.retrieval_mode, used by the chatbot):
    "chunk"       conventional RAG: FAISS over chunks
    "hypergraph"  fact / sentence hyperedges + entity expansion -> passages
    "hybrid"      both lists fused (reciprocal rank fusion by default)

Every function returns passages (chunk dicts) with the same keys as
rag_service.retrieve_relevant_chunks() — text, doc_id, title, source,
page, chunk_index, score, rank — plus "retriever" and, for hybrid, where
each passage came from ("vector", "hypergraph" or both). So the chat
prompt code and the evaluation code treat all three the same way.

Experiments call retrieve_vector / retrieve_hypergraph / retrieve_hybrid
directly with an explicit store_dir and passage budget; the chatbot uses
retrieve(query), which reads everything from settings.
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from backend.config import settings
from backend.services import rag_service
from backend.services.hypergraph_service import HyperGraphService
from backend.services.nepali_text import normalize_for_match, tokenize
from backend.utils.logger import get_logger

logger = get_logger(__name__)

# Graphs are loaded once per file version, not on every query.
_graph_cache: Dict[str, Tuple[float, HyperGraphService]] = {}


def load_graph(store_dir: Optional[str] = None) -> HyperGraphService:
    path = rag_service.graph_path_for(store_dir)
    graph = HyperGraphService(graph_path=path)
    if not os.path.exists(path):
        return graph
    vec_path = graph.vectors_path
    stamp = max(os.path.getmtime(path), os.path.getmtime(vec_path) if os.path.exists(vec_path) else 0)
    cached = _graph_cache.get(path)
    if cached and cached[0] == stamp:
        return cached[1]
    graph.load()
    _graph_cache[path] = (stamp, graph)
    return graph


def ensure_english_titles(graph: HyperGraphService, store_dir: Optional[str] = None) -> int:
    """English title aliases for cross-lingual linking, read from the store's own
    chunk metadata (title / title_en), when no caller has set them (the chatbot).
    The experiments set them from the corpus file in run_eval instead."""
    docs = {}
    for m in rag_service._load_metadata(store_dir):
        if m.get("title_en") and m.get("title"):
            docs.setdefault(m.get("doc_id") or m["title"], {"title": m["title"], "title_en": m["title_en"]})
    n = graph.set_english_titles(docs.values()) if docs else 0
    logger.info(f"Cross-lingual linking: {n} English title aliases")
    return n


def passage_key(item: Dict) -> str:
    """Identity of a passage across retrievers."""
    return item.get("chunk_key") or f"{item.get('source')}#{item.get('chunk_index')}"


def dedupe_passages(items: List[Dict]) -> List[Dict]:
    """Drop repeated passages (same chunk, or the same text from another chunk)."""
    seen_keys, seen_text, out = set(), set(), []
    for item in items:
        key = passage_key(item)
        text = normalize_for_match(item.get("text", ""))
        if key in seen_keys or (text and text in seen_text):
            continue
        seen_keys.add(key)
        seen_text.add(text)
        out.append(item)
    return out


def _rerank_lexical(query: str, items: List[Dict], weight: float = 0.3) -> List[Dict]:
    """Simple reranker: cosine score mixed with the share of query words found.

    Not a learned reranker; it exists so the "RAG with / without reranking"
    ablation can be run without another model.
    """
    q = {t for t in tokenize(query) if len(t) > 1}
    for item in items:
        words = set(tokenize(item.get("text", "")))
        overlap = len(q & words) / len(q) if q else 0.0
        item["vector_score"] = item.get("score")
        item["score"] = round((1 - weight) * float(item.get("score") or 0) + weight * overlap, 4)
    items.sort(key=lambda r: r["score"], reverse=True)
    return items


def _rerank_lexical_normalised(query: str, items: List[Dict], weight: float = 0.3,
                               prior: str = "score") -> List[Dict]:
    """The lexical reranker for retrievers whose scores are not cosines (graph, fusion).

    prior "score"     ("lexical"):     the retriever's scores, min-max scaled to 0..1
    prior "position"  ("lexical-pos"): the position in the retriever's list, 1 (first) .. 0 (last)
    The prior is mixed with the word-overlap share with the same weight as
    for RAG; the original score is kept as "pre_rerank_score".
    """
    n = len(items)
    if prior == "position":
        scaled = [1.0 - pos / (n - 1) if n > 1 else 1.0 for pos in range(n)]
    else:
        scaled = _minmax([float(it.get("score") or 0) for it in items])
    for it, v in zip(items, scaled):
        it["pre_rerank_score"] = it.get("score")
        it["score"] = v
    items = _rerank_lexical(query, items, weight)
    for it in items:
        it.pop("vector_score", None)
    return items


GRAPH_RERANKERS = {"lexical": "score", "lexical-pos": "position"}


def retrieve_vector(query: str, k: Optional[int] = None, store_dir: Optional[str] = None,
                    query_vector: Optional[np.ndarray] = None, rerank: str = "none",
                    rerank_candidates: Optional[int] = None) -> List[Dict]:
    """Conventional RAG: top-k chunks by cosine similarity (optional rerank)."""
    k = settings.rag_top_k if k is None else k
    pool = max(rerank_candidates or k * 3, k) if rerank != "none" else k
    items = rag_service.retrieve_relevant_chunks(query, top_k=pool, store_dir=store_dir,
                                                 query_vector=query_vector)
    for item in items:
        item["chunk_key"] = passage_key(item)
    items = dedupe_passages(items)
    if rerank == "lexical":
        items = _rerank_lexical(query, items)
    items = items[:k]
    for rank, item in enumerate(items, start=1):
        item["rank"] = rank
        item["retriever"] = "vector"
    return items


def retrieve_hypergraph(query: str, top_k: Optional[int] = None, hops: Optional[int] = None,
                        expand_limit: Optional[int] = None, passages: Optional[int] = None,
                        store_dir: Optional[str] = None,
                        query_vector: Optional[np.ndarray] = None,
                        graph: Optional[HyperGraphService] = None,
                        entity_weight: Optional[float] = None,
                        xling: Optional[Dict] = None, rerank: str = "none") -> List[Dict]:
    """HyperRAG: seed hyperedges, entity expansion, returned as passages.

    rerank="lexical" | "lexical-pos": take twice the seeds, expansions and
    passages, rerank them with the lexical reranker and keep `passages`.

    xling: optional cross-lingual entity linking for English / code-mixed
    queries ({"mode": "alias" | "alias+embed", "threshold": t}); off if None.
    """
    top_k = top_k or settings.hypergraph_top_k
    hops = settings.hypergraph_expand_hops if hops is None else hops
    expand_limit = settings.hypergraph_expand_limit if expand_limit is None else expand_limit
    entity_weight = settings.hypergraph_entity_weight if entity_weight is None else entity_weight
    graph = graph or load_graph(store_dir)
    if not graph.hyperedges:
        return []
    if graph.edge_vectors is not None and query_vector is None:
        query_vector = rag_service.embed_texts([query])[0]
    if graph.edge_vectors is None:
        logger.warning("Hyperedge vectors missing - using lexical seed scoring")
    if xling and xling.get("mode", "off") != "off":
        xling = {**xling, "embed_fn": rag_service.embed_texts}
        if not getattr(graph, "_en_aliases", None):
            ensure_english_titles(graph, store_dir)
    wide = 2 if rerank in GRAPH_RERANKERS else 1
    passages = passages or (top_k + expand_limit)
    results = graph.search(query, query_vector=query_vector, seed_k=top_k * wide, hops=hops,
                           expand_limit=expand_limit * wide, passages=passages * wide,
                           entity_weight=entity_weight, xling=xling)
    results = dedupe_passages(results)
    if rerank in GRAPH_RERANKERS:
        results = _rerank_lexical_normalised(query, results, prior=GRAPH_RERANKERS[rerank])[:passages]
    for rank, item in enumerate(results, start=1):
        item["rank"] = rank
    logger.info(f"Hypergraph: {sum(not r['expanded'] for r in results)} seed + "
                f"{sum(r['expanded'] for r in results)} expanded passages")
    return results


def _minmax(values: List[float]) -> List[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return [1.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def fuse(vector_items: List[Dict], graph_items: List[Dict], k: int, method: str = "rrf",
         rrf_k: int = 60, vector_weight: float = 0.5) -> List[Dict]:
    """Fuse two ranked passage lists.

    rrf       score = sum over lists of 1 / (rrf_k + rank). Uses ranks only,
              so the two retrievers' different score scales do not matter.
    weighted  scores min-max normalised within each list, then
              vector_weight * vector + (1 - vector_weight) * hypergraph;
              a passage missing from a list gets 0 for that list.
    Each fused passage records found_by, vector_rank, graph_rank and the
    original scores so the evaluation can tell where it came from.
    """
    fused: Dict[str, Dict] = {}
    order: List[str] = []

    def entry(item: Dict) -> Dict:
        key = passage_key(item)
        if key not in fused:
            fused[key] = {"item": dict(item), "rrf": 0.0, "w": 0.0, "found_by": []}
            order.append(key)
        return fused[key]

    for items, name in ((vector_items, "vector"), (graph_items, "hypergraph")):
        norm = _minmax([float(i.get("score") or 0) for i in items])
        weight = vector_weight if name == "vector" else 1.0 - vector_weight
        for rank, (item, n) in enumerate(zip(items, norm), start=1):
            e = entry(item)
            e["found_by"].append(name)
            e["rrf"] += 1.0 / (rrf_k + rank)
            e["w"] += weight * n
            e["item"][f"{'vector' if name == 'vector' else 'graph'}_rank"] = rank
            e["item"][f"{'vector' if name == 'vector' else 'graph'}_score"] = item.get("score")
            for field in ("facts", "expanded", "hop", "via", "query_entities"):
                if field in item:
                    e["item"][field] = item[field]

    score_field = "rrf" if method == "rrf" else "w"
    ranked = sorted((fused[key] for key in order), key=lambda e: e[score_field], reverse=True)
    out = []
    for e in ranked[:k]:
        item = e["item"]
        item["score"] = round(e[score_field], 6)
        item["found_by"] = e["found_by"]
        item["retriever"] = "hybrid"
        item["fusion"] = method
        out.append(item)
    for rank, item in enumerate(out, start=1):
        item["rank"] = rank
    return out


def retrieve_hybrid(query: str, k: Optional[int] = None, store_dir: Optional[str] = None,
                    query_vector: Optional[np.ndarray] = None, method: Optional[str] = None,
                    rrf_k: Optional[int] = None, vector_weight: Optional[float] = None,
                    candidates: Optional[int] = None, graph: Optional[HyperGraphService] = None,
                    hops: Optional[int] = None, expand_limit: Optional[int] = None,
                    seed_k: Optional[int] = None, entity_weight: Optional[float] = None,
                    xling: Optional[Dict] = None, rerank: str = "none") -> List[Dict]:
    """Hybrid RAG: fuse vector passages and hypergraph passages into k passages.

    rerank="lexical" | "lexical-pos": fuse into 2k passages, rerank them, keep k.
    """
    k = k or (settings.rag_top_k + settings.hypergraph_expand_limit)
    candidates = candidates or k
    method = method or settings.hybrid_fusion
    rrf_k = settings.hybrid_rrf_k if rrf_k is None else rrf_k
    vector_weight = settings.hybrid_vector_weight if vector_weight is None else vector_weight
    if query_vector is None:
        query_vector = rag_service.embed_texts([query])[0]
    vec = retrieve_vector(query, k=candidates, store_dir=store_dir, query_vector=query_vector)
    hyp = retrieve_hypergraph(query, top_k=seed_k, hops=hops, expand_limit=expand_limit,
                              passages=candidates, store_dir=store_dir,
                              query_vector=query_vector, graph=graph, entity_weight=entity_weight,
                              xling=xling)
    if rerank in GRAPH_RERANKERS:
        out = fuse(vec, hyp, 2 * k, method=method, rrf_k=rrf_k, vector_weight=vector_weight)
        out = _rerank_lexical_normalised(query, out, prior=GRAPH_RERANKERS[rerank])[:k]
        for rank, item in enumerate(out, start=1):
            item["rank"] = rank
    else:
        out = fuse(vec, hyp, k, method=method, rrf_k=rrf_k, vector_weight=vector_weight)
    both = sum(1 for r in out if len(r["found_by"]) == 2)
    logger.info(f"Hybrid ({method}): {len(out)} passages, {both} from both retrievers, "
                f"{sum(r['found_by'] == ['vector'] for r in out)} vector only, "
                f"{sum(r['found_by'] == ['hypergraph'] for r in out)} hypergraph only")
    return out


# Settings chosen on the dev split in the experiments, 5 passages each:
# evaluation/results/tune-bge-m3-20261218-235238/systems.json, plus the
# dev-chosen cross-lingual linking (HyperRAG, Hybrid) and lexical reranker
# (Hybrid) of evaluation/results/combo-final-bge-m3/systems.json.
CHAT_MODES = {
    "rag":      {"k": 5, "rerank": "lexical"},
    "hyperrag": {"top_k": 2, "hops": 1, "expand_limit": 3, "passages": 5, "entity_weight": 0.3,
                 "xling": {"mode": "alias"}},
    "hybrid":   {"k": 5, "candidates": 10, "method": "rrf", "seed_k": 2, "hops": 1,
                 "expand_limit": 3, "entity_weight": 0.3, "xling": {"mode": "alias"},
                 "rerank": "lexical"},
}


def retrieve_mode(query: str, mode: Optional[str] = None) -> List[Dict]:
    """Chat retrieval for an explicit mode (rag / hyperrag / hybrid) with the tuned
    settings; None keeps the server default (settings.retrieval_mode)."""
    if mode is None:
        return retrieve(query)
    if mode not in CHAT_MODES:
        raise ValueError(f"unknown retrieval mode: {mode}")
    params = CHAT_MODES[mode]
    if mode == "rag":
        return retrieve_vector(query, **params)
    if mode == "hyperrag":
        return retrieve_hypergraph(query, **params)
    return retrieve_hybrid(query, **params)


def retrieve(query: str) -> List[Dict]:
    """Chatbot entry point: dispatch on settings.retrieval_mode."""
    mode = settings.retrieval_mode
    if mode == "hypergraph":
        return retrieve_hypergraph(query)
    if mode == "hybrid":
        return retrieve_hybrid(query)
    return retrieve_vector(query)
