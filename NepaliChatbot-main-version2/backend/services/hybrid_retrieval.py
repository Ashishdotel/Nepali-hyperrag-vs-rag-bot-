"""Hypergraph and hybrid retrieval for HyperNepaliRAG.

Modes (settings.retrieval_mode):
    "chunk"       conventional RAG baseline (FAISS over chunks)
    "hypergraph"  hyperedge vector search + multi-hop expansion
    "hybrid"      reciprocal-rank fusion of both lists

All functions return dicts with the same keys as retrieve_relevant_chunks()
(text, source, page, score, ...) so rag_service.format_context_for_prompt()
works unchanged.
"""

import os
from typing import Dict, List, Optional

from backend.config import settings
from backend.services import rag_service
from backend.services.hypergraph_service import HyperGraphService
from backend.utils.logger import get_logger

logger = get_logger(__name__)


def _load_graph() -> HyperGraphService:
    graph = HyperGraphService(graph_path=rag_service.graph_path_for(None))
    if os.path.exists(graph.graph_path):
        graph.load()
    return graph


def _key(item: Dict):
    """A hyperedge and a chunk are the same evidence if they share this key."""
    return (item.get("source"), item.get("page"), item.get("chunk_index"))


def retrieve_hypergraph(
    query: str,
    top_k: Optional[int] = None,
    hops: Optional[int] = None,
    expand_limit: Optional[int] = None,
) -> List[Dict]:
    top_k = top_k or settings.hypergraph_top_k
    hops = settings.hypergraph_expand_hops if hops is None else hops
    expand_limit = (
        settings.hypergraph_expand_limit if expand_limit is None else expand_limit
    )

    graph = _load_graph()
    if not graph.hyperedges:
        return []

    if graph.edge_vectors is not None:
        query_vector = rag_service.embed_texts([query])[0]
        seeds = graph.retrieve_vector(query_vector, top_k)
    else:
        logger.warning("Hyperedge vectors missing - falling back to lexical retrieval")
        seeds = graph.retrieve(query, top_k)

    expanded = graph.expand(seeds, hops=hops, limit=expand_limit)
    logger.info(f"Hypergraph: {len(seeds)} seed + {len(expanded)} expanded hyperedges")
    return seeds + expanded


def retrieve_hybrid(query: str, rrf_k: int = 60) -> List[Dict]:
    """Fuse chunk retrieval and hypergraph retrieval with reciprocal rank fusion."""
    chunk_results = rag_service.retrieve_relevant_chunks(query)
    graph_results = retrieve_hypergraph(query)

    fused: Dict = {}
    for results in (chunk_results, graph_results):
        for rank, item in enumerate(results, start=1):
            entry = fused.setdefault(_key(item), {"item": dict(item), "rrf": 0.0})
            entry["rrf"] += 1.0 / (rrf_k + rank)
            # keep hypergraph metadata (entities, expanded, via) when present
            for field in ("entities", "expanded", "hop", "via", "hyperedge_id"):
                if field in item:
                    entry["item"][field] = item[field]

    ranked = sorted(fused.values(), key=lambda e: e["rrf"], reverse=True)
    final_k = settings.rag_top_k + settings.hypergraph_expand_limit
    out = []
    for entry in ranked[:final_k]:
        item = entry["item"]
        item["score"] = round(entry["rrf"] * rrf_k, 4)  # scaled for display
        out.append(item)
    return out


def retrieve(query: str) -> List[Dict]:
    """Dispatch on settings.retrieval_mode."""
    mode = settings.retrieval_mode
    if mode == "hypergraph":
        return retrieve_hypergraph(query)
    if mode == "hybrid":
        return retrieve_hybrid(query)
    return rag_service.retrieve_relevant_chunks(query)