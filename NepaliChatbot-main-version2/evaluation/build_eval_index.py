"""Build the experiment index: one FAISS store and one hypergraph from one corpus.

Both are built from the SAME chunks and the SAME chunk embeddings, in a
folder under data/eval_store/ that the chatbot never reads. The folder is
deleted and rebuilt on every run, so results cannot mix two builds.

    python -m evaluation.build_eval_index
    python -m evaluation.build_eval_index --name llm-facts --extractor llm --edge-vectors edge
    python -m evaluation.build_eval_index --name token500 --chunk-strategy token
    python -m evaluation.build_eval_index --name bge --embedding-model bge-m3
    python -m evaluation.build_eval_index --limit-docs 100      # quick test

Writes data/eval_store/<name>/index_stats.json with document, chunk, node
and hyperedge counts, isolated nodes, entities per hyperedge, chunks
without entities, embedding / graph build times, extractor, embedding model
and LLM tokens spent on extraction. The LLM extraction cache is kept in
data/eval_store/extraction_cache.jsonl so a rebuild does not repeat calls.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.config import settings  # noqa: E402
from backend.services import rag_service  # noqa: E402
from backend.services.hypergraph_service import HyperGraphService  # noqa: E402

DEFAULT_CORPUS = os.path.join("evaluation", "datasets", "corpus.json")


def index_dir(name: str) -> str:
    return os.path.join(settings.eval_store_dir, name)


def build(corpus_path: str, name: str = "default", extractor: str = None, edge_vectors: str = None,
          chunk_strategy: str = None, embedding_model: str = None, max_words: int = None,
          limit_docs: int = None, clusters=None, log=print, llm_entity_mode: str = None,
          llm_add_cooccurrence: bool = None, llm_retry_fallback: bool = None) -> dict:
    # Settings are applied before any work, and recorded in the stats.
    for field, value in (("hypergraph_extractor", extractor), ("hypergraph_edge_vectors", edge_vectors),
                         ("rag_chunk_strategy", chunk_strategy), ("rag_embedding_model", embedding_model),
                         ("rag_chunk_max_words", max_words),
                         ("hypergraph_llm_entity_mode", llm_entity_mode),
                         ("hypergraph_llm_add_cooccurrence", llm_add_cooccurrence),
                         ("hypergraph_llm_retry_fallback", llm_retry_fallback)):
        if value is not None:
            setattr(settings, field, value)

    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    docs = corpus["documents"]
    if clusters:
        docs = [d for d in docs if d.get("cluster") in set(clusters)]
    if limit_docs:
        docs = docs[:limit_docs]

    out = index_dir(name)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)

    t0 = time.perf_counter()
    chunks = rag_service.chunk_corpus_documents(docs, os.path.basename(corpus_path))
    chunk_s = time.perf_counter() - t0
    log(f"{len(docs)} documents -> {len(chunks)} chunks ({settings.rag_chunk_strategy})")

    t0 = time.perf_counter()
    vectors = rag_service.embed_texts([rag_service.embedding_input(c) for c in chunks])
    embed_s = time.perf_counter() - t0
    log(f"embedded {len(chunks)} chunks with {settings.rag_embedding_model} in {embed_s:.1f}s")

    t0 = time.perf_counter()
    rag_service.build_or_update_index(chunks, vectors, store_dir=out)
    faiss_s = time.perf_counter() - t0

    graph = HyperGraphService(graph_path=rag_service.graph_path_for(out))
    t0 = time.perf_counter()
    last = [0.0]

    def progress(done, total):
        if time.perf_counter() - last[0] > 30 or done == total:
            last[0] = time.perf_counter()
            log(f"  graph: {done}/{total} chunks")

    summary = rag_service.add_chunks_to_graph(
        graph, chunks, vectors,
        cache_path=os.path.join(settings.eval_store_dir, "extraction_cache.jsonl"),
        progress=progress)
    graph_s = time.perf_counter() - t0
    graph.save()

    config = {
        "corpus": os.path.basename(corpus_path),
        "corpus_version": corpus.get("version"),
        "documents_used": [d["doc_id"] for d in docs] if limit_docs or clusters else "all",
        "clusters": clusters or "all",
        "chunk_strategy": settings.rag_chunk_strategy,
        "chunk_max_words": settings.rag_chunk_max_words,
        "chunk_overlap_sentences": settings.rag_chunk_overlap_sentences,
        "chunk_size_tokens": settings.rag_chunk_size,
        "chunk_overlap_tokens": settings.rag_chunk_overlap,
        "embedding_model": settings.rag_embedding_model,
        "embed_include_title": settings.rag_embed_include_title,
        "extractor": settings.hypergraph_extractor,
        "edge_vectors": settings.hypergraph_edge_vectors,
        "link_topic": settings.hypergraph_link_topic,
        "llm_model": settings.ollama_model if settings.hypergraph_extractor == "llm" else None,
    }
    if settings.hypergraph_extractor == "llm":  # llm builds only: gazetteer/basic index versions are unchanged
        config["llm_entity_mode"] = settings.hypergraph_llm_entity_mode
        config["llm_add_cooccurrence"] = settings.hypergraph_llm_add_cooccurrence
        if settings.hypergraph_llm_retry_fallback:  # only when on: earlier index versions unchanged
            config["llm_retry_fallback"] = "retry-v1"
    corpus_sha = hashlib.sha256(json.dumps([(d["doc_id"], d["text"]) for d in docs],
                                           ensure_ascii=False).encode()).hexdigest()
    index_version = hashlib.sha256(json.dumps({**config, "corpus_sha": corpus_sha},
                                              sort_keys=True).encode()).hexdigest()[:12]
    gstats = graph.stats()
    stats = {
        "name": name,
        "index_version": index_version,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": config,
        "documents": len(docs),
        "chunks": len(chunks),
        "vectors": int(vectors.shape[0]),
        "embedding_dim": int(vectors.shape[1]),
        "times_s": {"chunking": round(chunk_s, 3), "embedding": round(embed_s, 3),
                    "faiss_index": round(faiss_s, 3), "graph_build": round(graph_s, 3)},
        "graph": {k: v for k, v in gstats.items() if k != "build"},
        "extraction": {
            "chunks_without_entities": summary.get("chunks_without_entities", 0),
            "sentences": summary.get("sentences"),
            "sentences_with_matched_entity": summary.get("sentences_with_matched_entity"),
            "llm_calls": summary.get("llm_calls", 0),
            "cache_hits": summary.get("cache_hits", 0),
            "fallback_chunks": summary.get("fallback", 0),
            "retry_calls": summary.get("retry_calls", 0),
            "retry_recovered": summary.get("retry_recovered", 0),
            "facts_returned": summary.get("facts_returned"),
            "facts_kept": summary.get("facts_kept"),
            "facts_dropped_evidence_not_found": summary.get("dropped_evidence_not_found"),
            "facts_dropped_no_supported_entity": summary.get("dropped_no_supported_entity"),
            "entities_unresolved": summary.get("entities_unresolved"),
            "cooccurrence_edges_added": summary.get("cooccurrence_added"),
            "prompt_tokens": summary.get("prompt_tokens", 0),
            "completion_tokens": summary.get("completion_tokens", 0),
            "llm_ms": round(summary.get("llm_ms", 0.0), 1),
        },
    }
    with open(os.path.join(out, "index_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    log(f"index '{name}' ({index_version}) written to {out}")
    return stats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", default=DEFAULT_CORPUS)
    p.add_argument("--name", default="default")
    p.add_argument("--extractor", choices=["basic", "gazetteer", "llm"])
    p.add_argument("--edge-vectors", choices=["chunk", "edge"])
    p.add_argument("--chunk-strategy", choices=["sentence", "token"])
    p.add_argument("--max-words", type=int)
    p.add_argument("--embedding-model")
    p.add_argument("--limit-docs", type=int)
    p.add_argument("--clusters", nargs="*")
    p.add_argument("--llm-entity-mode", choices=["raw", "gazetteer"])
    p.add_argument("--llm-add-cooccurrence", action="store_true", default=None)
    p.add_argument("--llm-retry-fallback", action="store_true", default=None,
                   help="ask the LLM once more, with a stricter prompt, for chunks whose facts are unusable")
    a = p.parse_args(argv)
    stats = build(a.corpus, a.name, a.extractor, a.edge_vectors, a.chunk_strategy, a.embedding_model,
                  a.max_words, a.limit_docs, a.clusters, llm_entity_mode=a.llm_entity_mode,
                  llm_add_cooccurrence=a.llm_add_cooccurrence, llm_retry_fallback=a.llm_retry_fallback)
    print(json.dumps({k: stats[k] for k in ("index_version", "documents", "chunks", "times_s")},
                     ensure_ascii=False))
    print(json.dumps(stats["graph"], ensure_ascii=False)[:600])


if __name__ == "__main__":
    main()
