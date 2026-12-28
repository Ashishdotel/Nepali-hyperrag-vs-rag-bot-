"""
rag_service.py — RAG Ingestion & Retrieval Pipeline
-----------------------------------------------------
STAGE 1 — INGESTION
  PDF file  -> extract text per page -> clean (NFC, danda) -> chunk
  JSON corpus (evaluation/datasets/corpus.json) -> clean -> chunk
  chunks -> embed with the Ollama embedding model -> FAISS index

STAGE 2 — RETRIEVAL (every query)
  query -> embed -> FAISS inner-product search (cosine, vectors are
  L2-normalised) -> top-K chunks with source, doc_id, page and score

Storage
  A "store" is one folder holding index.faiss, metadata.json (one entry per
  vector, same order) and documents.json (one entry per ingested source).
  The chatbot uses settings.vector_store_dir. Experiments pass their own
  store_dir so they never touch chatbot data.

Chunking (settings.rag_chunk_strategy)
  "sentence" (default): sentences split at । ॥ ? ! and ". ", packed into
      chunks of at most rag_chunk_max_words words, with
      rag_chunk_overlap_sentences sentences repeated between chunks. Words
      and Devanagari characters are never cut.
  "token": the original fixed tiktoken windows, kept for ablations. Chunk
      edges are trimmed so no half Devanagari character is kept.

Duplicates
  Each source is fingerprinted (SHA-256 of its cleaned text). Ingesting the
  same content again is skipped. Ingesting changed content under the same
  name replaces the old vectors (the flat index is rebuilt without them).
"""

import hashlib
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
from pypdf import PdfReader

from backend.config import settings
from backend.services import nepali_text
from backend.services.hypergraph_service import HyperGraphService
from backend.utils.logger import get_logger

logger = get_logger(__name__)


# ── Paths ─────────────────────────────────────────────────────────────────────

def _paths(store_dir: Optional[str] = None) -> Dict[str, str]:
    base = store_dir or settings.vector_store_dir
    return {
        "dir": base,
        "index": os.path.join(base, "index.faiss"),
        "metadata": os.path.join(base, "metadata.json"),
        "documents": os.path.join(base, "documents.json"),
    }


# Kept for code that imported the old module-level constants.
FAISS_INDEX_PATH = _paths()["index"]
METADATA_PATH = _paths()["metadata"]
DOCUMENTS_LIST_PATH = _paths()["documents"]


# ── Tokeniser (only needed for the "token" strategy) ─────────────────────────
# Loaded lazily: tiktoken downloads its vocabulary on first use, so the
# sentence strategy works without it.
_tokeniser = None


def _get_tokeniser():
    global _tokeniser
    if _tokeniser is None:
        import tiktoken
        _tokeniser = tiktoken.get_encoding("cl100k_base")
    return _tokeniser


def _count_tokens(text: str) -> int:
    return len(_get_tokeniser().encode(text))


# =============================================================================
# STORAGE HELPERS
# =============================================================================

def _ensure_dirs(store_dir: Optional[str] = None):
    os.makedirs(settings.documents_dir, exist_ok=True)
    os.makedirs(_paths(store_dir)["dir"], exist_ok=True)


def _read_json(path: str, default):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _load_metadata(store_dir: Optional[str] = None) -> List[Dict]:
    """One entry per FAISS vector: text, source, doc_id, title, page, chunk_index."""
    return _read_json(_paths(store_dir)["metadata"], [])


def _save_metadata(metadata: List[Dict], store_dir: Optional[str] = None):
    _write_json(_paths(store_dir)["metadata"], metadata)


def _load_documents_list(store_dir: Optional[str] = None) -> List[Dict]:
    """One entry per ingested source: filename, page_count, chunk_count, indexed_at, sha256."""
    return _read_json(_paths(store_dir)["documents"], [])


def _save_documents_list(docs: List[Dict], store_dir: Optional[str] = None):
    _write_json(_paths(store_dir)["documents"], docs)


def _load_faiss_index(store_dir: Optional[str] = None) -> Optional[faiss.Index]:
    path = _paths(store_dir)["index"]
    if not os.path.exists(path):
        return None
    return faiss.read_index(path)


def _save_faiss_index(index: faiss.Index, store_dir: Optional[str] = None):
    _ensure_dirs(store_dir)
    faiss.write_index(index, _paths(store_dir)["index"])
    _invalidate_cache(store_dir)


# Loaded stores are cached by file modification time, so repeated queries
# do not re-read the index from disk, but a re-ingest is picked up at once.
_store_cache: Dict[str, Tuple[float, faiss.Index, List[Dict]]] = {}


def _invalidate_cache(store_dir: Optional[str] = None):
    _store_cache.pop(_paths(store_dir)["dir"], None)


def load_store(store_dir: Optional[str] = None) -> Tuple[Optional[faiss.Index], List[Dict]]:
    """Return (index, metadata) for a store, cached until its files change."""
    p = _paths(store_dir)
    if not os.path.exists(p["index"]):
        return None, []
    stamp = max(os.path.getmtime(p["index"]),
                os.path.getmtime(p["metadata"]) if os.path.exists(p["metadata"]) else 0)
    cached = _store_cache.get(p["dir"])
    if cached and cached[0] == stamp:
        return cached[1], cached[2]
    index = faiss.read_index(p["index"])
    metadata = _read_json(p["metadata"], [])
    if index.ntotal != len(metadata):
        logger.warning(f"Store {p['dir']}: {index.ntotal} vectors but {len(metadata)} metadata rows")
    _store_cache[p["dir"]] = (stamp, index, metadata)
    return index, metadata


def fingerprint(text: str) -> str:
    return hashlib.sha256(nepali_text.clean_text(text).encode("utf-8")).hexdigest()


# =============================================================================
# STAGE 1A: TEXT EXTRACTION
# =============================================================================

def extract_text_from_pdf(pdf_path: str) -> List[Dict]:
    """
    Extract and clean the text of every page.

    Returns [{"page": 0, "text": "..."}, ...]; pages without text are skipped.
    Note: many Nepali PDFs extract with missing vowel signs. Check a sample
    before indexing; the JSON corpus path avoids this problem.
    """
    logger.info(f"Extracting text from: {os.path.basename(pdf_path)}")
    pages = []
    reader = PdfReader(pdf_path)
    for page_num, page in enumerate(reader.pages):
        text = page.extract_text()
        if not text or not text.strip():
            continue
        pages.append({"page": page_num, "text": nepali_text.clean_text(text)})
    logger.info(f"Extracted text from {len(pages)} of {len(reader.pages)} pages")
    return pages


# =============================================================================
# STAGE 1B: CHUNKING
# =============================================================================

def chunk_text_by_sentences(text: str, max_words: Optional[int] = None,
                            overlap_sentences: Optional[int] = None) -> List[str]:
    """Pack whole sentences into chunks of at most max_words words.

    A single sentence longer than max_words is split at word boundaries,
    so no word is ever cut.
    """
    max_words = max_words or settings.rag_chunk_max_words
    overlap = settings.rag_chunk_overlap_sentences if overlap_sentences is None else overlap_sentences

    sentences: List[str] = []
    for s in nepali_text.split_sentences(text):
        words = s.split()
        if len(words) <= max_words:
            sentences.append(s)
        else:
            for i in range(0, len(words), max_words):
                sentences.append(" ".join(words[i:i + max_words]))

    chunks: List[str] = []
    current: List[str] = []
    count = 0
    for sentence in sentences:
        n = len(sentence.split())
        if current and count + n > max_words:
            chunks.append(" ".join(current))
            carry = current[-overlap:] if overlap > 0 else []
            if sum(len(s.split()) for s in carry) + n > max_words:
                carry = []
            current, count = list(carry), sum(len(s.split()) for s in carry)
        current.append(sentence)
        count += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def _chunk_tokens(text: str) -> List[Tuple[str, int]]:
    tok = _get_tokeniser()
    tokens = tok.encode(text)
    size, overlap = settings.rag_chunk_size, settings.rag_chunk_overlap
    out, start = [], 0
    while start < len(tokens):
        end = min(start + size, len(tokens))
        # A window edge can fall inside a multi-byte Devanagari character;
        # its half decodes as U+FFFD and is dropped.
        piece = tok.decode(tokens[start:end]).strip("\ufffd")
        if piece.strip():
            out.append((piece, end - start))
        if end == len(tokens):
            break
        start += size - overlap
    return out


def chunk_pages(pages: List[Dict], source_filename: str, doc_id: Optional[str] = None,
                title: Optional[str] = None, strategy: Optional[str] = None) -> List[Dict]:
    """
    Split page texts into chunks.

    Every chunk carries: text, source, doc_id, title, page, chunk_index
    (position within this source) and word_count (token_count too for the
    token strategy).
    """
    strategy = strategy or settings.rag_chunk_strategy
    chunks: List[Dict] = []
    for page_data in pages:
        if strategy == "token":
            pieces = _chunk_tokens(page_data["text"])
        else:
            pieces = [(c, None) for c in chunk_text_by_sentences(page_data["text"])]
        for text, n_tokens in pieces:
            chunk = {
                "text": text,
                "source": source_filename,
                "doc_id": doc_id or source_filename,
                "title": title,
                "page": page_data.get("page"),
                "chunk_index": len(chunks),
                "word_count": len(text.split()),
            }
            if n_tokens is not None:
                chunk["token_count"] = n_tokens
            chunks.append(chunk)
    logger.info(f"Chunking ({strategy}): {len(chunks)} chunks from {source_filename}")
    return chunks


# =============================================================================
# STAGE 1C: EMBEDDING
# =============================================================================

def _ollama_base() -> str:
    base = settings.ollama_base_url.rstrip("/")
    return base[:-3] if base.endswith("/v1") else base


def _embed_batch(base_url: str, model: str, texts: List[str]) -> Optional[List[List[float]]]:
    """Ollama's batch endpoint (/api/embed). Returns None if the server lacks it."""
    import requests
    r = requests.post(f"{base_url}/api/embed", json={"model": model, "input": texts}, timeout=600)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    vecs = r.json().get("embeddings")
    if not vecs or len(vecs) != len(texts):
        raise ValueError("Ollama /api/embed returned the wrong number of embeddings")
    return vecs


def _embed_one(base_url: str, model: str, text: str) -> List[float]:
    """Older Ollama endpoint, one text per call."""
    import requests
    r = requests.post(f"{base_url}/api/embeddings", json={"model": model, "prompt": text}, timeout=120)
    r.raise_for_status()
    vec = r.json().get("embedding")
    if not vec:
        raise ValueError("Ollama returned no embedding")
    return vec


LOCAL_MODEL_PREFIX = "st:"
_local_models: Dict[str, object] = {}


def _embed_local(path: str, texts: List[str], batch_size: int) -> List[List[float]]:
    """Embed with a local sentence-transformers model (e.g. a fine-tuned bge-m3).

    Used only when the embedding model name starts with "st:", so the Ollama
    default is unchanged. Needs the optional sentence-transformers package.
    """
    model = _local_models.get(path)
    if model is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(path)
        _local_models[path] = model
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False).tolist()


def embed_texts(texts: List[str], batch_size: Optional[int] = None,
                model: Optional[str] = None) -> np.ndarray:
    """Embed texts with the configured model; returns L2-normalised float32 rows.

    The model is an Ollama model name, or "st:<path or hub id>" for a local
    sentence-transformers model.
    """
    model = model or settings.rag_embedding_model
    batch_size = batch_size or settings.rag_embed_batch_size
    texts = [nepali_text.nfc(t) for t in texts]
    if model.startswith(LOCAL_MODEL_PREFIX):
        arr = np.array(_embed_local(model[len(LOCAL_MODEL_PREFIX):], texts, batch_size),
                       dtype=np.float32).reshape(len(texts), -1)
        faiss.normalize_L2(arr)
        logger.info(f"Embedded {len(texts)} texts with {model}: shape={arr.shape}")
        return arr
    base_url = _ollama_base()

    vectors: List[List[float]] = []
    use_batch = True
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        got = _embed_batch(base_url, model, batch) if use_batch else None
        if got is None:
            use_batch = False
            got = [_embed_one(base_url, model, t) for t in batch]
        vectors.extend(got)

    arr = np.array(vectors, dtype=np.float32)
    faiss.normalize_L2(arr)
    logger.info(f"Embedded {len(texts)} texts with {model}: shape={arr.shape}")
    return arr


def embedding_input(chunk: Dict) -> str:
    """The text that is embedded for a chunk (document title prefix is optional)."""
    title = chunk.get("title")
    if settings.rag_embed_include_title and title and not chunk["text"].startswith(title):
        return f"{title}\n{chunk['text']}"
    return chunk["text"]


# =============================================================================
# STAGE 1D: INDEX BUILDING
# =============================================================================

def build_or_update_index(chunks: List[Dict], vectors: np.ndarray,
                          store_dir: Optional[str] = None) -> int:
    """Append vectors and their metadata to a store. Returns the new vector count."""
    _ensure_dirs(store_dir)
    index = _load_faiss_index(store_dir)
    if index is None:
        index = faiss.IndexFlatIP(vectors.shape[1])
    elif index.d != vectors.shape[1]:
        raise ValueError(
            f"Embedding size {vectors.shape[1]} does not match the index ({index.d}). "
            "Rebuild the store after changing the embedding model."
        )
    metadata = _load_metadata(store_dir)
    metadata.extend(chunks)
    index.add(vectors)
    _save_faiss_index(index, store_dir)
    _save_metadata(metadata, store_dir)
    _invalidate_cache(store_dir)
    return index.ntotal


def _remove_source(source: str, store_dir: Optional[str] = None) -> int:
    """Remove every vector of one source by rebuilding the flat index without it."""
    index = _load_faiss_index(store_dir)
    metadata = _load_metadata(store_dir)
    if index is None:
        return 0
    keep = [i for i, m in enumerate(metadata) if m.get("source") != source]
    removed = len(metadata) - len(keep)
    if removed == 0:
        return 0
    new_index = faiss.IndexFlatIP(index.d)
    if keep:
        all_vecs = index.reconstruct_n(0, index.ntotal)
        new_index.add(np.ascontiguousarray(all_vecs[keep]))
    _save_faiss_index(new_index, store_dir)
    _save_metadata([metadata[i] for i in keep], store_dir)
    _invalidate_cache(store_dir)
    logger.info(f"Removed {removed} vectors of '{source}'")
    return removed


def reset_store(store_dir: Optional[str] = None) -> None:
    """Delete a store's index, metadata and documents list (used for rebuilds)."""
    p = _paths(store_dir)
    for key in ("index", "metadata", "documents"):
        if os.path.exists(p[key]):
            os.remove(p[key])
    _invalidate_cache(store_dir)


def graph_path_for(store_dir: Optional[str] = None) -> str:
    """The chatbot graph lives at settings.hypergraph_path; a store_dir keeps its own."""
    return os.path.join(store_dir, "hypergraph.json") if store_dir else settings.hypergraph_path


def _graph_for(store_dir: Optional[str]) -> HyperGraphService:
    graph = HyperGraphService(graph_path=graph_path_for(store_dir))
    if os.path.exists(graph.graph_path):
        graph.load()
    return graph


def add_chunks_to_graph(graph: HyperGraphService, chunks: List[Dict], vectors: np.ndarray,
                        extractor: Optional[str] = None, edge_vectors: Optional[str] = None,
                        cache_path: Optional[str] = None, progress=None) -> Dict:
    """Add chunks to a hypergraph with the configured extractor and edge vectors."""
    extractor = extractor or settings.hypergraph_extractor
    edge_vectors = edge_vectors or settings.hypergraph_edge_vectors
    generate_fn = None
    if extractor == "llm":
        from backend import llm
        generate_fn = llm.generate
    return graph.add_document_chunks(
        chunks,
        vectors=vectors,
        extractor=extractor,
        embed_fn=embed_texts if edge_vectors == "edge" else None,
        generate_fn=generate_fn,
        llm_model=settings.ollama_model,
        cache_path=cache_path or os.path.join(os.path.dirname(graph.graph_path) or ".",
                                              "extraction_cache.jsonl"),
        link_topic=settings.hypergraph_link_topic,
        progress=progress,
        extract_workers=settings.hypergraph_extract_workers,
        extract_base_urls=[u.strip() for u in settings.llm_extract_base_urls.split(",") if u.strip()],
        llm_entity_mode=settings.hypergraph_llm_entity_mode,
        llm_add_cooccurrence=settings.hypergraph_llm_add_cooccurrence,
        llm_retry_fallback=settings.hypergraph_llm_retry_fallback,
    )


def _ingest_chunks(source: str, sha: str, chunks: List[Dict], extra: Dict,
                   store_dir: Optional[str], update_graph: bool) -> Dict:
    """Shared ingestion: dedupe by fingerprint, embed, index, graph, record."""
    docs = _load_documents_list(store_dir)
    previous = next((d for d in docs if d["filename"] == source), None)
    if previous and previous.get("sha256") == sha:
        logger.info(f"'{source}' unchanged since last ingestion: skipped")
        index = _load_faiss_index(store_dir)
        return {"filename": source, "chunk_count": previous.get("chunk_count", 0),
                "total_vectors": index.ntotal if index else 0, "skipped": True,
                **{k: previous.get(k) for k in extra}}
    if previous:
        _remove_source(source, store_dir)
        if update_graph:
            graph = _graph_for(store_dir)
            if graph.remove_source(source):
                graph.save()

    if not chunks:
        raise ValueError(f"Chunking produced 0 chunks for {source}.")
    vectors = embed_texts([embedding_input(c) for c in chunks])
    total = build_or_update_index(chunks, vectors, store_dir)

    if update_graph:
        graph = _graph_for(store_dir)
        summary = add_chunks_to_graph(graph, chunks, vectors)
        graph.save()
        logger.info(f"Hypergraph updated: {summary}")

    docs = [d for d in docs if d["filename"] != source]
    docs.append({
        "filename": source,
        "chunk_count": len(chunks),
        "total_vectors_in_index": total,
        "indexed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sha256": sha,
        **extra,
    })
    _save_documents_list(docs, store_dir)
    return {"filename": source, "chunk_count": len(chunks), "total_vectors": total,
            "skipped": False, **extra}


# =============================================================================
# FULL INGESTION PIPELINES
# =============================================================================

def ingest_pdf(pdf_path: str, filename: str, store_dir: Optional[str] = None,
               update_graph: bool = True) -> Dict:
    """
    Ingest one PDF (used by the upload route).

    Returns {filename, page_count, chunk_count, total_vectors, skipped}.
    """
    _ensure_dirs(store_dir)
    pages = extract_text_from_pdf(pdf_path)
    if not pages:
        raise ValueError(f"No extractable text found in {filename}. "
                         f"The PDF may be scanned (image-only).")
    sha = fingerprint("\n".join(p["text"] for p in pages))
    chunks = chunk_pages(pages, source_filename=filename)
    return _ingest_chunks(filename, sha, chunks, {"page_count": len(pages)},
                          store_dir, update_graph)


def chunk_corpus_documents(documents: List[Dict], source_name: str) -> List[Dict]:
    """Chunk every document of a JSON corpus; doc_id and title are kept per chunk."""
    chunks: List[Dict] = []
    for doc in documents:
        text = nepali_text.clean_text(doc.get("text"))
        if not text:
            continue
        doc_chunks = chunk_pages([{"page": None, "text": text}], source_filename=source_name,
                                 doc_id=doc["doc_id"], title=nepali_text.clean_text(doc.get("title")))
        for i, c in enumerate(doc_chunks):
            c["doc_chunk_index"] = i
            c["title_en"] = doc.get("title_en") or ""
        chunks.extend(doc_chunks)
    # chunk_index must be unique within one source: it is part of the
    # (source, page, chunk_index) key used for fusion and dedupe.
    for i, c in enumerate(chunks):
        c["chunk_index"] = i
    return chunks


def ingest_json_corpus(corpus_path: str, store_dir: Optional[str] = None,
                       rebuild: bool = False, update_graph: bool = True) -> Dict:
    """
    Ingest a JSON corpus (format in evaluation/dataset.py).

    The whole corpus is one source, named after the file. rebuild=True
    empties the store (and its graph) first.
    """
    if rebuild:
        reset_store(store_dir)
        if update_graph:
            graph = HyperGraphService(graph_path=graph_path_for(store_dir))
            graph.save()
    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    documents = corpus["documents"]
    source = os.path.basename(corpus_path)
    sha = fingerprint("\n".join(f"{d['doc_id']}\t{d.get('title', '')}\t{d.get('text', '')}"
                                for d in documents))
    chunks = chunk_corpus_documents(documents, source)
    return _ingest_chunks(source, sha, chunks,
                          {"page_count": 0, "document_count": len(documents),
                           "corpus_version": corpus.get("version")},
                          store_dir, update_graph)


# =============================================================================
# STAGE 2: RETRIEVAL
# =============================================================================

def retrieve_relevant_chunks(query: str, top_k: Optional[int] = None,
                             store_dir: Optional[str] = None,
                             query_vector: Optional[np.ndarray] = None) -> List[Dict]:
    """
    Return the top-K chunks for a query, most similar first.

    Each result is a copy of the chunk metadata plus "score" (cosine
    similarity), "rank" (1-based) and "retriever": "vector". Pass
    query_vector to reuse an embedding already computed for this query.
    """
    top_k = settings.rag_top_k if top_k is None else top_k
    index, metadata = load_store(store_dir)
    if index is None or index.ntotal == 0 or not metadata or top_k <= 0:
        return []
    if query_vector is None:
        query_vector = embed_texts([query])
    query_vector = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
    D, I = index.search(query_vector, min(top_k, index.ntotal))

    results = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0 or idx >= len(metadata):
            continue
        chunk = dict(metadata[idx])
        chunk["score"] = float(score)
        chunk["rank"] = len(results) + 1
        chunk["retriever"] = "vector"
        results.append(chunk)
    return results


def format_context_for_prompt(chunks: List[Dict], show_scores: bool = True) -> str:
    """
    Format retrieved chunks as the context block of the chat prompt.

    show_scores=False is used by experiments so the LLM is not told which
    passage the retriever preferred.
    """
    if not chunks:
        return ""
    lines = ["=== सन्दर्भ दस्तावेज (Reference Documents) ===\n"]
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("title") or chunk.get("source", "अज्ञात")
        page = chunk.get("page")
        header = f"[{i}] स्रोत: {source}"
        if isinstance(page, int):
            header += f" | पृष्ठ: {page + 1}"
        if show_scores and chunk.get("score") is not None:
            header += f" | सान्दर्भिकता: {float(chunk['score']):.2f}"
        lines.append(f"{header}\n{chunk.get('text', '').strip()}\n")
    lines.append("=== सन्दर्भ समाप्त (End of Context) ===")
    return "\n".join(lines)


# =============================================================================
# DOCUMENT MANAGEMENT (used by routes/documents.py)
# =============================================================================

def get_indexed_documents(store_dir: Optional[str] = None) -> List[Dict]:
    return _load_documents_list(store_dir)


def delete_document_from_index(filename: str, store_dir: Optional[str] = None) -> bool:
    """
    Remove a document: its list entry, its FAISS vectors and its hyperedges.

    Returns True if the document was found.
    """
    docs = _load_documents_list(store_dir)
    new_docs = [d for d in docs if d["filename"] != filename]
    if len(new_docs) == len(docs):
        return False
    _remove_source(filename, store_dir)
    graph = _graph_for(store_dir)
    if graph.remove_source(filename):
        graph.save()
    _save_documents_list(new_docs, store_dir)
    logger.info(f"Document removed from index: {filename}")
    return True


def has_indexed_documents(store_dir: Optional[str] = None) -> bool:
    return len(_load_documents_list(store_dir)) > 0
