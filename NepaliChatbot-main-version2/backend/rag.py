"""
rag.py: the entry point for document-based answers

This is the only RAG file that chat_service.py talks to. It decides whether
RAG should run, asks the retrieval code for relevant passages, and turns them
into a context block for the prompt. The retrieval itself lives in
rag_service.py (document chunks) and hybrid_retrieval.py (hypergraph and
hybrid modes), and settings.retrieval_mode chooses between them.

If anything goes wrong during retrieval, the chat carries on without context
instead of failing.
"""

from backend.services import rag_service
from backend.services import hybrid_retrieval         
from backend.config import settings
from backend.utils.logger import get_logger

logger = get_logger(__name__)


def is_rag_enabled() -> bool:
    """
    Returns True if RAG is active and documents have been indexed.

    Two conditions must both be true:
    1. RAG_ENABLED=True in .env (or auto-set after first document upload)
    2. At least one document has been successfully indexed
    """
    if not settings.rag_enabled:
        return False
    return rag_service.has_indexed_documents()


def source_list(chunks) -> list:
    """Citation list for the chat UI: one entry per passage, numbered as in the prompt."""
    out = []
    for n, c in enumerate(chunks, start=1):
        text = " ".join(str(c.get("text", "")).split())
        page = c.get("page")
        out.append({
            "n": n,
            "title": c.get("title") or c.get("source") or "unknown",
            "doc_id": c.get("doc_id"),
            "source": c.get("source"),
            "page": page + 1 if isinstance(page, int) else None,
            "snippet": text[:240] + ("…" if len(text) > 240 else ""),
            "retriever": c.get("retriever", "vector"),
            "found_by": list(c.get("found_by") or [c.get("retriever", "vector")]),
            "expanded": bool(c.get("expanded")),
            "via": [str(v) for v in (c.get("via") or [])][:3],
        })
    return out


def retrieve_passages(query: str, mode: str | None = None) -> tuple:
    """Returns (context string for the prompt, source list for the UI)."""
    if not is_rag_enabled():
        return "", []
    try:
        chunks = hybrid_retrieval.retrieve_mode(query, mode)
        context = rag_service.format_context_for_prompt(chunks, show_scores=False)
        logger.info(f"RAG context ({mode or settings.retrieval_mode}): {len(chunks)} chunks")
        return context, source_list(chunks)
    except Exception as e:
        logger.error(f"RAG retrieval failed: {str(e)} — continuing without context")
        return "", []


def retrieve_context(query: str) -> str:
    """
    Retrieves relevant document context for a query and formats it
    as a string ready to inject into the LLM prompt.

    Args:
        query: User's message

    Returns:
        Formatted context string, or "" if RAG is disabled / no results
    """
    if not is_rag_enabled():
        return ""

    try:
        chunks  = hybrid_retrieval.retrieve(query)      
        context = rag_service.format_context_for_prompt(chunks)
        logger.info(f"RAG context: {len(chunks)} chunks, {len(context)} chars")
        return context

    except Exception as e:
        # RAG failure should NOT break the chat — fall back to no context
        logger.error(f"RAG retrieval failed: {str(e)} — continuing without context")
        return ""