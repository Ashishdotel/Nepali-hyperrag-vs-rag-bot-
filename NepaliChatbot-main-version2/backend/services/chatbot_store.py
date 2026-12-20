"""
chatbot_store.py: give the chatbot its own copy of the experiment index

With CHATBOT_STORE=eval (the default) the chatbot searches the same corpus,
embeddings and hypergraph as the experiments. It works on a copy under
chatbot_store_dir, so PDF uploads and deletions never touch data/eval_store,
and the thesis results stay reproducible. The copy is made once, on startup.
"""

import json
import os
import shutil
import time

from backend.config import settings
from backend.utils.logger import get_logger

logger = get_logger(__name__)

FILES = ("index.faiss", "metadata.json", "hypergraph.json", "hypergraph_vectors.npy",
         "index_stats.json")


def ensure_chatbot_store() -> str:
    """Copy the experiment index into the chatbot store if it is not there yet.
    Returns "legacy", "ready", "copied" or "missing"."""
    if settings.chatbot_store != "eval":
        return "legacy"
    src = os.path.join(settings.eval_store_dir, settings.chatbot_eval_index)
    dst = settings.vector_store_dir
    if os.path.exists(os.path.join(dst, "index.faiss")):
        return "ready"
    if not os.path.exists(os.path.join(src, "index.faiss")):
        logger.warning(f"Experiment index {src} not found: the chatbot has no documents. "
                       f"Build it (evaluation/build_eval_index.py) or set CHATBOT_STORE=legacy.")
        return "missing"
    os.makedirs(dst, exist_ok=True)
    for name in FILES:
        if os.path.exists(os.path.join(src, name)):
            shutil.copy2(os.path.join(src, name), os.path.join(dst, name))
    with open(os.path.join(src, "index_stats.json"), encoding="utf-8") as f:
        stats = json.load(f)
    entry = {
        "filename": stats["config"].get("corpus", "corpus.json"),
        "title": f"Experiment corpus ({stats.get('documents')} documents)",
        "page_count": stats.get("documents"),
        "chunk_count": stats.get("chunks"),
        "total_vectors_in_index": stats.get("vectors"),
        "indexed_at": stats.get("built_at") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "index_version": stats.get("index_version"),
    }
    with open(os.path.join(dst, "documents.json"), "w", encoding="utf-8") as f:
        json.dump([entry], f, ensure_ascii=False, indent=2)
    logger.info(f"Chatbot store created from {src} (index {stats.get('index_version')})")
    return "copied"
