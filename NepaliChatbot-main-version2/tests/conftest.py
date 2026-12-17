import hashlib
import os

import numpy as np
import pytest

from backend.config import settings
from backend.services import rag_service


def fake_embed(texts, batch_size=None, model=None):
    """Deterministic bag-of-words embedding so tests run without Ollama."""
    vecs = np.zeros((len(texts), 128), np.float32)
    for row, text in enumerate(texts):
        for word in text.replace("।", " ").split():
            vecs[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % 128] += 1
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.clip(norms, 1e-9, None)


@pytest.fixture
def offline(monkeypatch, tmp_path):
    """Fake embeddings and a temporary documents folder."""
    monkeypatch.setattr(rag_service, "embed_texts", fake_embed)
    monkeypatch.setattr(settings, "documents_dir", str(tmp_path / "documents"))
    monkeypatch.setattr(settings, "vector_store_dir", str(tmp_path / "chatbot_store"))
    monkeypatch.setattr(settings, "hypergraph_path", str(tmp_path / "graph" / "hypergraph.json"))
    return tmp_path
