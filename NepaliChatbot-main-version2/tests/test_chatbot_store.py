"""CHATBOT_STORE=eval: the chatbot uses a copy of the experiment index, never eval_store itself."""
import json
import os

from backend.config import Settings, apply_chatbot_store, settings
from backend.services import chatbot_store


def _fake_eval_index(root):
    src = root / "eval_store" / "bge-m3"
    src.mkdir(parents=True)
    for name in ("index.faiss", "metadata.json", "hypergraph.json", "hypergraph_vectors.npy"):
        (src / name).write_bytes(b"x")
    (src / "index_stats.json").write_text(json.dumps({
        "index_version": "v1", "built_at": "2026-12-17T16:21:07Z", "documents": 3,
        "chunks": 4, "vectors": 4, "config": {"corpus": "corpus.json", "embedding_model": "bge-m3"}}))
    return src


def test_eval_mode_points_at_copy(tmp_path):
    _fake_eval_index(tmp_path)
    s = apply_chatbot_store(Settings(_env_file=None, eval_store_dir=str(tmp_path / "eval_store"),
                                     chatbot_store_dir=str(tmp_path / "chat")))
    assert s.vector_store_dir == os.path.join(str(tmp_path / "chat"), "bge-m3")
    assert s.hypergraph_path.endswith(os.path.join("bge-m3", "hypergraph.json"))
    assert s.rag_embedding_model == "bge-m3" and s.rag_enabled is True


def test_legacy_mode_and_explicit_values_are_kept():
    s = apply_chatbot_store(Settings(_env_file=None, chatbot_store="legacy"))
    assert s.vector_store_dir == "./data/vector_store" and s.rag_embedding_model == "nomic-embed-text"
    s = apply_chatbot_store(Settings(_env_file=None, vector_store_dir="./mine", rag_enabled=False))
    assert s.vector_store_dir == "./mine" and s.rag_enabled is False


def test_copy_is_made_once_and_eval_store_untouched(tmp_path, monkeypatch):
    src = _fake_eval_index(tmp_path)
    before = {p.name: p.stat().st_mtime for p in src.iterdir()}
    dst = tmp_path / "chat" / "bge-m3"
    monkeypatch.setattr(settings, "chatbot_store", "eval")
    monkeypatch.setattr(settings, "eval_store_dir", str(tmp_path / "eval_store"))
    monkeypatch.setattr(settings, "chatbot_eval_index", "bge-m3")
    monkeypatch.setattr(settings, "vector_store_dir", str(dst))
    assert chatbot_store.ensure_chatbot_store() == "copied"
    assert (dst / "index.faiss").exists() and (dst / "hypergraph_vectors.npy").exists()
    docs = json.loads((dst / "documents.json").read_text(encoding="utf-8"))
    assert docs[0]["filename"] == "corpus.json" and docs[0]["chunk_count"] == 4
    assert chatbot_store.ensure_chatbot_store() == "ready"
    assert {p.name: p.stat().st_mtime for p in src.iterdir()} == before
    assert not (src / "documents.json").exists()


def test_missing_eval_index_and_legacy(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "chatbot_store", "eval")
    monkeypatch.setattr(settings, "eval_store_dir", str(tmp_path / "none"))
    monkeypatch.setattr(settings, "vector_store_dir", str(tmp_path / "chat"))
    assert chatbot_store.ensure_chatbot_store() == "missing"
    monkeypatch.setattr(settings, "chatbot_store", "legacy")
    assert chatbot_store.ensure_chatbot_store() == "legacy"
