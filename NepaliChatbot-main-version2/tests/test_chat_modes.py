"""Chat route: optional retrieval_mode, citations and the sources list."""
from fastapi.testclient import TestClient

from backend import rag
from backend.database import get_db
from backend.main import app
from backend.routes import chat as chat_route
from backend.services import chat_service, hybrid_retrieval


def _client(monkeypatch, calls):
    def fake_process_chat(db, user_message, session_id, language="ne", retrieval_mode=None):
        calls.append(retrieval_mode)
        sources = [{"n": 1, "title": "काठमाडौं", "snippet": "काठमाडौं नेपालको राजधानी हो।",
                    "retriever": "hypergraph", "found_by": ["hypergraph"], "expanded": True,
                    "via": ["नेपाल"]}]
        return "काठमाडौं [1]", "s-1", True, sources
    monkeypatch.setattr(chat_route, "process_chat", fake_process_chat)
    app.dependency_overrides[get_db] = lambda: None
    return TestClient(app)


def test_mode_is_optional_and_passed_through(monkeypatch):
    calls = []
    client = _client(monkeypatch, calls)
    try:
        r = client.post("/api/chat", json={"message": "राजधानी?"})
        assert r.status_code == 200
        for mode in ("rag", "hyperrag", "hybrid"):
            r = client.post("/api/chat", json={"message": "राजधानी?", "retrieval_mode": mode})
            assert r.status_code == 200
            assert r.json()["retrieval_mode"] == mode
        body = r.json()
        assert body["sources"][0]["expanded"] is True
        assert body["sources"][0]["via"] == ["नेपाल"]
    finally:
        app.dependency_overrides.clear()
    assert calls == [None, "rag", "hyperrag", "hybrid"]


def test_unknown_mode_is_rejected(monkeypatch):
    client = _client(monkeypatch, [])
    try:
        r = client.post("/api/chat", json={"message": "x", "retrieval_mode": "graph"})
        assert r.status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_retrieve_mode_dispatch(monkeypatch):
    seen = {}
    monkeypatch.setattr(hybrid_retrieval, "retrieve_vector", lambda q, **kw: seen.setdefault("rag", kw) and [])
    monkeypatch.setattr(hybrid_retrieval, "retrieve_hypergraph", lambda q, **kw: seen.setdefault("hyperrag", kw) and [])
    monkeypatch.setattr(hybrid_retrieval, "retrieve_hybrid", lambda q, **kw: seen.setdefault("hybrid", kw) and [])
    monkeypatch.setattr(hybrid_retrieval, "retrieve", lambda q: seen.setdefault("default", True) and [])
    for mode in ("rag", "hyperrag", "hybrid", None):
        hybrid_retrieval.retrieve_mode("q", mode)
    assert seen["rag"] == {"k": 5, "rerank": "lexical"}
    assert seen["hyperrag"]["passages"] == 5 and seen["hyperrag"]["expand_limit"] == 3
    assert seen["hybrid"]["method"] == "rrf"
    assert seen["default"] is True


def test_source_list_marks_multihop():
    chunks = [{"text": "क " * 200, "title": "A", "page": 0, "retriever": "vector"},
              {"text": "ख", "source": "b.pdf", "retriever": "hypergraph", "expanded": True,
               "via": ["नेपाल", "भारत"]}]
    out = rag.source_list(chunks)
    assert [s["n"] for s in out] == [1, 2]
    assert out[0]["page"] == 1 and out[0]["snippet"].endswith("…") and not out[0]["expanded"]
    assert out[1]["title"] == "b.pdf" and out[1]["expanded"] and out[1]["via"] == ["नेपाल", "भारत"]


def test_process_chat_passes_mode_and_returns_sources(monkeypatch):
    stored = []
    monkeypatch.setattr(chat_service.memory, "ensure_session_exists", lambda **kw: None)
    monkeypatch.setattr(chat_service.memory, "get_history", lambda **kw: [{"role": "user", "content": "q"}])
    monkeypatch.setattr(chat_service.memory, "add_message", lambda **kw: stored.append(kw["role"]))
    monkeypatch.setattr(chat_service.rag, "is_rag_enabled", lambda: True)
    got = {}
    def fake_passages(q, mode):
        got["mode"] = mode
        return "[1] context", [{"n": 1}]
    monkeypatch.setattr(chat_service.rag, "retrieve_passages", fake_passages)
    monkeypatch.setattr(chat_service.llm, "get_chat_response",
                        lambda history, user_message, language: "उत्तर [1]" if "[1]" in user_message else "?")
    reply, sid, used, sources = chat_service.process_chat(None, "q", "s", "ne", retrieval_mode="hybrid")
    assert got["mode"] == "hybrid" and used and sources == [{"n": 1}] and reply == "उत्तर [1]"
    assert stored == ["user", "assistant"]
