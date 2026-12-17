"""The existing chatbot app still imports and its document routes still answer."""
from fastapi.testclient import TestClient

from backend.main import app


def test_document_status_route(offline):
    client = TestClient(app)
    r = client.get("/api/documents/status")
    assert r.status_code == 200
    assert r.json()["document_count"] == 0


def test_delete_unknown_document_is_404(offline):
    client = TestClient(app)
    assert client.delete("/api/documents/nothing.pdf").status_code == 404
