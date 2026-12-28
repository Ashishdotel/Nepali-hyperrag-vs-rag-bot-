import json

from backend.config import settings
from backend.services import rag_service as rs

DOCS = [
    {"doc_id": "d1", "title": "काठमाडौं", "text": "काठमाडौं नेपालको राजधानी हो। यो बागमती प्रदेशमा पर्छ।",
     "source": "t", "url": "", "license": "x", "language": "ne"},
    {"doc_id": "d2", "title": "पोखरा", "text": "पोखरा गण्डकी प्रदेशको सहर हो। फेवा ताल पोखरामा छ।",
     "source": "t", "url": "", "license": "x", "language": "ne"},
    {"doc_id": "d3", "title": "Kathmandu", "text": "Kathmandu is the capital of Nepal. It is in Bagmati Province.",
     "source": "t", "url": "", "license": "x", "language": "en"},
]


def write_corpus(path, docs):
    path.write_text(json.dumps({"version": "t", "documents": docs}, ensure_ascii=False), encoding="utf-8")
    return str(path)


def test_sentence_chunks_never_cut_words(monkeypatch):
    text = " ".join(f"वाक्य{i} नेपालमा छ।" for i in range(30))
    chunks = rs.chunk_text_by_sentences(text, max_words=10, overlap_sentences=1)
    words = set(text.replace("।", " ").split())
    for c in chunks:
        assert len(c.split()) <= 10
        assert "\ufffd" not in c
        assert set(c.replace("।", " ").split()) <= words
    # overlap: each chunk starts with the last sentence of the previous one
    assert chunks[1].split("।")[0] == chunks[0].split("।")[-2].strip()


def test_long_sentence_split_at_word_boundaries():
    text = " ".join(["शब्द"] * 25) + "।"
    chunks = rs.chunk_text_by_sentences(text, max_words=10, overlap_sentences=0)
    assert [len(c.split()) for c in chunks] == [10, 10, 5]


def test_token_strategy_drops_half_characters(monkeypatch):
    class ByteTok:  # byte-level, like tiktoken on Devanagari
        def encode(self, t):
            return list(t.encode("utf-8"))

        def decode(self, toks):
            return bytes(toks).decode("utf-8", errors="replace")

    monkeypatch.setattr(rs, "_get_tokeniser", lambda: ByteTok())
    monkeypatch.setattr(settings, "rag_chunk_size", 10)
    monkeypatch.setattr(settings, "rag_chunk_overlap", 2)
    pieces = rs._chunk_tokens("नेपाल हिमालय")
    assert pieces and all("\ufffd" not in p for p, _ in pieces)


def test_json_corpus_ingest_retrieve_and_dedupe(offline):
    store = str(offline / "store")
    corpus = write_corpus(offline / "corpus.json", DOCS)
    first = rs.ingest_json_corpus(corpus, store_dir=store, rebuild=True)
    assert first["skipped"] is False and first["document_count"] == 3
    index, meta = rs.load_store(store)
    assert index.ntotal == len(meta) == first["chunk_count"]
    assert {m["doc_id"] for m in meta} == {"d1", "d2", "d3"}

    again = rs.ingest_json_corpus(corpus, store_dir=store)
    assert again["skipped"] is True
    assert rs.load_store(store)[0].ntotal == first["total_vectors"]

    hits = rs.retrieve_relevant_chunks("फेवा ताल कुन सहरमा छ?", top_k=2, store_dir=store)
    assert hits[0]["doc_id"] == "d2" and hits[0]["rank"] == 1 and hits[0]["retriever"] == "vector"

    # the chatbot store is untouched by experiment ingestion
    assert not rs.has_indexed_documents()


def test_changed_corpus_replaces_old_vectors(offline):
    store = str(offline / "store")
    corpus = offline / "corpus.json"
    rs.ingest_json_corpus(write_corpus(corpus, DOCS), store_dir=store, rebuild=True)
    rs.ingest_json_corpus(write_corpus(corpus, DOCS[:1]), store_dir=store)
    index, meta = rs.load_store(store)
    assert index.ntotal == len(meta)
    assert {m["doc_id"] for m in meta} == {"d1"}


def test_delete_removes_vectors_and_hyperedges(offline):
    store = str(offline / "store")
    a = write_corpus(offline / "a.json", DOCS[:2])
    b = write_corpus(offline / "b.json", DOCS[2:])
    rs.ingest_json_corpus(a, store_dir=store)
    rs.ingest_json_corpus(b, store_dir=store)
    assert rs.delete_document_from_index("b.json", store_dir=store)
    index, meta = rs.load_store(store)
    assert index.ntotal == len(meta) and {m["source"] for m in meta} == {"a.json"}
    graph = rs._graph_for(store)
    assert all(e["source"] == "a.json" for e in graph.hyperedges)


def test_format_context_handles_missing_page_and_hides_scores():
    chunks = [{"text": "काठमाडौं राजधानी हो।", "title": "काठमाडौं", "page": None, "score": 0.9}]
    ctx = rs.format_context_for_prompt(chunks, show_scores=False)
    assert "काठमाडौं" in ctx and "सान्दर्भिकता" not in ctx and "पृष्ठ" not in ctx
    assert "0.90" in rs.format_context_for_prompt(chunks)


def test_local_model_prefix_uses_sentence_transformers(monkeypatch):
    """"st:<path>" embeds with a local model and never calls Ollama."""
    calls = []

    def fake_local(path, texts, batch_size):
        calls.append((path, len(texts)))
        return [[3.0, 4.0] for _ in texts]

    def no_ollama(*a, **k):
        raise AssertionError("Ollama must not be called for st: models")

    monkeypatch.setattr(rs, "_embed_local", fake_local)
    monkeypatch.setattr(rs, "_embed_batch", no_ollama)
    monkeypatch.setattr(rs, "_embed_one", no_ollama)
    arr = rs.embed_texts(["क", "ख"], model="st:models/ft")
    assert calls == [("models/ft", 2)]
    assert arr.shape == (2, 2) and abs(float(arr[0] @ arr[0]) - 1.0) < 1e-6


def test_default_embedding_model_still_uses_ollama(monkeypatch):
    seen = []
    monkeypatch.setattr(rs, "_embed_batch", lambda base, model, texts: seen.append(model) or [[1.0, 0.0]] * len(texts))
    monkeypatch.setattr(rs, "_embed_local", lambda *a: (_ for _ in ()).throw(AssertionError("local used")))
    monkeypatch.setattr(settings, "rag_embedding_model", "bge-m3")
    assert rs.embed_texts(["क"]).shape == (1, 2)
    assert seen == ["bge-m3"]
