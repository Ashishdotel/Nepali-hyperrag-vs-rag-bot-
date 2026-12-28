import json

from backend.services import hybrid_retrieval as hr
from backend.services import rag_service as rs
from tests.conftest import fake_embed
from tests.test_hypergraph import CHUNKS


def P(key, score):
    return {"chunk_key": key, "score": score, "text": key}


def test_rrf_fusion_rewards_agreement_and_records_origin():
    out = hr.fuse([P("a", .9), P("b", .8)], [P("b", 3.0), P("c", 2.0)], k=3, method="rrf")
    assert [o["chunk_key"] for o in out] == ["b", "a", "c"]
    assert out[0]["found_by"] == ["vector", "hypergraph"]
    assert out[0]["vector_rank"] == 2 and out[0]["graph_rank"] == 1
    assert out[2]["found_by"] == ["hypergraph"]


def test_weighted_fusion_uses_normalised_scores():
    vec, hyp = [P("a", .9), P("b", .1)], [P("c", 10.0), P("a", 0.0)]
    only_vector = hr.fuse(vec, hyp, k=3, method="weighted", vector_weight=1.0)
    assert only_vector[0]["chunk_key"] == "a"
    only_graph = hr.fuse(vec, hyp, k=3, method="weighted", vector_weight=0.0)
    assert only_graph[0]["chunk_key"] == "c"


def test_dedupe_drops_same_text_from_other_chunk():
    items = [{"chunk_key": "x", "text": "काठमाडौं राजधानी हो।"},
             {"chunk_key": "y", "text": "काठमाडौं  राजधानी हो"},
             {"chunk_key": "x", "text": "other"}]
    assert [i["chunk_key"] for i in hr.dedupe_passages(items)] == ["x"]


def test_three_retrievers_on_one_store_share_passage_budget(offline):
    store = str(offline / "store")
    docs = [{"doc_id": c["doc_id"], "title": c["title"], "title_en": c["title_en"], "text": c["text"],
             "source": "t", "url": "", "license": "x", "language": "ne"} for c in CHUNKS]
    path = offline / "corpus.json"
    path.write_text(json.dumps({"version": "t", "documents": docs}, ensure_ascii=False), encoding="utf-8")
    rs.ingest_json_corpus(str(path), store_dir=store, rebuild=True)
    q = "काठमाडौं रहेको प्रदेशको राजधानी कुन हो?"
    qv = fake_embed([q])[0]
    v = hr.retrieve_vector(q, k=3, store_dir=store, query_vector=qv)
    h = hr.retrieve_hypergraph(q, top_k=2, hops=1, expand_limit=1, passages=3, store_dir=store, query_vector=qv)
    y = hr.retrieve_hybrid(q, k=3, store_dir=store, query_vector=qv, seed_k=2, hops=1, expand_limit=1)
    for items in (v, h, y):
        assert 0 < len(items) <= 3
        assert all(i.get("doc_id") and i.get("text") for i in items)
    assert {i["retriever"] for i in v} == {"vector"}
    assert {i["retriever"] for i in h} == {"hypergraph"}
    assert all(i["found_by"] for i in y)


def test_lexical_rerank_for_graph_and_hybrid_keeps_budget(offline):
    store = str(offline / "store")
    docs = [{"doc_id": c["doc_id"], "title": c["title"], "title_en": c["title_en"], "text": c["text"],
             "source": "t", "url": "", "license": "x", "language": "ne"} for c in CHUNKS]
    path = offline / "corpus.json"
    path.write_text(json.dumps({"version": "t", "documents": docs}, ensure_ascii=False), encoding="utf-8")
    rs.ingest_json_corpus(str(path), store_dir=store, rebuild=True)
    q = "काठमाडौं रहेको प्रदेशको राजधानी कुन हो?"
    qv = fake_embed([q])[0]
    plain = hr.retrieve_hypergraph(q, top_k=1, hops=1, expand_limit=1, passages=2, store_dir=store, query_vector=qv)
    h = hr.retrieve_hypergraph(q, top_k=1, hops=1, expand_limit=1, passages=2, store_dir=store,
                               query_vector=qv, rerank="lexical")
    y = hr.retrieve_hybrid(q, k=2, store_dir=store, query_vector=qv, seed_k=1, hops=1, expand_limit=1,
                           rerank="lexical")
    assert 0 < len(h) <= 2 and 0 < len(y) <= 2
    assert all("pre_rerank_score" in i and 0 <= i["score"] <= 1 for i in h + y)
    assert [i["rank"] for i in h] == list(range(1, len(h) + 1)) == [i["rank"] for i in y][:len(h)]
    assert all("pre_rerank_score" not in i for i in plain)
    scores = [i["score"] for i in h]
    assert scores == sorted(scores, reverse=True)


def test_chat_modes_link_english_titles_from_store_metadata(offline):
    store = str(offline / "store")
    docs = [{"doc_id": c["doc_id"], "title": c["title"], "title_en": c["title_en"], "text": c["text"],
             "source": "t", "url": "", "license": "x", "language": "ne"} for c in CHUNKS]
    path = offline / "corpus.json"
    path.write_text(json.dumps({"version": "t", "documents": docs}, ensure_ascii=False), encoding="utf-8")
    rs.ingest_json_corpus(str(path), store_dir=store, rebuild=True)
    graph = hr.load_graph(store)
    graph._en_aliases = {}
    assert hr.ensure_english_titles(graph, store) > 0
    assert hr.CHAT_MODES["hybrid"]["rerank"] == "lexical"
    assert hr.CHAT_MODES["hyperrag"]["xling"]["mode"] == "alias"
    en = next(c["title_en"] for c in CHUNKS if c.get("title_en"))
    q = f"Which province is {en} in?"
    out = hr.retrieve_hypergraph(q, top_k=2, hops=1, expand_limit=1, passages=3, store_dir=store,
                                 query_vector=fake_embed([q])[0], xling={"mode": "alias"})
    assert graph.query_entities(q, xling={"mode": "alias"})
    assert 0 < len(out) <= 3
