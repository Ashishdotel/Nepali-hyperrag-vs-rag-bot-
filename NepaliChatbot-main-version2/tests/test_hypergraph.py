import json

import numpy as np

from backend.services import entity_extraction as ee
from backend.services.hypergraph_service import HyperGraphService
from tests.conftest import fake_embed

CHUNKS = [
    {"text": "काठमाडौं नेपालको राजधानी हो। यो सहर बागमती प्रदेशमा पर्छ।", "title": "काठमाडौं",
     "title_en": "Kathmandu", "doc_id": "d1", "source": "c.json", "page": None, "chunk_index": 0},
    {"text": "बागमती प्रदेशको राजधानी हेटौंडा हो।", "title": "बागमती प्रदेश", "title_en": "Bagmati Province",
     "doc_id": "d2", "source": "c.json", "page": None, "chunk_index": 1},
    {"text": "हेटौंडा मकवानपुर जिल्लामा पर्ने सहर हो।", "title": "हेटौंडा", "title_en": "Hetauda",
     "doc_id": "d3", "source": "c.json", "page": None, "chunk_index": 2},
    {"text": "पोखरा गण्डकी प्रदेशको सहर हो।", "title": "पोखरा", "title_en": "Pokhara",
     "doc_id": "d4", "source": "c.json", "page": None, "chunk_index": 3},
]


def test_canonical_key_folds_spelling_variants():
    assert ee.canonical_key("काठमाडौँ") == ee.canonical_key("काठमाडौं")
    assert ee.canonical_key(" Kathmandu, ") == "kathmandu"


def test_gazetteer_matches_with_case_endings_and_aliases():
    g = ee.Gazetteer.from_chunks(CHUNKS)
    found = g.find("काठमाडौंमा बस्ने मानिस बागमती प्रदेशको राजधानी जान्छन्।")
    assert ee.canonical_key("काठमाडौं") in found
    assert ee.canonical_key("बागमती प्रदेश") in found
    assert g.resolve("Kathmandu") == ee.canonical_key("काठमाडौं")
    assert g.resolve("हेटौंडाबाट") == ee.canonical_key("हेटौंडा")
    # a suffix is not stripped from the first word of a multi-word name
    assert ee.canonical_key("बागमती प्रदेश") not in g.find("बागमतीको प्रदेश")


def test_suffix_strip_does_not_damage_unrelated_words():
    g = ee.Gazetteer.from_chunks(CHUNKS)
    assert g.resolve("अमेरिका") is None  # ends in का but is not काठमाडौं etc.


def test_cooccurrence_edges_link_all_entities_in_sentence():
    g = HyperGraphService(graph_path="unused.json")
    g.add_document_chunks(CHUNKS, replace=True, extractor="gazetteer")
    edge = next(e for e in g.hyperedges if e["evidence"].startswith("बागमती प्रदेशको राजधानी"))
    assert set(edge["nodes"]) == {ee.canonical_key("बागमती प्रदेश"), ee.canonical_key("हेटौंडा")}
    assert edge["kind"] == "cooccurrence" and edge["relation"] is None
    # "यो सहर ..." names no entity itself but is linked to its document topic
    topic_edge = next(e for e in g.hyperedges if e["evidence"].startswith("यो सहर"))
    assert ee.canonical_key("काठमाडौं") in topic_edge["nodes"]
    stats = g.stats()
    assert stats["hyperedges"] == len(g.hyperedges) and stats["chunks_without_edges"] == 0


def fake_llm(responses):
    calls = []

    def generate(prompt, **kw):
        calls.append(prompt)
        return {"text": responses.pop(0), "prompt_tokens": 100, "completion_tokens": 20, "llm_ms": 5.0}
    generate.calls = calls
    return generate


def test_llm_facts_are_verified_against_the_chunk(tmp_path):
    raw = json.dumps({"facts": [
        {"statement": "हेटौंडा बागमती प्रदेशको राजधानी हो", "relation": "capital_of",
         "entities": ["हेटौंडा", "बागमती प्रदेश"], "evidence": "बागमती प्रदेशको राजधानी हेटौंडा हो।"},
        {"statement": "invented", "relation": "x", "entities": ["हेटौंडा", "भारत"],
         "evidence": "यो वाक्य अनुच्छेदमा छैन।"},
        {"statement": "unsupported entity", "relation": "x", "entities": ["जनकपुर"],
         "evidence": "बागमती प्रदेशको राजधानी हेटौंडा हो।"},
    ]}, ensure_ascii=False)
    gen = fake_llm([raw])
    g = HyperGraphService(graph_path=str(tmp_path / "g.json"))
    summary = g.add_document_chunks([CHUNKS[1]], replace=True, extractor="llm", generate_fn=gen,
                                    llm_model="m", cache_path=str(tmp_path / "cache.jsonl"),
                                    gazetteer=ee.Gazetteer.from_chunks(CHUNKS))
    assert summary["facts_kept"] == 1
    assert summary["dropped_evidence_not_found"] == 1
    assert summary["dropped_no_supported_entity"] == 1
    assert summary["prompt_tokens"] == 100
    fact = g.hyperedges[0]
    assert fact["kind"] == "fact" and fact["relation"] == "capital_of"
    assert set(fact["nodes"]) == {ee.canonical_key("हेटौंडा"), ee.canonical_key("बागमती प्रदेश")}

    # second build hits the cache: no new LLM call
    g2 = HyperGraphService(graph_path=str(tmp_path / "g2.json"))
    s2 = g2.add_document_chunks([CHUNKS[1]], replace=True, extractor="llm", generate_fn=fake_llm([]),
                                llm_model="m", cache_path=str(tmp_path / "cache.jsonl"),
                                gazetteer=ee.Gazetteer.from_chunks(CHUNKS))
    assert s2["cache_hits"] == 1 and s2["llm_calls"] == 0 and s2["facts_kept"] == 1


def _answer_for(prompt):
    """Deterministic fake LLM: one fact per chunk, from the chunk's first sentence."""
    for c in CHUNKS:
        if c["text"] in prompt:
            first = c["text"].split("।")[0] + "।"
            return json.dumps({"facts": [{"statement": first, "relation": "r", "entities": [c["title"]],
                                          "evidence": first}]}, ensure_ascii=False)
    raise AssertionError("unknown chunk")


def test_parallel_llm_extraction_matches_sequential(tmp_path):
    import threading
    gaz = ee.Gazetteer.from_chunks(CHUNKS)
    seq = HyperGraphService(graph_path=str(tmp_path / "s.json"))
    s1 = seq.add_document_chunks(CHUNKS, replace=True, extractor="llm",
                                 generate_fn=lambda p, **kw: {"text": _answer_for(p), "prompt_tokens": 10,
                                                              "completion_tokens": 5, "llm_ms": 1.0},
                                 llm_model="m", cache_path=str(tmp_path / "seq.jsonl"), gazetteer=gaz)

    used_urls, lock = [], threading.Lock()

    def gen(prompt, base_url=None, **kw):
        with lock:
            used_urls.append(base_url)
        if CHUNKS[3]["text"] in prompt:  # one call fails, e.g. the tunnel dropped
            raise ConnectionError("down")
        return {"text": _answer_for(prompt), "prompt_tokens": 10, "completion_tokens": 5, "llm_ms": 1.0}

    par = HyperGraphService(graph_path=str(tmp_path / "p.json"))
    s2 = par.add_document_chunks(CHUNKS, replace=True, extractor="llm", generate_fn=gen, llm_model="m",
                                 cache_path=str(tmp_path / "par.jsonl"), gazetteer=gaz,
                                 extract_workers=3, extract_base_urls=["http://a", "http://b"])
    assert set(used_urls) >= {"http://a", "http://b"}
    # the failed chunk is retried in the sequential pass, fails again, falls back and is not cached
    assert s2["prefetch_errors"] == 1 and s2["fallback"] == 1
    assert s2["llm_calls"] == 3 and s2["cache_hits"] == 0
    cached = ee.ExtractionCache(str(tmp_path / "par.jsonl")).data
    assert len(cached) == 3
    # the three successful chunks give the same fact edges as the one-at-a-time run
    facts = lambda g: sorted((e["evidence"], tuple(e["nodes"])) for e in g.hyperedges if e["kind"] == "fact")
    assert facts(par) == [f for f in facts(seq) if not f[0].startswith("पोखरा")]
    assert s1["llm_calls"] == 4


def test_llm_entities_mapped_onto_corpus_names_in_gazetteer_mode(tmp_path):
    raw = json.dumps({"facts": [
        # "काठमाडौं नेपाल" is not a title but names two known entities
        {"statement": "s1", "relation": "r", "entities": ["काठमाडौं नेपाल"],
         "evidence": "काठमाडौं नेपालको राजधानी हो।"},
        # only an entity the corpus does not know: dropped in gazetteer mode
        {"statement": "s2", "relation": "r", "entities": ["सहर"], "evidence": "यो सहर बागमती प्रदेशमा पर्छ।"},
        # a case ending on a known title is resolved
        {"statement": "s3", "relation": "r", "entities": ["बागमती प्रदेशमा"],
         "evidence": "यो सहर बागमती प्रदेशमा पर्छ।"},
    ]}, ensure_ascii=False)
    chunk = CHUNKS[0]
    gaz = ee.Gazetteer.from_chunks(CHUNKS)

    def build(mode, cooc):
        g = HyperGraphService(graph_path=str(tmp_path / f"{mode}{cooc}.json"))
        s = g.add_document_chunks([chunk], replace=True, extractor="llm", generate_fn=fake_llm([raw]),
                                  llm_model="m", gazetteer=gaz, llm_entity_mode=mode, llm_add_cooccurrence=cooc)
        return g, s

    g_raw, s_raw = build("raw", False)
    assert s_raw["facts_kept"] == 3
    assert any(ee.canonical_key("सहर") in e["nodes"] for e in g_raw.hyperedges)  # unknown node kept

    g_gaz, s_gaz = build("gazetteer", False)
    assert s_gaz["facts_kept"] == 2 and s_gaz["dropped_no_supported_entity"] == 1
    nodes = [set(e["nodes"]) for e in g_gaz.hyperedges]
    assert {ee.canonical_key("काठमाडौं"), ee.canonical_key("नेपाल")} in nodes
    assert {ee.canonical_key("बागमती प्रदेश")} in nodes
    assert all(n in gaz.labels or n in gaz.alias_to_key.values() for e in nodes for n in e)

    g_both, s_both = build("gazetteer", True)
    kinds = [e["kind"] for e in g_both.hyperedges]
    assert kinds.count("fact") == 2 and kinds.count("cooccurrence") == s_both["cooccurrence_added"] > 0


def test_llm_invalid_json_falls_back_to_gazetteer(tmp_path):
    g = HyperGraphService(graph_path=str(tmp_path / "g.json"))
    s = g.add_document_chunks([CHUNKS[1]], replace=True, extractor="llm", generate_fn=fake_llm(["not json"]),
                              llm_model="m", gazetteer=ee.Gazetteer.from_chunks(CHUNKS))
    assert s["fallback"] == 1 and g.hyperedges and g.hyperedges[0]["kind"] == "cooccurrence"


def test_search_finds_multi_hop_passage_and_records_path(tmp_path):
    g = HyperGraphService(graph_path=str(tmp_path / "g.json"))
    g.add_document_chunks(CHUNKS, replace=True, extractor="gazetteer", embed_fn=fake_embed)
    q = "काठमाडौं रहेको प्रदेशको राजधानी कुन हो?"
    results = g.search(q, query_vector=fake_embed([q])[0], seed_k=1, hops=2, expand_limit=2)
    assert results[0]["doc_id"] == "d1" and results[0]["expanded"] is False
    assert any(r["doc_id"] == "d2" and r["expanded"] for r in results)  # reached via बागमती प्रदेश
    assert len({r["chunk_key"] for r in results}) == len(results)
    assert [r["rank"] for r in results] == list(range(1, len(results) + 1))


def test_save_load_round_trip_and_remove_source(tmp_path):
    g = HyperGraphService(graph_path=str(tmp_path / "g.json"))
    g.add_document_chunks(CHUNKS, replace=True, embed_fn=fake_embed)
    g.save()
    g2 = HyperGraphService(graph_path=str(tmp_path / "g.json"))
    g2.load()
    assert len(g2.hyperedges) == len(g.hyperedges) and g2.edge_vectors.shape[0] == len(g2.hyperedges)
    assert g2.remove_source("c.json") == len(g.hyperedges)
    assert g2.nodes == {} and g2.chunks == {}


def test_llm_retry_recovers_unusable_chunk_and_is_cached_separately(tmp_path):
    good = json.dumps({"facts": [{"statement": "हेटौंडा is the capital of बागमती प्रदेश", "relation": "capital_of",
                                  "entities": ["बागमती प्रदेश", "हेटौंडा"],
                                  "evidence": "बागमती प्रदेशको राजधानी हेटौंडा हो।"}]}, ensure_ascii=False)
    gaz = ee.Gazetteer.from_chunks(CHUNKS)
    gen = fake_llm(["not json", good])
    g = HyperGraphService(graph_path=str(tmp_path / "g.json"))
    s = g.add_document_chunks([CHUNKS[1]], replace=True, extractor="llm", generate_fn=gen, llm_model="m",
                              gazetteer=gaz, cache_path=str(tmp_path / "c.jsonl"), llm_retry_fallback=True)
    assert s["fallback"] == 0 and s["retry_recovered"] == 1 and len(gen.calls) == 2
    assert "earlier answer could not be used" in gen.calls[1]
    assert any(e["kind"] == "fact" for e in g.hyperedges)
    # a rebuild reads both answers from the cache: no new calls
    gen2 = fake_llm([])
    g2 = HyperGraphService(graph_path=str(tmp_path / "g2.json"))
    s2 = g2.add_document_chunks([CHUNKS[1]], replace=True, extractor="llm", generate_fn=gen2, llm_model="m",
                                gazetteer=gaz, cache_path=str(tmp_path / "c.jsonl"), llm_retry_fallback=True)
    assert not gen2.calls and s2["retry_recovered"] == 1
    # off (the default): the same cache gives the old fallback, no retry
    g3 = HyperGraphService(graph_path=str(tmp_path / "g3.json"))
    s3 = g3.add_document_chunks([CHUNKS[1]], replace=True, extractor="llm", generate_fn=fake_llm([]),
                                llm_model="m", gazetteer=gaz, cache_path=str(tmp_path / "c.jsonl"))
    assert s3["fallback"] == 1 and "retry_recovered" not in s3
