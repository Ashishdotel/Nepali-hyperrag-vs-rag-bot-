"""Cross-lingual entity linking for English / code-mixed queries (off by default)."""
import numpy as np

from backend.services import entity_extraction as ee
from backend.services.hypergraph_service import HyperGraphService

DOCS = [
    {"title": "टिस्टा नदी", "title_en": "Tista River"},
    {"title": "चीन", "title_en": "China"},
    {"title": "राजधानी", "title_en": "Capital"},
    {"title": "पोखरा उपत्यका", "title_en": "Pokhara Valley"},
]


def graph():
    g = HyperGraphService(graph_path="unused.json")
    for d in DOCS:
        k = ee.canonical_key(d["title"])
        g.nodes[k] = {"id": k, "label": d["title"]}
    g.set_english_titles(DOCS)
    return g


def test_off_by_default_and_alias_mode_links_capitalised_names():
    g = graph()
    q = "Which country borders the Tista River and China?"
    assert g.query_entities(q) == []
    found = g.query_entities(q, xling={"mode": "alias"})
    assert set(found) == {ee.canonical_key("टिस्टा नदी"), ee.canonical_key("चीन")}


def test_lowercase_everyday_words_and_nepali_endings():
    g = graph()
    assert g.link_latin("What is the capital of Nepal?") == []          # lowercase: not a name
    assert g.link_latin("Chinaको उत्तरमा") == [ee.canonical_key("चीन")]  # Nepali ending split off


def test_embedding_step_links_unmatched_names_above_threshold():
    g = graph()
    labels = [g.nodes[k]["label"] for k in g.nodes]

    def embed(texts):
        out = np.zeros((len(texts), len(labels)), np.float32)
        for i, t in enumerate(texts):
            j = labels.index("पोखरा उपत्यका") if t in ("Pokhara", "पोखरा उपत्यका") else (
                labels.index(t) if t in labels else 0)
            out[i, j] = 1.0
        return out

    q = "Which district is Pokhara in?"
    assert g.link_latin(q, mode="alias") == []
    assert g.link_latin(q, mode="alias+embed", threshold=0.9, embed_fn=embed) == [ee.canonical_key("पोखरा उपत्यका")]
    assert g.link_latin("Which district is Pokhara in?", mode="alias+embed", threshold=1.5, embed_fn=embed) == []
