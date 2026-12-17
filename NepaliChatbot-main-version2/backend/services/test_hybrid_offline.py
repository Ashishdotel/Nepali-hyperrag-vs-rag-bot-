"""Offline test: no Ollama needed. Fake embeddings stand in for the real model."""
import os, sys, types, tempfile, hashlib
import numpy as np

# --- stub the backend modules that need faiss/ollama so this runs anywhere ---
cfg = types.SimpleNamespace(retrieval_mode="hybrid", hypergraph_top_k=2,
    hypergraph_expand_hops=1, hypergraph_expand_limit=2, rag_top_k=2)
sys.modules["backend"] = types.ModuleType("backend")
sys.modules["backend.config"] = types.SimpleNamespace(settings=cfg)
sys.modules["backend.utils"] = types.ModuleType("backend.utils")
sys.modules["backend.utils.logger"] = types.SimpleNamespace(
    get_logger=lambda n: types.SimpleNamespace(info=print, warning=print, error=print))
svc = types.ModuleType("backend.services"); sys.modules["backend.services"] = svc

import importlib.util
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
here = os.path.dirname(os.path.abspath(__file__))
svc.nepali_text = load("backend.services.nepali_text", os.path.join(here, "nepali_text.py"))
svc.entity_extraction = load("backend.services.entity_extraction", os.path.join(here, "entity_extraction.py"))
hg = load("backend.services.hypergraph_service", os.path.join(here, "hypergraph_service.py"))
svc.hypergraph_service = hg

def fake_embed(texts):
    vs = []
    for t in texts:
        v = np.zeros(64, np.float32)
        for w in t.lower().replace(".", " ").split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
        vs.append(v / max(np.linalg.norm(v), 1e-9))
    return np.array(vs, np.float32)

chunks = [
 {"text": "Kathmandu is the capital of Nepal. Kathmandu is located in Bagmati Province.", "source": "geo.pdf", "page": 0, "chunk_index": 0},
 {"text": "Bagmati Province contains Lalitpur and Bhaktapur districts near Kathmandu.", "source": "geo.pdf", "page": 1, "chunk_index": 1},
 {"text": "Pokhara is a tourist city in Nepal. Pokhara has Phewa Lake.", "source": "geo.pdf", "page": 2, "chunk_index": 2},
 {"text": "It rains a lot in summer.", "source": "geo.pdf", "page": 3, "chunk_index": 3},
]
path = os.path.join(tempfile.mkdtemp(), "g.json")
g = hg.HyperGraphService(graph_path=path)
print(g.add_document_chunks(chunks, replace=True, vectors=fake_embed([c["text"] for c in chunks])))
assert "It" not in g.nodes, "false-positive 'It' should be filtered"
g.save(); g2 = hg.HyperGraphService(graph_path=path); g2.load()
assert g2.edge_vectors is not None and len(g2.edge_vectors) == len(g2.hyperedges)

q = "Where is Kathmandu located?"
seeds = g2.retrieve_vector(fake_embed([q])[0], top_k=1)
print("seed:", seeds[0]["text"])
exp = g2.expand(seeds, hops=1, limit=2)
for e in exp: print("expanded via", e["via"], "->", e["text"])
assert exp and exp[0]["expanded"]
print("OK")