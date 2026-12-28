"""Build, store, and search the HyperNepaliRAG hypergraph.

Structure
    node        one entity, keyed by its canonical name (see
                entity_extraction.canonical_key), with a display label,
                aliases and the documents that mention it.
    hyperedge   one fact (LLM extractor) or one sentence (gazetteer / basic
                extractor) that links ALL the entities it names, so it can
                join more than two nodes. Each edge keeps its source chunk,
                document id, page and the exact supporting sentence.
                kind = "fact"          relation stated in the text, evidence
                                       sentence verified in the chunk
                kind = "cooccurrence"  entities named in the same sentence;
                                       not a claimed semantic relation
    chunk       the source passages, so retrieval can return the same
                passage units as conventional RAG.

Retrieval (search)
    1. Seed facts: cosine similarity between the query and each edge, plus
       a bonus for entities named in the query (weighted by rarity).
    2. Expansion: follow shared entities from the seeds for `hops` steps.
       Each entity counts 1 / (1 + ln(degree)), so a hub such as नेपाल adds
       little; neighbours are also weighted by their similarity to the query.
    3. Passages: edges are grouped by source chunk; a chunk scores as its
       best edge, seeds rank before expansions, and the top `passages`
       chunks are returned with the facts that selected them.
"""

import json
import logging
import math
import os
import re
from collections import Counter, defaultdict
from typing import Callable, Dict, Iterable, List, Optional, Set

import numpy as np

from backend.services import entity_extraction as ee
from backend.services.nepali_text import tokenize as _tokenize

DEFAULT_GRAPH_PATH = os.path.join("data", "hypergraph", "hypergraph.json")
logger = logging.getLogger(__name__)

# Kept for code and tests that imported them from here.
KNOWN_ENTITIES = ee.KNOWN_ENTITIES
ENTITY_ALIASES = ee.ENTITY_ALIASES
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "what", "who", "where", "when", "why",
    "how", "and", "or", "of", "in", "on", "at", "to", "for", "with", "about", "tell", "me",
    "please", "this", "that", "which", "does", "do", "can",
    "के", "को", "का", "की", "हो", "छ", "र", "मा", "ले", "लाई", "कुन", "कति", "कहाँ", "कसले",
}


def tokenize(text: str) -> List[str]:
    return _tokenize(text)


def extract_entities(text: str) -> List[str]:
    """Baseline extractor, unchanged (see entity_extraction.extract_entities_basic)."""
    return ee.extract_entities_basic(text)


def chunk_key(chunk: Dict) -> str:
    return f"{chunk.get('source')}#{chunk.get('chunk_index')}"


class HyperGraphService:
    """Entities, fact hyperedges and their source passages."""

    def __init__(self, graph_path: Optional[str] = None):
        self.graph_path = graph_path or DEFAULT_GRAPH_PATH
        self.nodes: Dict[str, Dict] = {}
        self.hyperedges: List[Dict] = []
        self.chunks: Dict[str, Dict] = {}
        self.build_stats: Dict = {}
        self._next_edge_id = 1
        self.edge_vectors: Optional[np.ndarray] = None
        self._node_to_edges: Optional[Dict[str, List[int]]] = None
        self._chunk_to_edges: Optional[Dict[str, List[int]]] = None

    @property
    def vectors_path(self) -> str:
        return os.path.splitext(self.graph_path)[0] + "_vectors.npy"

    # ------------------------------------------------------------------ build

    def add_document_chunks(
        self,
        chunks: List[Dict],
        replace: bool = False,
        vectors: Optional[np.ndarray] = None,
        extractor: str = "gazetteer",
        embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
        generate_fn: Optional[Callable[..., Dict]] = None,
        llm_model: str = "",
        cache_path: Optional[str] = None,
        gazetteer: Optional[ee.Gazetteer] = None,
        link_topic: bool = True,
        progress: Optional[Callable[[int, int], None]] = None,
        extract_workers: int = 1,
        extract_base_urls: Optional[List[str]] = None,
        llm_entity_mode: str = "raw",
        llm_add_cooccurrence: bool = False,
        llm_retry_fallback: bool = False,
    ) -> Dict:
        """Extract entities and facts from chunks and add them to the graph.

        extractor   "basic" | "gazetteer" | "llm"
        vectors     chunk embeddings (same order as chunks). Used for an
                    edge when embed_fn is not given, so no extra embedding
                    calls are needed.
        embed_fn    embeds edge texts (fact statements / sentences); this
                    is the fact-level setting used by experiments.
        generate_fn LLM call for the "llm" extractor (llm.generate).
        """
        if replace:
            self.nodes.clear()
            self.hyperedges.clear()
            self.chunks.clear()
            self._next_edge_id = 1
            self.edge_vectors = None
            self.build_stats = {}
        if extractor == "llm" and generate_fn is None:
            raise ValueError("the llm extractor needs generate_fn")
        if gazetteer is None and extractor != "basic":
            gazetteer = ee.Gazetteer.from_chunks(list(self.chunks.values()) + list(chunks))
        cache = ee.ExtractionCache(cache_path) if extractor == "llm" else None

        totals: Counter = Counter()
        prefetched = 0
        if extractor == "llm" and (extract_workers > 1 or extract_base_urls):
            # Parallel LLM calls fill the cache; the loop below then reads them.
            pre = ee.prefetch_llm(list(chunks), generate_fn, cache, llm_model, extract_workers,
                                  extract_base_urls, log=logger.info)
            prefetched = pre.get("llm_calls", 0)
            totals.update(pre)
        new_edges: List[Dict] = []
        edge_chunk_rows: List[int] = []
        for row, chunk in enumerate(chunks):
            text = (chunk.get("text") or "").strip()
            if not text:
                continue
            key = chunk_key(chunk)
            self.chunks[key] = {k: chunk.get(k) for k in
                                ("text", "doc_id", "title", "source", "page", "chunk_index")}
            if extractor == "llm":
                edges, stats = ee.extract_llm(chunk, gazetteer, generate_fn, cache, llm_model,
                                             llm_entity_mode, llm_add_cooccurrence, link_topic,
                                             retry_fallback=llm_retry_fallback)
                stats = {k: v for k, v in stats.items() if k != "error"}
            elif extractor == "basic":
                edges, stats = ee.extract_cooccurrence(chunk, None, "basic", link_topic=False)
            else:
                edges, stats = ee.extract_cooccurrence(chunk, gazetteer, "gazetteer", link_topic)
                # English proper names in PDFs that the gazetteer does not know
                for edge in edges:
                    extra = [gazetteer.resolve(n) or ee.canonical_key(n)
                             for n in ee.extract_entities_basic(edge["evidence"])]
                    edge["nodes"] = sorted(set(edge["nodes"]) | set(extra))
            totals.update({k: v for k, v in stats.items() if isinstance(v, (int, float))})
            totals["chunks"] += 1
            if not edges:
                totals["chunks_without_entities"] += 1
            for edge in edges:
                edge.update({"source": chunk.get("source", "unknown"), "doc_id": chunk.get("doc_id"),
                             "title": chunk.get("title"), "page": chunk.get("page"),
                             "chunk_index": chunk.get("chunk_index"), "chunk_key": key})
                new_edges.append(edge)
                edge_chunk_rows.append(row)
            if progress:
                progress(row + 1, len(chunks))

        # Nodes
        for edge in new_edges:
            edge["id"] = f"he_{self._next_edge_id}"
            self._next_edge_id += 1
            for node in edge["nodes"]:
                entry = self.nodes.setdefault(node, {
                    "id": node,
                    "label": gazetteer.label(node) if gazetteer else node,
                    "doc_ids": [],
                    "sources": [],
                })
                if edge["doc_id"] and edge["doc_id"] not in entry["doc_ids"]:
                    entry["doc_ids"].append(edge["doc_id"])
                ref = {"source": edge["source"], "page": edge["page"], "chunk_index": edge["chunk_index"]}
                if ref not in entry["sources"]:
                    entry["sources"].append(ref)

        # Edge vectors, kept aligned with self.hyperedges
        had_vectors = self.edge_vectors is not None or not self.hyperedges
        block = None
        if new_edges and embed_fn is not None:
            block = np.asarray(embed_fn([e["text"] for e in new_edges]), dtype=np.float32)
        elif new_edges and vectors is not None:
            block = np.asarray(vectors, dtype=np.float32)[edge_chunk_rows]
        self.hyperedges.extend(new_edges)
        if block is not None and had_vectors:
            block = block / np.clip(np.linalg.norm(block, axis=1, keepdims=True), 1e-12, None)
            self.edge_vectors = block if self.edge_vectors is None else np.vstack([self.edge_vectors, block])
        elif new_edges:
            self.edge_vectors = None
        self._node_to_edges = None

        if prefetched:  # those reads were this run's own parallel calls, not old cache entries
            totals["cache_hits"] -= prefetched
        stats = dict(totals)
        stats["extractor"] = extractor
        stats["edges_added"] = len(new_edges)
        for k, v in stats.items():
            if isinstance(v, (int, float)) and k != "extractor":
                self.build_stats[k] = self.build_stats.get(k, 0) + v
        self.build_stats["extractor"] = extractor
        return {
            "nodes_added_or_seen": len(self.nodes),
            "hyperedges_added": len(new_edges),
            "total_hyperedges": len(self.hyperedges),
            **stats,
        }

    def remove_source(self, source: str) -> int:
        """Drop every hyperedge and chunk of one source, and nodes left without edges."""
        keep = [i for i, e in enumerate(self.hyperedges) if e.get("source") != source]
        removed = len(self.hyperedges) - len(keep)
        self.chunks = {k: c for k, c in self.chunks.items() if c.get("source") != source}
        if not removed:
            return 0
        if self.edge_vectors is not None and len(self.edge_vectors) == len(self.hyperedges):
            self.edge_vectors = self.edge_vectors[keep]
        else:
            self.edge_vectors = None
        self.hyperedges = [self.hyperedges[i] for i in keep]
        used = {n for e in self.hyperedges for n in e["nodes"]}
        self.nodes = {k: v for k, v in self.nodes.items() if k in used}
        for node in self.nodes.values():
            node["sources"] = [s for s in node.get("sources", []) if s.get("source") != source]
        self._node_to_edges = None
        return removed

    # ------------------------------------------------------------ persistence

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.graph_path) or ".", exist_ok=True)
        data = {
            "format": "hypernepalirag-graph-v2",
            "nodes": self.nodes,
            "hyperedges": self.hyperedges,
            "chunks": self.chunks,
            "next_edge_id": self._next_edge_id,
            "build_stats": self.build_stats,
        }
        with open(self.graph_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        if self.edge_vectors is not None and len(self.edge_vectors) == len(self.hyperedges):
            np.save(self.vectors_path, self.edge_vectors)
        elif os.path.exists(self.vectors_path):
            os.remove(self.vectors_path)  # stale vectors must not be reused

    def load(self) -> None:
        if not os.path.exists(self.graph_path):
            raise FileNotFoundError(f"Hypergraph not found: {self.graph_path}")
        with open(self.graph_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.nodes = data.get("nodes", {})
        self.hyperedges = data.get("hyperedges", [])
        self.chunks = data.get("chunks", {})
        self.build_stats = data.get("build_stats", {})
        self._next_edge_id = data.get("next_edge_id", len(self.hyperedges) + 1)
        # Graphs saved by the old version: one edge per chunk, no chunk table.
        for e in self.hyperedges:
            e.setdefault("kind", "cooccurrence")
            e.setdefault("evidence", e.get("text", ""))
            e.setdefault("chunk_key", f"{e.get('source')}#{e.get('chunk_index')}")
            self.chunks.setdefault(e["chunk_key"], {
                "text": e.get("text", ""), "doc_id": e.get("doc_id"), "title": e.get("title"),
                "source": e.get("source"), "page": e.get("page"), "chunk_index": e.get("chunk_index")})
        self.edge_vectors = None
        if os.path.exists(self.vectors_path):
            vecs = np.load(self.vectors_path)
            if len(vecs) == len(self.hyperedges):
                self.edge_vectors = vecs.astype(np.float32)
        self._node_to_edges = None

    # -------------------------------------------------------------- statistics

    def stats(self) -> Dict:
        """Graph statistics for index_stats.json and the thesis."""
        n_edges = len(self.hyperedges)
        sizes = [len(e["nodes"]) for e in self.hyperedges]
        linked = {n for e in self.hyperedges if len(e["nodes"]) > 1 for n in e["nodes"]}
        degrees = Counter(n for e in self.hyperedges for n in e["nodes"])
        return {
            "nodes": len(self.nodes),
            "hyperedges": n_edges,
            "fact_edges": sum(1 for e in self.hyperedges if e.get("kind") == "fact"),
            "cooccurrence_edges": sum(1 for e in self.hyperedges if e.get("kind") == "cooccurrence"),
            "chunks": len(self.chunks),
            "chunks_without_edges": len(set(self.chunks) - {e["chunk_key"] for e in self.hyperedges}),
            "isolated_nodes": len(set(self.nodes) - linked),
            "avg_entities_per_hyperedge": round(sum(sizes) / n_edges, 3) if n_edges else 0.0,
            "max_node_degree": max(degrees.values()) if degrees else 0,
            "top_hubs": [[self.nodes.get(n, {}).get("label", n), d] for n, d in degrees.most_common(10)],
            "relations": dict(Counter(e.get("relation") for e in self.hyperedges
                                      if e.get("relation")).most_common(15)),
            "build": self.build_stats,
        }

    # ---------------------------------------------------------------- helpers

    def _index(self) -> Dict[str, List[int]]:
        if self._node_to_edges is None:
            m: Dict[str, List[int]] = defaultdict(list)
            c: Dict[str, List[int]] = defaultdict(list)
            for i, e in enumerate(self.hyperedges):
                for n in e["nodes"]:
                    m[n].append(i)
                c[e.get("chunk_key")].append(i)
            self._node_to_edges, self._chunk_to_edges = m, c
        return self._node_to_edges

    def _edges_of_chunk(self, key: str) -> List[int]:
        self._index()
        return self._chunk_to_edges.get(key, [])

    def _degree_weight(self, node: str) -> float:
        degree = len(self._index().get(node, ()))
        return 1.0 / (1.0 + math.log(max(degree, 1)))

    # ------------------------------------------------------- cross-lingual linking
    # Optional, off by default (old runs are unchanged). English or Roman-script
    # names in a query ("Pokhara", "Tista River") are linked to the Nepali graph
    # nodes in two steps:
    #   "alias"        the document's English title (corpus field title_en) as an
    #                  alias of its title node; a match must start with a capital
    #                  letter, so everyday words ("capital") do not match;
    #   "alias+embed"  then any capitalised name still unmatched is embedded with
    #                  the index's embedding model and linked to the most similar
    #                  node label if cosine >= threshold (chosen on dev).

    _LATIN = re.compile(r"[A-Za-z][A-Za-z'\u2019.\-]*")
    _EN_STOP = {"what", "which", "who", "whom", "whose", "where", "when", "why", "how", "is", "are",
                "was", "were", "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or",
                "by", "from", "with", "as", "that", "this", "these", "those", "do", "does", "did",
                "it", "its", "be", "been", "has", "have", "had", "during", "between", "among",
                "into", "about", "after", "before", "than", "there", "their", "his", "her",
                "name", "called", "many", "much", "located", "known"}

    def set_english_titles(self, documents: Iterable[Dict]) -> int:
        """English aliases from corpus documents (title -> title_en). Returns the alias count."""
        self.query_entities("")  # builds the query gazetteer
        aliases: Dict[str, str] = {}
        for d in documents:
            en, title = (d.get("title_en") or "").strip(), d.get("title") or ""
            node = self._query_gazetteer.resolve(title) if title else None
            if not en or node not in self.nodes:
                continue
            key = self._latin_key(en.split())
            if key and key not in self._EN_STOP:
                aliases.setdefault(key, node)
        self._en_aliases = aliases
        return len(aliases)

    @staticmethod
    def _latin_key(tokens: List[str]) -> str:
        words = [re.sub(r"('s|\u2019s)$", "", t.lower()).strip(".-'\u2019") for t in tokens]
        words = [w for w in words if w]
        if words and words[0] == "the":
            words = words[1:]
        return " ".join(words)

    def _latin_runs(self, query: str) -> List[List[str]]:
        """Runs of consecutive Roman-script words (Nepali endings and punctuation split runs)."""
        runs, cur = [], []
        for raw in query.split():
            m = self._LATIN.match(raw.strip("\"'\u201c\u201d\u2018(["))
            if m:
                cur.append(m.group(0))
                tail = raw[raw.find(m.group(0)) + len(m.group(0)):]
                if tail and not tail.strip("'\u2019"):
                    continue
                if tail:  # a Nepali ending or punctuation ends the name
                    runs.append(cur); cur = []
            elif cur:
                runs.append(cur); cur = []
        if cur:
            runs.append(cur)
        return runs

    def _label_vectors(self, embed_fn) -> np.ndarray:
        if getattr(self, "_label_vecs", None) is None or len(self._label_keys) != len(self.nodes):
            self._label_keys = list(self.nodes)
            vecs = np.asarray(embed_fn([self.nodes[k].get("label", k) for k in self._label_keys]),
                              dtype=np.float32)
            self._label_vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
        return self._label_vecs

    def link_latin(self, query: str, mode: str = "alias", threshold: float = 0.8,
                   embed_fn: Optional[Callable] = None) -> List[str]:
        """Graph nodes for Roman-script names in the query (see the comment above)."""
        aliases = getattr(self, "_en_aliases", {})
        generic = self._query_gazetteer.generic if getattr(self, "_query_gazetteer", None) else set()
        found, leftovers = set(), []
        for run in self._latin_runs(query):
            i, rest = 0, []
            while i < len(run):
                for n in range(min(5, len(run) - i), 0, -1):
                    seg = run[i:i + n]
                    key = self._latin_key(seg)
                    if seg[0][:1].isupper() and key in aliases:
                        found.add(aliases[key]); i += n
                        if rest:
                            leftovers.append(rest); rest = []
                        break
                else:
                    if run[i][:1].isupper() and run[i].lower() not in self._EN_STOP:
                        rest.append(run[i])
                    elif rest:
                        leftovers.append(rest); rest = []
                    i += 1
            if rest:
                leftovers.append(rest)
        if mode == "alias+embed" and leftovers and embed_fn is not None and self.nodes:
            labels = self._label_vectors(embed_fn)
            spans = [" ".join(t) for t in leftovers]
            q = np.asarray(embed_fn(spans), dtype=np.float32)
            q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
            sims = q @ labels.T
            for row in sims:
                j = int(np.argmax(row))
                if row[j] >= threshold:
                    found.add(self._label_keys[j])
        return sorted(n for n in found if n in self.nodes and n not in generic)

    def query_entities(self, query: str, gazetteer: Optional[ee.Gazetteer] = None,
                       xling: Optional[Dict] = None) -> List[str]:
        """Graph nodes named in the query (suffix-aware, alias-aware).

        xling: optional cross-lingual linking, e.g. {"mode": "alias"} or
        {"mode": "alias+embed", "threshold": 0.8, "embed_fn": fn}.
        """
        if gazetteer is None:
            # built once per graph state; reset whenever edges change
            if getattr(self, "_query_gazetteer", None) is None or self._node_to_edges is None:
                g = ee.Gazetteer()
                for key, node in self.nodes.items():
                    g.add(node.get("label", key))
                self._query_gazetteer = g
                self._index()
            gazetteer = self._query_gazetteer
        found = set(gazetteer.find(query))
        for name in ee.extract_entities_basic(query):
            found.add(gazetteer.resolve(name) or ee.canonical_key(name))
        if xling and xling.get("mode", "off") != "off":
            found.update(self.link_latin(query, xling["mode"], xling.get("threshold", 0.8),
                                         xling.get("embed_fn")))
        return sorted(n for n in found if n in self.nodes)

    def _edge_result(self, i: int, score: float, **extra) -> Dict:
        e = self.hyperedges[i]
        out = {
            "score": round(float(score), 4),
            "text": e["text"],
            "entities": [self.nodes.get(n, {}).get("label", n) for n in e["nodes"]],
            "nodes": e["nodes"],
            "kind": e.get("kind"),
            "relation": e.get("relation"),
            "evidence": e.get("evidence"),
            "source": e.get("source"),
            "doc_id": e.get("doc_id"),
            "title": e.get("title"),
            "page": e.get("page"),
            "chunk_index": e.get("chunk_index"),
            "chunk_key": e.get("chunk_key"),
            "hyperedge_id": e["id"],
        }
        out.update(extra)
        return out

    # ------------------------------------------------------------- retrieval

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """Lexical fallback: word overlap plus matching entities (no embeddings)."""
        if not query.strip() or top_k <= 0:
            return []
        q_tokens = {t for t in tokenize(query) if t not in STOPWORDS and len(t) > 1}
        q_nodes = set(self.query_entities(query))
        results = []
        for i, e in enumerate(self.hyperedges):
            e_tokens = {t for t in tokenize(e["text"]) if t not in STOPWORDS and len(t) > 1}
            lexical = len(q_tokens & e_tokens) / len(q_tokens) if q_tokens else 0.0
            entity = sum(self._degree_weight(n) for n in q_nodes & set(e["nodes"]))
            score = lexical + 2.0 * entity
            if score > 0:
                results.append(self._edge_result(i, score))
        results.sort(key=lambda r: r["score"], reverse=True)
        return results[:top_k]

    def retrieve_vector(self, query_vector: np.ndarray, top_k: int = 5,
                        query_nodes: Iterable[str] = (), entity_weight: float = 0.0) -> List[Dict]:
        """Cosine similarity over edge embeddings, plus an optional entity bonus."""
        if self.edge_vectors is None or not self.hyperedges or top_k <= 0:
            return []
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        sims = self.edge_vectors @ q
        scores = sims.copy()
        q_nodes = set(query_nodes)
        if entity_weight and q_nodes:
            idx = self._index()
            for n in q_nodes:
                w = entity_weight * self._degree_weight(n)
                for i in idx.get(n, ()):
                    scores[i] += w
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [self._edge_result(int(i), scores[i], similarity=round(float(sims[i]), 4),
                                  matched_entities=sorted(q_nodes & set(self.hyperedges[int(i)]["nodes"])))
                for i in order]

    def expand(self, seed_results: List[Dict], hops: int = 1, limit: int = 2,
               query_vector: Optional[np.ndarray] = None) -> List[Dict]:
        """Follow shared entities from the seeds to neighbouring hyperedges.

        A neighbour scores the sum of 1 / (1 + ln(degree)) over the entities
        it shares with the frontier; with query_vector the score is scaled
        by (1 + cosine similarity to the query) so off-topic neighbours of a
        hub rank lower.
        """
        if not seed_results or hops <= 0 or limit <= 0:
            return []
        id_to_i = {e["id"]: i for i, e in enumerate(self.hyperedges)}
        idx = self._index()
        sims = None
        if query_vector is not None and self.edge_vectors is not None:
            q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
            sims = self.edge_vectors @ (q / max(float(np.linalg.norm(q)), 1e-12))
        seen = {r["hyperedge_id"] for r in seed_results}
        seen_chunks = {r.get("chunk_key") for r in seed_results}
        # The whole seed passage goes into the prompt, so every entity it
        # names (not only those of the matching sentence) can be followed.
        frontier: Set[str] = set()
        for r in seed_results:
            frontier |= set(r.get("nodes") or self.hyperedges[id_to_i[r["hyperedge_id"]]]["nodes"])
        for key in seen_chunks:
            for i in self._edges_of_chunk(key):
                frontier |= set(self.hyperedges[i]["nodes"])
                seen.add(self.hyperedges[i]["id"])

        expanded: List[Dict] = []
        for hop in range(1, hops + 1):
            scores: Counter = Counter()
            via: Dict[int, Set[str]] = defaultdict(set)
            for node in frontier:
                w = self._degree_weight(node)
                for i in idx.get(node, ()):
                    if self.hyperedges[i]["id"] not in seen:
                        scores[i] += w
                        via[i].add(node)
            if sims is not None:
                for i in list(scores):
                    scores[i] *= 1.0 + float(sims[i])
            ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
            new_frontier: Set[str] = set()
            for i, score in ranked:
                if len(expanded) >= limit:
                    break
                e = self.hyperedges[i]
                seen.add(e["id"])
                if e.get("chunk_key") in seen_chunks:
                    continue  # same passage already selected
                seen_chunks.add(e.get("chunk_key"))
                for j in self._edges_of_chunk(e.get("chunk_key")):  # the whole new passage
                    new_frontier |= set(self.hyperedges[j]["nodes"])
                    seen.add(self.hyperedges[j]["id"])
                expanded.append(self._edge_result(
                    i, score / (hop + 1), expanded=True, hop=hop,
                    via=[self.nodes.get(n, {}).get("label", n) for n in sorted(via[i])]))
                new_frontier |= set(e["nodes"])
            frontier = new_frontier - frontier
            if not frontier or len(expanded) >= limit:
                break
        return expanded[:limit]

    def search(self, query: str, query_vector: Optional[np.ndarray] = None, seed_k: int = 4,
               hops: int = 1, expand_limit: int = 2, passages: Optional[int] = None,
               entity_weight: float = 0.3, xling: Optional[Dict] = None) -> List[Dict]:
        """Hypergraph retrieval returning passages (chunks), best first.

        Seeds are the top `seed_k` edges by similarity + entity bonus.
        Expansion adds up to `expand_limit` edges from other passages.
        The result holds at most `passages` chunks (default seed_k +
        expand_limit), each with the facts that selected it, "rank",
        "retriever": "hypergraph", "expanded", "hop" and "via".
        """
        passages = passages or (seed_k + expand_limit)
        q_nodes = self.query_entities(query, xling=xling)
        if query_vector is not None and self.edge_vectors is not None:
            # take more edges than needed: several may come from one chunk
            seeds_all = self.retrieve_vector(query_vector, top_k=max(seed_k * 4, seed_k),
                                             query_nodes=q_nodes, entity_weight=entity_weight)
        else:
            seeds_all = self.retrieve(query, top_k=max(seed_k * 4, seed_k))
        seeds, seed_chunks = [], set()
        for r in seeds_all:
            if r["chunk_key"] not in seed_chunks:
                seed_chunks.add(r["chunk_key"])
                seeds.append(r)
            if len(seeds) >= seed_k:
                break
        expanded = self.expand(seeds, hops=hops, limit=expand_limit, query_vector=query_vector)

        results: List[Dict] = []
        by_chunk: Dict[str, Dict] = {}
        for r in seeds + expanded:
            key = r["chunk_key"]
            if key not in by_chunk:
                chunk = dict(self.chunks.get(key) or {"text": r["evidence"]})
                chunk.update({"score": r["score"], "retriever": "hypergraph",
                              "expanded": bool(r.get("expanded")), "hop": r.get("hop", 0),
                              "via": r.get("via", []), "facts": [], "chunk_key": key,
                              "query_entities": [self.nodes[n]["label"] for n in q_nodes]})
                by_chunk[key] = chunk
                results.append(chunk)
            by_chunk[key]["facts"].append({k: r.get(k) for k in
                                           ("hyperedge_id", "kind", "relation", "text", "entities", "score")})
        results = results[:passages]
        for rank, r in enumerate(results, start=1):
            r["rank"] = rank
        return results

    # ---------------------------------------------------------------- context

    def format_context(self, results: List[Dict]) -> str:
        if not results:
            return ""
        sections = []
        for index, result in enumerate(results, start=1):
            sections.append(
                f"[Knowledge {index}]\n"
                f"Entities: {', '.join(result.get('entities', []))}\n"
                f"Source: {result.get('source')}\n"
                f"Page: {result.get('page')}\n"
                f"Content: {result.get('text')}"
            )
        return "\n\n".join(sections)
