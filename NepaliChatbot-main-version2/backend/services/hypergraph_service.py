"""Build, store, and search the HyperNepaliRAG knowledge graph.

Entity extraction here is a simple starting point. For research experiments,
replace it with a tested multilingual NER method and evaluate its errors.
"""

import json
import math
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Set

import numpy as np


# Configuration

DEFAULT_GRAPH_PATH = os.path.join(
    "data",
    "hypergraph",
    "hypergraph.json"
)

# Add names that actually appear in your document collection.
KNOWN_ENTITIES = [
    "काठमाडौं",
    "काठमाडौँ",
    "नेपाल",
    "बागमती प्रदेश",
    "पोखरा",
    "लुम्बिनी प्रदेश",
    "Kathmandu",
    "Nepal",
    "Bagmati Province",
    "Pokhara",
    "Lumbini Province",
]

# Map alternate spellings to one name.
ENTITY_ALIASES = {
    "काठमाडौँ": "काठमाडौं",
    "Kathmandu": "Kathmandu",
}

# Split Devanagari words, English words, and numbers.
TOKEN_PATTERN = re.compile(
    r"[\u0900-\u097F]+|[A-Za-z][A-Za-z0-9_-]*|\d+"
)

# A rough way to pick up English names; it can also catch false positives.
ENGLISH_ENTITY_PATTERN = re.compile(
    r"\b(?:[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)*"
    r"(?:\s+[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)*)*)\b"
)

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were",
    "what", "who", "where", "when", "why", "how",
    "and", "or", "of", "in", "on", "at", "to",
    "for", "with", "about", "tell", "me", "please",
    "this", "that", "which", "does", "do", "can",
}


# Text helpers

def tokenize(text: str) -> List[str]:
    """Tokenize English and Devanagari text."""
    return [
        token.casefold()
        for token in TOKEN_PATTERN.findall(text or "")
        if token.strip()
    ]


def canonicalize_entity(entity: str) -> str:
    """Normalize known entity aliases."""
    entity = entity.strip()
    return ENTITY_ALIASES.get(
        entity,
        ENTITY_ALIASES.get(entity.casefold(), entity)
    )


def extract_entities(text: str) -> List[str]:
    """
    Extract candidate entities using:
      - A configurable list of known Nepali and English entities.
      - A simple English proper-name pattern.

    This is a baseline heuristic, not a full NER model.
    """
    candidates: Set[str] = set()

    # Check for names from the configured list.
    for entity in KNOWN_ENTITIES:
        if entity.casefold() in text.casefold():
            candidates.add(canonicalize_entity(entity))

    # Pick up possible English names not in the list.
    for match in ENGLISH_ENTITY_PATTERN.findall(text):
        entity = canonicalize_entity(match)

        # Ignore common words that often start a sentence.
        if entity.casefold() not in {
            "the", "what", "where", "when", "this", "that",
            "it", "he", "she", "they", "there", "these", "those",
            "who", "why", "how", "which", "a", "an", "in", "on",
        } and len(entity) > 2:
            candidates.add(entity)

    return sorted(candidates, key=str.casefold)


# Hypergraph storage

class HyperGraphService:
    """Store entities, the passages connecting them, and source details."""

    def __init__(self, graph_path: str = DEFAULT_GRAPH_PATH):
        self.graph_path = graph_path
        self.nodes: Dict[str, Dict] = {}
        self.hyperedges: List[Dict] = []
        self._next_edge_id = 1
        # One L2-normalised embedding per hyperedge, same order as
        # self.hyperedges. None means "not built yet / out of date".
        self.edge_vectors: Optional[np.ndarray] = None

    @property
    def vectors_path(self) -> str:
        return os.path.splitext(self.graph_path)[0] + "_vectors.npy"

    def add_document_chunks(
        self,
        chunks: List[Dict],
        replace: bool = False,
        vectors: Optional[np.ndarray] = None,
    ) -> Dict:
        """Add passages to the graph. Use replace=True for a full rebuild.

        vectors: optional embeddings, one row per chunk (same order as
        `chunks`). Reusing the vectors already computed for FAISS means the
        hypergraph needs no extra embedding calls.
        """
        if replace:
            self.nodes.clear()
            self.hyperedges.clear()
            self._next_edge_id = 1
            self.edge_vectors = None

        added_edges = 0
        new_vecs: List[np.ndarray] = []
        had_vectors = self.edge_vectors is not None or not self.hyperedges

        for idx, chunk in enumerate(chunks):
            text = (chunk.get("text") or "").strip()

            if not text:
                continue

            source = chunk.get("source", "unknown")
            page = chunk.get("page")
            chunk_index = chunk.get("chunk_index")

            entities = extract_entities(text)

            # Passages without any detected entities cannot form an edge.
            if not entities:
                continue

            node_ids = []

            for entity in entities:
                if entity not in self.nodes:
                    self.nodes[entity] = {
                        "id": entity,
                        "label": entity,
                        "sources": [],
                    }

                node_ids.append(entity)

                source_ref = {
                    "source": source,
                    "page": page,
                    "chunk_index": chunk_index,
                }

                if source_ref not in self.nodes[entity]["sources"]:
                    self.nodes[entity]["sources"].append(source_ref)

            # Keep the passage with its entities so retrieval can return context.
            edge = {
                "id": f"he_{self._next_edge_id}",
                "nodes": node_ids,
                "text": text,
                "source": source,
                "page": page,
                "chunk_index": chunk_index,
            }

            self.hyperedges.append(edge)
            self._next_edge_id += 1
            added_edges += 1
            if vectors is not None:
                new_vecs.append(np.asarray(vectors[idx], dtype=np.float32))

        # Keep edge_vectors aligned with hyperedges; otherwise mark stale.
        if vectors is not None and had_vectors and len(new_vecs) == added_edges:
            block = np.vstack(new_vecs) if new_vecs else np.zeros((0, vectors.shape[1]), np.float32)
            norms = np.linalg.norm(block, axis=1, keepdims=True)
            block = block / np.clip(norms, 1e-12, None)
            self.edge_vectors = (
                block if self.edge_vectors is None
                else np.vstack([self.edge_vectors, block])
            )
        elif added_edges:
            self.edge_vectors = None

        return {
            "nodes_added_or_seen": len(self.nodes),
            "hyperedges_added": added_edges,
            "total_hyperedges": len(self.hyperedges),
        }

    def remove_source(self, source: str) -> int:
        """Drop every hyperedge of one source and nodes left without edges."""
        keep = [i for i, e in enumerate(self.hyperedges) if e.get("source") != source]
        removed = len(self.hyperedges) - len(keep)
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
        return removed

    def save(self) -> None:
        """Save the graph to disk."""
        os.makedirs(
            os.path.dirname(self.graph_path) or ".",
            exist_ok=True
        )

        data = {
            "nodes": self.nodes,
            "hyperedges": self.hyperedges,
            "next_edge_id": self._next_edge_id,
        }

        with open(self.graph_path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)

        if (
            self.edge_vectors is not None
            and len(self.edge_vectors) == len(self.hyperedges)
        ):
            np.save(self.vectors_path, self.edge_vectors)
        elif os.path.exists(self.vectors_path):
            os.remove(self.vectors_path)  # stale vectors must not be reused

    def load(self) -> None:
        """Load a saved graph."""
        if not os.path.exists(self.graph_path):
            raise FileNotFoundError(
                f"Hypergraph not found: {self.graph_path}"
            )

        with open(self.graph_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        self.nodes = data.get("nodes", {})
        self.hyperedges = data.get("hyperedges", [])
        self._next_edge_id = data.get(
            "next_edge_id",
            len(self.hyperedges) + 1
        )

        self.edge_vectors = None
        if os.path.exists(self.vectors_path):
            vecs = np.load(self.vectors_path)
            if len(vecs) == len(self.hyperedges):
                self.edge_vectors = vecs.astype(np.float32)

# Retrieval

    def retrieve(
        self,
        query: str,
        top_k: int = 5
    ) -> List[Dict]:
        """Rank passages by word overlap and matching entities.

        This version uses lexical matching only; it does not use embeddings
        or follow connections across multiple hyperedges.
        """
        if not query.strip() or top_k <= 0:
            return []

        query_tokens = {
            token for token in tokenize(query)
            if token not in STOPWORDS and len(token) > 1
        }

        query_entities = set(extract_entities(query))
        results = []

        for edge in self.hyperedges:
            edge_tokens = {
                token for token in tokenize(edge["text"])
                if token not in STOPWORDS and len(token) > 1
            }

            # Check which words from the question appear in this passage.
            token_overlap = query_tokens & edge_tokens

            # Give extra weight to entities named in the question.
            edge_entities = set(edge["nodes"])
            entity_overlap = query_entities & edge_entities

            # Include known names even if entity extraction missed the node.
            matched_known_entities = {
                entity
                for entity in KNOWN_ENTITIES
                if entity.casefold() in edge["text"].casefold()
                and entity in query_entities
            }

            # Use a proportion so longer questions do not automatically score higher.
            lexical_score = (
                len(token_overlap) / len(query_tokens)
                if query_tokens else 0.0
            )

            entity_score = len(
                entity_overlap | matched_known_entities
            )

            score = lexical_score + (2.0 * entity_score)

            if score <= 0:
                continue

            results.append({
                "score": round(score, 4),
                "text": edge["text"],
                "entities": edge["nodes"],
                "source": edge["source"],
                "page": edge["page"],
                "chunk_index": edge["chunk_index"],
                "hyperedge_id": edge["id"],
            })

        results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return results[:top_k]

    # NEW: vector retrieval over hyperedges

    def _edge_result(self, edge: Dict, score: float, **extra) -> Dict:
        result = {
            "score": round(float(score), 4),
            "text": edge["text"],
            "entities": edge["nodes"],
            "source": edge["source"],
            "page": edge["page"],
            "chunk_index": edge["chunk_index"],
            "hyperedge_id": edge["id"],
        }
        result.update(extra)
        return result

    def retrieve_vector(self, query_vector: np.ndarray, top_k: int = 5) -> List[Dict]:
        """Cosine-similarity search over hyperedge embeddings.

        query_vector must come from the SAME embedding model as the edges.
        """
        if self.edge_vectors is None or not len(self.hyperedges) or top_k <= 0:
            return []
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        sims = self.edge_vectors @ q
        order = np.argsort(-sims)[:top_k]
        return [self._edge_result(self.hyperedges[i], sims[i]) for i in order]

    # NEW: multi-hop expansion through shared entities

    def expand(
        self,
        seed_results: List[Dict],
        hops: int = 1,
        limit: int = 2,
    ) -> List[Dict]:
        """Follow shared entities from the seed hyperedges to neighbouring ones.

        Neighbours are ranked by how many seed entities they share, with each
        entity down-weighted by how many hyperedges it appears in, so a hub
        such as "Nepal" does not flood the context.
        """
        if not seed_results or hops <= 0 or limit <= 0:
            return []

        by_id = {e["id"]: e for e in self.hyperedges}
        node_to_edges = defaultdict(list)
        for edge in self.hyperedges:
            for node in edge["nodes"]:
                node_to_edges[node].append(edge["id"])

        seen_ids = {r["hyperedge_id"] for r in seed_results}
        frontier_entities: Set[str] = set()
        for r in seed_results:
            frontier_entities |= set(r["entities"])

        expanded: List[Dict] = []
        for hop in range(1, hops + 1):
            scores: Counter = Counter()
            via: Dict[str, Set[str]] = defaultdict(set)
            for entity in frontier_entities:
                degree = len(node_to_edges.get(entity, []))
                weight = 1.0 / (1.0 + math.log(max(degree, 1)))
                for edge_id in node_to_edges.get(entity, []):
                    if edge_id not in seen_ids:
                        scores[edge_id] += weight
                        via[edge_id].add(entity)

            ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
            new_entities: Set[str] = set()
            for edge_id, score in ranked[:limit]:
                edge = by_id[edge_id]
                expanded.append(self._edge_result(
                    edge,
                    score / (hop + 1),
                    expanded=True,
                    hop=hop,
                    via=sorted(via[edge_id]),
                ))
                seen_ids.add(edge_id)
                new_entities |= set(edge["nodes"])
            frontier_entities = new_entities
            if not frontier_entities or len(expanded) >= limit:
                break

        return expanded[:limit]

    def format_context(
        self,
        results: List[Dict]
    ) -> str:
        """Format retrieved passages and their sources for the LLM."""
        if not results:
            return ""

        sections = []

        for index, result in enumerate(results, start=1):
            sections.append(
                f"[Knowledge {index}]\n"
                f"Entities: {', '.join(result['entities'])}\n"
                f"Source: {result['source']}\n"
                f"Page: {result['page']}\n"
                f"Content: {result['text']}"
            )

        return "\n\n".join(sections)