"""Entity and fact extraction for the HyperNepaliRAG hypergraph.

Three extractors, chosen with settings.hypergraph_extractor:

basic
    The original baseline: a short list of known names plus a regex for
    capitalised English words. Kept so the thesis can report it.

gazetteer
    Names come from the corpus itself (document titles and their English
    titles), matched in the text with Nepali case endings allowed after the
    name (काठमाडौंमा, नेपालको, पोखराबाट ...). Every sentence that names at
    least one entity becomes a co-occurrence hyperedge. A co-occurrence
    edge says only "these entities are mentioned in this sentence"; it is
    never treated as a semantic relation.

llm
    The local LLM reads each chunk and returns facts as JSON: a short
    statement, a relation label, the entities it links (in base form) and
    the exact supporting sentence. A fact is kept only if its supporting
    sentence is found in the chunk and at least one of its entities appears
    in that sentence. If the call fails or returns invalid JSON, the chunk
    falls back to the gazetteer extractor. Results are cached on disk by
    chunk text, model and prompt version, so rebuilds do not repeat calls.

Entity names are canonicalised (NFC, zero-width characters removed,
chandrabindu folded into anusvara, Latin lower-cased) and resolved to a
gazetteer entry where possible, including after removing a case ending.
"""

import hashlib
import json
import os
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

from backend.services.nepali_text import ZERO_WIDTH, clean_text, find_span, nfc, split_sentences

# ---------------------------------------------------------------------------
# Canonical names
# ---------------------------------------------------------------------------

# Case endings and postpositions that attach to a Nepali noun. Longest first.
NEPALI_SUFFIXES = sorted([
    "हरूलाई", "हरूको", "हरूका", "हरूकी", "हरूमा", "हरूले", "हरूबाट", "हरूसँग", "हरू",
    "लाई", "द्वारा", "देखि", "सम्म", "बाट", "भित्र", "माथि", "मुनि", "तिर", "सँग", "संग",
    "पछि", "अघि", "भन्दा", "जस्तो", "को", "का", "की", "मा", "ले", "नै", "पनि",
], key=len, reverse=True)

_PUNCT_EDGES = "\"'“”‘’()[]{}।॥,;:!?.-–—"


def canonical_key(name: str) -> str:
    """Spelling-insensitive key for an entity name."""
    text = "".join(ch for ch in nfc(name) if ch not in ZERO_WIDTH)
    text = text.replace("\u0901", "\u0902")  # ँ -> ं
    text = " ".join(text.strip().strip(_PUNCT_EDGES).split())
    return "".join(ch.lower() if ch.isascii() else ch for ch in text)


def strip_suffix(word: str) -> List[str]:
    """Possible base forms of a word: the word itself, then without one ending."""
    forms = [word]
    for suffix in NEPALI_SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 2:
            forms.append(word[: -len(suffix)])
    return forms


# ---------------------------------------------------------------------------
# Baseline extractor (unchanged behaviour from the original service)
# ---------------------------------------------------------------------------

KNOWN_ENTITIES = [
    "काठमाडौं", "काठमाडौँ", "नेपाल", "बागमती प्रदेश", "पोखरा", "लुम्बिनी प्रदेश",
    "Kathmandu", "Nepal", "Bagmati Province", "Pokhara", "Lumbini Province",
]
ENTITY_ALIASES = {"काठमाडौँ": "काठमाडौं"}
ENGLISH_ENTITY_PATTERN = re.compile(
    r"\b(?:[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)*(?:\s+[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)*)*)\b"
)
_ENGLISH_STOP = {
    "the", "what", "where", "when", "this", "that", "it", "he", "she", "they", "there",
    "these", "those", "who", "why", "how", "which", "a", "an", "in", "on",
}


def extract_entities_basic(text: str) -> List[str]:
    found: Set[str] = set()
    for entity in KNOWN_ENTITIES:
        if entity.casefold() in (text or "").casefold():
            found.add(ENTITY_ALIASES.get(entity, entity))
    for match in ENGLISH_ENTITY_PATTERN.findall(text or ""):
        if match.casefold() not in _ENGLISH_STOP and len(match) > 2:
            found.add(match)
    return sorted(found, key=str.casefold)


# ---------------------------------------------------------------------------
# Gazetteer built from the corpus
# ---------------------------------------------------------------------------

# Corpus titles that are everyday words (directions and very general nouns).
# They are still nodes for their own article, but a mention of them in other
# sentences is not treated as naming that entity. Report this list in the
# thesis; change it only on the dev split.
GENERIC_TERMS = {
    "पूर्व", "पश्चिम", "उत्तर", "दक्षिण", "नाम", "समय", "मानिस", "क्षेत्र", "देश",
}


def _words(text: str) -> List[str]:
    return [w.strip(_PUNCT_EDGES) for w in nfc(text).split() if w.strip(_PUNCT_EDGES)]


class Gazetteer:
    """Entity names from document titles, with aliases, matched suffix-aware."""

    def __init__(self, generic_terms: Iterable[str] = GENERIC_TERMS):
        self.generic = {canonical_key(t) for t in generic_terms}
        self.labels: Dict[str, str] = {}        # canonical key -> display label
        self.alias_to_key: Dict[str, str] = {}  # alias key -> canonical key
        self._by_first: Dict[str, List[Tuple[List[str], str]]] = {}

    def add(self, label: str, aliases: Iterable[str] = ()) -> Optional[str]:
        label = clean_text(re.sub(r"\s*\([^)]*\)\s*", " ", label or "")).strip()
        if len(label) < 2:
            return None
        key = canonical_key(label)
        self.labels.setdefault(key, label)
        for name in [label] + [a for a in aliases if a]:
            name = clean_text(name)
            if len(name) < 2:
                continue
            akey = canonical_key(name)
            self.alias_to_key.setdefault(akey, key)
            words = [canonical_key(w) for w in _words(name)]
            if words:
                self._by_first.setdefault(words[0], []).append((words, self.alias_to_key[akey]))
        return key

    @classmethod
    def from_chunks(cls, chunks: Iterable[Dict], extra: Iterable[str] = KNOWN_ENTITIES) -> "Gazetteer":
        g = cls()
        # Corpus titles first, so an English alias such as "Kathmandu" maps
        # to the Nepali title instead of becoming a separate entity.
        for c in chunks:
            if c.get("title"):
                g.add(c["title"], [c.get("title_en") or ""])
        for name in extra:
            g.add(ENTITY_ALIASES.get(name, name), [name])
        return g

    def resolve(self, name: str) -> Optional[str]:
        """Canonical key for a name, trying it without a case ending as well."""
        key = canonical_key(name)
        if key in self.alias_to_key:
            return self.alias_to_key[key]
        words = key.split()
        if words:
            for base in strip_suffix(words[-1])[1:]:
                k = " ".join(words[:-1] + [base])
                if k in self.alias_to_key:
                    return self.alias_to_key[k]
        return None

    def find(self, text: str) -> List[str]:
        """Canonical keys of all gazetteer entities named in the text."""
        words = [canonical_key(w) for w in _words(text)]
        found: Set[str] = set()
        for i, word in enumerate(words):
            for form in strip_suffix(word):
                for title_words, key in self._by_first.get(form, ()):
                    n = len(title_words)
                    if n == 1:
                        found.add(key)
                        continue
                    window = words[i:i + n]
                    # only the last word of a multi-word name may carry an ending
                    if len(window) < n or form != word:
                        continue
                    if window[1:-1] != title_words[1:-1]:
                        continue
                    if title_words[-1] in strip_suffix(window[-1]):
                        found.add(key)
        return sorted(found - self.generic)

    def label(self, key: str) -> str:
        return self.labels.get(key, key)


# ---------------------------------------------------------------------------
# Extraction results
# ---------------------------------------------------------------------------

def _edge(kind: str, text: str, nodes: List[str], evidence: str, relation: Optional[str],
          extractor: str) -> Dict:
    return {"kind": kind, "text": text, "nodes": sorted(set(nodes)), "evidence": evidence,
            "relation": relation, "extractor": extractor}


def extract_cooccurrence(chunk: Dict, gazetteer: Optional[Gazetteer], extractor: str = "gazetteer",
                         link_topic: bool = True) -> Tuple[List[Dict], Dict]:
    """One co-occurrence edge per sentence that names an entity.

    link_topic adds the chunk's document title as an entity of each of its
    sentences (a sentence of the काठमाडौं article is about काठमाडौं even when
    it says "यो सहर"). Such links are marked in "topic".
    """
    edges, matched_sentences, sentences = [], 0, split_sentences(chunk.get("text", ""))
    topic = gazetteer.resolve(chunk["title"]) if (gazetteer and link_topic and chunk.get("title")) else None
    for sentence in sentences:
        if extractor == "basic" or gazetteer is None:
            nodes = [canonical_key(e) for e in extract_entities_basic(sentence)]
        else:
            nodes = gazetteer.find(sentence)
        if nodes:
            matched_sentences += 1
        if topic and topic not in nodes:
            nodes = nodes + [topic]
        if nodes:
            edge = _edge("cooccurrence", sentence, nodes, sentence, None, extractor)
            edge["topic"] = topic
            edges.append(edge)
    return edges, {"sentences": len(sentences), "sentences_with_matched_entity": matched_sentences}


LLM_PROMPT_VERSION = "facts-v1"

LLM_SYSTEM = (
    "You extract facts from Nepali encyclopedia passages for a knowledge graph. "
    "Answer with JSON only."
)

LLM_PROMPT = """तलको अनुच्छेदबाट तथ्यहरू निकाल्नुहोस्। (Extract the facts stated in the passage below.)

Rules:
- Use only what the passage says. Do not add outside knowledge.
- Each fact links two or more named entities (places, people, organisations, events, works, concepts).
  A fact about a single entity is allowed only if it states a clear property (for example its capital or date).
- Write every entity name in its base form, without case endings such as मा, को, का, ले, लाई, बाट, हरू.
- "evidence" must be one sentence copied exactly from the passage.
- "relation" is a short label in English, such as capital_of, located_in, part_of, founded_by, born_in, borders.
- At most 8 facts.

Return JSON exactly in this shape:
{{"facts": [{{"statement": "...", "relation": "...", "entities": ["...", "..."], "evidence": "..."}}]}}

Document title: {title}
Passage:
{text}"""


LLM_RETRY_PROMPT_VERSION = "retry-v1"

LLM_RETRY_PROMPT = """तलको अनुच्छेदबाट तथ्यहरू निकाल्नुहोस्। (Extract the facts stated in the passage below.)

An earlier answer could not be used because its entity names were not found in its evidence sentences.
Rules:
- Use only what the passage says. Do not add outside knowledge.
- "evidence" must be one sentence copied exactly, character for character, from the passage.
- Every entity name must be copied exactly as it is written inside that evidence sentence, in the same
  script (Devanagari stays Devanagari). Do not translate names into English, do not use pronouns such
  as उनी or यो, and do not add titles or surnames that the sentence does not contain.
- An entity may keep a case ending (मा, को, ले, लाई, बाट, हरू) if that is how it appears in the sentence.
- Each fact names at least one entity; prefer facts that link two entities.
- "relation" is a short label in English, such as capital_of, located_in, part_of, founded_by, born_in.
- At most 8 facts. If the passage has no such fact, return {{"facts": []}}.

Return JSON exactly in this shape:
{{"facts": [{{"statement": "...", "relation": "...", "entities": ["...", "..."], "evidence": "..."}}]}}

Document title: {title}
Passage:
{text}"""


class ExtractionCache:
    """JSON-lines cache: one line per (model, prompt version, chunk text)."""

    def __init__(self, path: Optional[str]):
        self.path = path
        self.data: Dict[str, Dict] = {}
        self._lock = threading.Lock()
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self.data[row["key"]] = row["value"]

    @staticmethod
    def key(model: str, text: str, title: str) -> str:
        raw = f"{model}\n{LLM_PROMPT_VERSION}\n{title}\n{text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[Dict]:
        return self.data.get(key)

    def put(self, key: str, value: Dict) -> None:
        with self._lock:  # parallel extraction appends from several threads
            self.data[key] = value
            if self.path:
                os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


def parse_llm_facts(raw: str) -> List[Dict]:
    """Parse the model's JSON; raises ValueError if it is not usable."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("no JSON object in LLM output")
    data = json.loads(text[start:end + 1])
    facts = data.get("facts")
    if not isinstance(facts, list):
        raise ValueError("JSON has no 'facts' list")
    return [f for f in facts if isinstance(f, dict)]


def normalize_llm_entity(name: str, gazetteer: Optional[Gazetteer]) -> List[str]:
    """Map an LLM entity onto corpus entities (entity_mode "gazetteer").

    The whole name if it is a known title or alias (case ending allowed),
    otherwise the known entities named inside it ("काठमाडौं महानगरपालिका"
    -> काठमाडौं). Generic words and names the corpus does not know give [].
    """
    if gazetteer is None:
        return []
    resolved = gazetteer.resolve(name)
    if resolved and resolved not in gazetteer.generic:
        return [resolved]
    return gazetteer.find(name)


def facts_to_edges(facts: List[Dict], chunk: Dict, gazetteer: Optional[Gazetteer],
                   entity_mode: str = "raw") -> Tuple[List[Dict], Dict]:
    """Keep only facts whose evidence is in the chunk and whose entities are in the evidence.

    entity_mode "raw" keeps an entity the gazetteer does not know under its
    own key (original behaviour); "gazetteer" maps every entity onto corpus
    entities and drops the rest, so facts from different chunks share nodes.
    """
    edges, counts = [], {"facts_returned": len(facts), "facts_kept": 0,
                         "dropped_evidence_not_found": 0, "dropped_no_supported_entity": 0,
                         "entities_unresolved": 0}
    chunk_text = chunk.get("text", "")
    for fact in facts:
        evidence = find_span(chunk_text, str(fact.get("evidence") or ""))
        if not evidence:
            counts["dropped_evidence_not_found"] += 1
            continue
        ev_key = canonical_key(evidence)
        ev_words = set()
        for w in _words(evidence):
            ev_words.update(strip_suffix(canonical_key(w)))
        nodes = []
        for name in fact.get("entities") or []:
            if not isinstance(name, str) or len(name.strip()) < 2:
                continue
            key = canonical_key(name)
            name_words = key.split()
            supported = key in ev_key or (len(name_words) == 1 and name_words[0] in ev_words)
            if not supported:
                continue
            if entity_mode == "gazetteer":
                mapped = normalize_llm_entity(name, gazetteer)
                if not mapped:
                    counts["entities_unresolved"] += 1
                nodes.extend(mapped)
                continue
            resolved = gazetteer.resolve(name) if gazetteer else None
            nodes.append(resolved or key)
        if not nodes:
            counts["dropped_no_supported_entity"] += 1
            continue
        statement = clean_text(str(fact.get("statement") or evidence))
        relation = clean_text(str(fact.get("relation") or "")) or None
        edges.append(_edge("fact", statement, nodes, evidence, relation, "llm"))
        counts["facts_kept"] += 1
    return edges, counts


def prefetch_llm(chunks: List[Dict], generate: Callable[..., Dict], cache: ExtractionCache,
                 model: str, workers: int, base_urls: Optional[List[str]] = None,
                 log: Optional[Callable[[str], None]] = None) -> Counter:
    """Run the LLM extraction calls for uncached chunks in parallel and cache them.

    Same prompt, options and cache key as extract_llm, so the sequential pass
    that follows reads every successful call from the cache and the graph is
    built exactly as before. Failed calls are not cached; extract_llm retries
    them (and falls back) as usual. Returns llm_calls / token / time totals.
    """
    todo: Dict[str, Dict] = {}
    for chunk in chunks:
        if not (chunk.get("text") or "").strip():
            continue
        key = ExtractionCache.key(model, chunk.get("text", ""), chunk.get("title") or "")
        if cache.get(key) is None:
            todo.setdefault(key, chunk)
    totals: Counter = Counter()
    if not todo:
        return totals
    urls = [u for u in (base_urls or []) if u] or [None]
    lock = threading.Lock()

    def run(i: int, key: str, chunk: Dict) -> None:
        kwargs = {"base_url": urls[i % len(urls)]} if urls[0] else {}
        try:
            out = generate(LLM_PROMPT.format(title=chunk.get("title") or "", text=chunk.get("text", "")),
                           system=LLM_SYSTEM, json_mode=True, max_tokens=1024, **kwargs)
        except Exception:
            with lock:
                totals["prefetch_errors"] += 1
            return
        cache.put(key, {"raw": out.get("text", ""), "prompt_tokens": out.get("prompt_tokens") or 0,
                        "completion_tokens": out.get("completion_tokens") or 0})
        with lock:
            totals["llm_calls"] += 1
            totals["prompt_tokens"] += out.get("prompt_tokens") or 0
            totals["completion_tokens"] += out.get("completion_tokens") or 0
            totals["llm_ms"] += out.get("llm_ms") or 0.0
            done = totals["llm_calls"] + totals["prefetch_errors"]
        if log and done % 50 == 0:
            log(f"  llm extraction: {done}/{len(todo)} chunks")

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for i, (key, chunk) in enumerate(todo.items()):
            pool.submit(run, i, key, chunk)
    return totals


def extract_llm(chunk: Dict, gazetteer: Optional[Gazetteer], generate: Callable[..., Dict],
                cache: Optional[ExtractionCache], model: str, entity_mode: str = "raw",
                add_cooccurrence: bool = False, link_topic: bool = True,
                retry_fallback: bool = False) -> Tuple[List[Dict], Dict]:
    """LLM fact extraction for one chunk, with gazetteer fallback on failure.

    add_cooccurrence also keeps the chunk's gazetteer co-occurrence edges next
    to its fact edges, so the graph contains the gazetteer graph.
    """
    edges, stats = _extract_llm(chunk, gazetteer, generate, cache, model, entity_mode)
    if retry_fallback and stats.get("fallback"):
        r_edges, r_stats = _extract_llm(chunk, gazetteer, generate, cache, model, entity_mode,
                                        prompt=LLM_RETRY_PROMPT,
                                        key_model=f"{model}|{LLM_RETRY_PROMPT_VERSION}")
        stats = {**stats, "retry_calls": r_stats.get("llm_calls", 0),
                 "retry_cache_hits": r_stats.get("cache_hits", 0)}
        for k in ("prompt_tokens", "completion_tokens", "llm_ms"):
            stats[k] = stats.get(k, 0) + r_stats.get(k, 0)
        if not r_stats.get("fallback"):
            edges = r_edges
            stats.update({k: v for k, v in r_stats.items()
                          if k.startswith(("facts_", "dropped_", "entities_"))})
            stats["fallback"] = 0
            stats["retry_recovered"] = 1
    if add_cooccurrence and not stats.get("fallback"):
        co_edges, co = extract_cooccurrence(chunk, gazetteer, link_topic=link_topic)
        edges = edges + co_edges
        stats = {**stats, **co, "cooccurrence_added": len(co_edges)}
    return edges, stats


def _extract_llm(chunk: Dict, gazetteer: Optional[Gazetteer], generate: Callable[..., Dict],
                 cache: Optional[ExtractionCache], model: str, entity_mode: str,
                 prompt: str = None, key_model: str = None) -> Tuple[List[Dict], Dict]:
    prompt = prompt or LLM_PROMPT
    title = chunk.get("title") or ""
    key = ExtractionCache.key(key_model or model, chunk.get("text", ""), title)
    stats = {"llm_calls": 0, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0,
             "llm_ms": 0.0, "fallback": 0, "error": None}
    cached = cache.get(key) if cache else None
    if cached is not None:
        stats["cache_hits"] = 1
        raw = cached.get("raw", "")
    else:
        try:
            out = generate(prompt.format(title=title, text=chunk.get("text", "")),
                           system=LLM_SYSTEM, json_mode=True, max_tokens=1024)
        except Exception as exc:  # network or model error: fall back, do not cache
            stats["fallback"] = 1
            stats["error"] = f"{type(exc).__name__}: {exc}"
            edges, co = extract_cooccurrence(chunk, gazetteer)
            return edges, {**stats, **co}
        stats["llm_calls"] = 1
        stats["prompt_tokens"] = out.get("prompt_tokens") or 0
        stats["completion_tokens"] = out.get("completion_tokens") or 0
        stats["llm_ms"] = out.get("llm_ms") or 0.0
        raw = out.get("text", "")
        if cache:
            cache.put(key, {"raw": raw, "prompt_tokens": stats["prompt_tokens"],
                            "completion_tokens": stats["completion_tokens"]})
    try:
        facts = parse_llm_facts(raw)
    except (ValueError, json.JSONDecodeError) as exc:
        stats["fallback"] = 1
        stats["error"] = f"invalid JSON: {exc}"
        edges, co = extract_cooccurrence(chunk, gazetteer)
        return edges, {**stats, **co}
    edges, counts = facts_to_edges(facts, chunk, gazetteer, entity_mode)
    if not edges:
        stats["fallback"] = 1
        edges, co = extract_cooccurrence(chunk, gazetteer)
        counts.update(co)
    return edges, {**stats, **counts}
