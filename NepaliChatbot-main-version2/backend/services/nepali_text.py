"""Nepali text helpers shared by ingestion, the hypergraph and evaluation.

Everything here works on Unicode text and never removes Devanagari vowel
signs (matras), the virama or other combining marks. Punctuation is removed
by Unicode category, not with a "word character" regex, because regexes
such as \\W treat some Devanagari combining marks as non-letters.

Functions
    nfc(text)                  Unicode NFC normalisation.
    clean_text(text)           NFC, ASCII pipe used as a danda -> "।",
                               whitespace collapsed, zero-width chars kept.
    normalize_for_match(text)  Aggressive form for comparing answers:
                               NFC, Latin lower-cased, punctuation removed,
                               zero-width joiners removed, spaces collapsed.
    compact(text)              normalize-free form with all whitespace
                               removed, used to find evidence spans that
                               differ only in spacing.
    find_span(haystack, needle) Locate needle in haystack ignoring
                               whitespace differences; returns the exact
                               substring of haystack, or None.
    split_sentences(text)      Sentence split on । ॥ ? ! and on ". " .
    tokenize(text)             Devanagari / Latin / digit tokens.
"""

import re
import unicodedata
from typing import List, Optional

DANDA = "\u0964"          # ।
DOUBLE_DANDA = "\u0965"   # ॥
ZERO_WIDTH = {"\u200c", "\u200d", "\ufeff", "\u200b"}

# Devanagari block, Latin words and digits (ASCII and Devanagari).
TOKEN_PATTERN = re.compile(
    r"[\u0900-\u0963\u0966-\u097F\u200c\u200d]+|[A-Za-z][A-Za-z0-9_'-]*|\d+"
)

# A sentence ends at । ॥ ? ! (optionally followed by closing quotes or
# brackets), or at a full stop that is followed by whitespace. Full stops
# inside numbers such as 3.5 are therefore not split.
_SENTENCE_END = re.compile(
    r"([\u0964\u0965?!]+[\"'\u201d\u2019)\]]*|\.(?=\s))"
)


def nfc(text: Optional[str]) -> str:
    return unicodedata.normalize("NFC", text or "")


def clean_text(text: Optional[str]) -> str:
    """Light cleaning that keeps the text readable and quotable."""
    text = nfc(text)
    # Many Nepali sources type a vertical bar instead of the danda.
    text = re.sub(r"\s*\|\s*", f"{DANDA} ", text)
    # Make sure a danda is followed by a space so sentences stay separable.
    text = re.sub(rf"{DANDA}(?=\S)", f"{DANDA} ", text)
    text = " ".join(text.split())
    return text.strip()


def _is_punct(ch: str) -> bool:
    return unicodedata.category(ch).startswith("P")


def normalize_for_match(text: Optional[str]) -> str:
    """Normalise text for answer comparison (EM, F1, contains-gold)."""
    text = nfc(text)
    out = []
    for ch in text:
        if ch in ZERO_WIDTH:
            continue
        if _is_punct(ch):
            out.append(" ")
            continue
        out.append(ch.lower() if ch.isascii() else ch)
    return " ".join("".join(out).split())


def compact(text: Optional[str]) -> str:
    """NFC text with every whitespace character and zero-width char removed."""
    return "".join(
        ch for ch in nfc(text) if not ch.isspace() and ch not in ZERO_WIDTH
    )


def find_span(haystack: str, needle: str) -> Optional[str]:
    """Find needle in haystack ignoring whitespace; return haystack's own span.

    Returns the exact substring of `haystack` (with its own spacing), so the
    result can be stored as quotable evidence and later checked with a plain
    `in` test against the same document.
    """
    if not needle or not haystack:
        return None
    hay = nfc(haystack)
    keep_idx = [i for i, ch in enumerate(hay) if not ch.isspace() and ch not in ZERO_WIDTH]
    hay_compact = "".join(hay[i] for i in keep_idx)
    target = compact(needle)
    if not target:
        return None
    pos = hay_compact.find(target)
    if pos < 0:
        return None
    start = keep_idx[pos]
    end = keep_idx[pos + len(target) - 1] + 1
    return hay[start:end]


def split_sentences(text: Optional[str]) -> List[str]:
    """Split Nepali (and English) text into sentences, keeping end marks."""
    text = clean_text(text)
    if not text:
        return []
    # With one capturing group, re.split returns text at even positions
    # and the matched sentence end at odd positions.
    parts = _SENTENCE_END.split(text)
    sentences: List[str] = []
    buf = ""
    for i, part in enumerate(parts):
        buf += part or ""
        if i % 2 == 1 and buf.strip():
            sentences.append(buf.strip())
            buf = ""
    if buf.strip():
        sentences.append(buf.strip())
    return sentences


def tokenize(text: Optional[str]) -> List[str]:
    """Tokens for lexical matching: Devanagari words, Latin words, digits."""
    return [t.lower() if t.isascii() else t for t in TOKEN_PATTERN.findall(nfc(text))]
