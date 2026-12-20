"""Pick the reply language from the question's script (used for language="auto")."""


def detect_reply_language(text: str) -> str:
    """"ne" if Devanagari letters are at least as many as Latin letters, else "en".
    A mixed question follows its main script; a question with no letters stays Nepali."""
    deva = sum(1 for ch in text if "\u0900" <= ch <= "\u097F")
    latin = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    return "en" if latin > deva else "ne"


def resolve_language(language: str, text: str) -> str:
    return detect_reply_language(text) if (language or "auto") == "auto" else language
