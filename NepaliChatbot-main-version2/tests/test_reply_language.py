"""language="auto": the reply follows the script of the question."""
from backend.services import chat_service
from backend.utils.language import detect_reply_language, resolve_language


def test_detect():
    assert detect_reply_language("नेपालको राजधानी कुन हो?") == "ne"
    assert detect_reply_language("What is the capital of Nepal?") == "en"
    assert detect_reply_language("Kathmandu कुन प्रदेशमा पर्छ?") == "ne"      # mostly Devanagari
    assert detect_reply_language("Which province is काठमाडौं in, exactly?") == "en"  # mostly Latin
    assert detect_reply_language("123 ?") == "ne"


def test_explicit_language_is_kept():
    assert resolve_language("en", "नेपाल") == "en"
    assert resolve_language("ne", "Nepal") == "ne"
    assert resolve_language("auto", "Nepal") == "en"


def test_process_chat_uses_detected_language(monkeypatch):
    monkeypatch.setattr(chat_service.memory, "ensure_session_exists", lambda **kw: None)
    monkeypatch.setattr(chat_service.memory, "get_history", lambda **kw: [{"role": "user", "content": "q"}])
    monkeypatch.setattr(chat_service.memory, "add_message", lambda **kw: None)
    monkeypatch.setattr(chat_service.rag, "is_rag_enabled", lambda: False)
    seen = []
    monkeypatch.setattr(chat_service.llm, "get_chat_response",
                        lambda history, user_message, language: seen.append(language) or "ok")
    chat_service.process_chat(None, "What is the capital of Nepal?", "s", "auto")
    chat_service.process_chat(None, "नेपालको राजधानी?", "s", "auto")
    chat_service.process_chat(None, "What is the capital?", "s", "ne")
    assert seen == ["en", "ne", "ne"]
