import unicodedata

from backend.services import nepali_text as nt


def test_nfc_composes_nukta():
    decomposed = "\u0915\u093c"  # क + nukta
    assert nt.nfc(decomposed) == unicodedata.normalize("NFC", decomposed)


def test_clean_text_replaces_pipe_danda_and_spaces():
    assert nt.clean_text("बेरोजगारी भनिन्छ | यसले  समाज") == "बेरोजगारी भनिन्छ। यसले समाज"
    assert nt.clean_text("हो।तिल") == "हो। तिल"


def test_normalize_for_match_keeps_vowel_signs():
    # Punctuation goes, matras and virama stay.
    assert nt.normalize_for_match("हिमालय, काठमाडौं।") == "हिमालय काठमाडौं"
    assert nt.normalize_for_match("सङ्घीय") == "सङ्घीय"
    assert nt.normalize_for_match("Mount EVEREST!") == "mount everest"


def test_normalize_for_match_drops_zero_width():
    assert nt.normalize_for_match("क्\u200dष") == nt.normalize_for_match("क्ष")


def test_find_span_ignores_spacing_and_returns_original():
    doc = "तिल एक बाली हो।तिललाई   धार्मिक रूपले मर्यादा"
    span = nt.find_span(doc, "बाली हो। तिललाई धार्मिक")
    assert span == "बाली हो।तिललाई   धार्मिक"
    assert span in doc
    assert nt.find_span(doc, "छैन") is None


def test_split_sentences_on_danda_and_question_mark():
    s = nt.split_sentences("नेपाल एक देश हो। राजधानी कुन हो? काठमाडौं हो।")
    assert s == ["नेपाल एक देश हो।", "राजधानी कुन हो?", "काठमाडौं हो।"]


def test_split_sentences_keeps_decimal_numbers():
    s = nt.split_sentences("क्षेत्रफल १२.७ प्रतिशत हो। Area is 3.5 km. Next one.")
    assert s == ["क्षेत्रफल १२.७ प्रतिशत हो।", "Area is 3.5 km.", "Next one."]


def test_tokenize_mixed_script():
    assert nt.tokenize("काठमाडौंमा Kathmandu 2025 छ।") == ["काठमाडौंमा", "kathmandu", "2025", "छ"]
