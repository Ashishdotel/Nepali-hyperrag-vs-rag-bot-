"""Version 4 drafting: named bridges only, question-only screen, retry, v4 output names."""
import json

from evaluation import draft_hard_questions as v3
from evaluation import draft_hard_questions_v4 as V

DOCS = {
    "d1": {"doc_id": "d1", "title": "क", "text": "क ले खगेन्द्र लाई चिन्छ।"},
    "d2": {"doc_id": "d2", "title": "खगेन्द्र", "text": "खगेन्द्र गण्डकी मा जन्मिए।"},
    "d3": {"doc_id": "d3", "title": "गण्डकी", "text": "गण्डकी को राजधानी पोखरा हो। गण्डकी ठूलो छ।"},
}
CH = {"chain_id": "d1-d2-d3", "doc_a": "d1", "doc_b": "d2", "doc_c": "d3",
      "sent_a": "क ले खगेन्द्र लाई चिन्छ।", "sent_b": "खगेन्द्र गण्डकी मा जन्मिए।", "split": "test"}
GOOD = {"question": "क ले चिन्ने व्यक्ति जन्मिएको प्रदेशको राजधानी कुन हो?", "answer": "पोखरा",
        "answer_sentence": "गण्डकी को राजधानी पोखरा हो।"}


def fake(replies):
    it = iter(replies)
    return lambda prompt, **kw: {"text": json.dumps(next(it), ensure_ascii=False)}


def test_only_named_titles_make_chains(tmp_path):
    gen = fake([{"kinds": {"खगेन्द्र": "named", "गण्डकी": "named", "माकुरा": "general"}}])
    kinds = V.classify_titles(["खगेन्द्र", "गण्डकी", "माकुरा", "२०४७"], gen, "m", str(tmp_path / "k.json"))
    assert kinds == {"खगेन्द्र": "named", "गण्डकी": "named", "माकुरा": "general", "२०४७": "named"}
    # cached: a second call needs no model reply
    assert V.classify_titles(["माकुरा"], fake([]), "m", str(tmp_path / "k.json"))["माकुरा"] == "general"
    by = dict(DOCS, d4={"doc_id": "d4", "title": "माकुरा", "text": "."})
    pairs = [{"doc_a": "d1", "doc_b": "d2", "sentence_in_a": "x"}, {"doc_a": "d2", "doc_b": "d3", "sentence_in_a": "y"},
             {"doc_a": "d2", "doc_b": "d4", "sentence_in_a": "z"}]
    assert V.chain_targets(pairs, set()) == {"d2", "d3", "d4"}
    assert [p["doc_b"] for p in V.named_pairs(pairs, by, kinds)] == ["d2", "d3"]


def test_screen_rejects_two_part_guessable_and_shortcut_questions():
    ok = fake([{"one_question": True, "topics": ["क"]}, {"answerable_alone": False}])
    assert V.screen(dict(CH, **GOOD), DOCS, ok, "m") == []
    two = dict(CH, **dict(GOOD, question="क के हो? साथै पोखरा कहाँ छ?"))
    assert "two questions" in V.screen(two, DOCS, ok_again(), "m")
    guess = fake([{"one_question": True, "topics": ["गण्डकी प्रदेश"]}, {"answerable_alone": True}])
    problems = V.screen(dict(CH, **GOOD), DOCS, guess, "m")
    assert "bridge guessable (गण्डकी)" in problems and "step3 alone answers it" in problems


def ok_again():
    return fake([{"one_question": True, "topics": []}, {"answerable_alone": False}])


def test_draft_one_retries_after_screen_and_finalize_uses_v4_names(tmp_path):
    gen = fake([GOOD, {"one_question": True, "topics": ["खगेन्द्र"]}, {"answerable_alone": False},
                GOOD, {"one_question": True, "topics": ["क"]}, {"answerable_alone": False}])
    rec = V.draft_one(CH, DOCS, gen, "m")
    assert rec["problems"] == [] and len(rec["attempts"]) == 2
    assert rec["attempts"][0]["problems"] == ["bridge guessable (खगेन्द्र)"]
    (tmp_path / "drafts_raw.jsonl").write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    V.finalize(str(tmp_path), DOCS)
    data = json.loads((tmp_path / "multihop_hard_v4_drafts.json").read_text(encoding="utf-8"))
    assert data["name"] == "multihop_hard_v4_drafts"
    assert data["questions"][0]["question_id"] == "mh-hard4-001" and data["questions"][0]["verified"] is False
    import csv
    row = next(csv.DictReader(open(tmp_path / "review_sheet.csv", encoding="utf-8-sig")))
    assert row["bridge1"] == "खगेन्द्र" and row["bridge2"] == "गण्डकी" and row["ok_yes_no"] == ""
    assert row["doc_ids"] == "d1 d2 d3"


def test_shared_generic_word_is_not_a_guessed_bridge():
    assert not V.similar("उपमहानगरपालिका", "घोराही उपमहानगरपालिका")
    assert not V.similar("राज्य", "संयुक्त अधिराज्य")
    assert V.similar("कोशी प्रदेश सरकार", "कोशी प्रदेश")
    assert V.similar("बङ्गाल", "बङ्गालको खाडी") and not V.similar("खाडी", "बङ्गालको खाडी")
