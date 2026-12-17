import copy
import csv
import json

import pytest

from evaluation.dataset import REFUSAL_ANSWER, validate, select_questions
from evaluation.convert_csv import convert

CORPUS = {"documents": [
    {"doc_id": "d1", "title": "काठमाडौं", "text": "काठमाडौं नेपालको राजधानी हो। यो बागमती प्रदेशमा छ।",
     "source": "test", "url": "", "license": "CC BY-SA", "language": "ne"},
    {"doc_id": "d2", "title": "बागमती प्रदेश", "text": "बागमती प्रदेशको राजधानी हेटौंडा हो।",
     "source": "test", "url": "", "license": "CC BY-SA", "language": "ne"},
]}


def q(**kw):
    base = {"question_id": "q1", "question": "नेपालको राजधानी कुन हो?", "expected_answer": "काठमाडौं",
            "answer_aliases": ["Kathmandu"], "question_type": "single-hop", "language": "ne",
            "supporting_document_ids": ["d1"],
            "supporting_evidence": [{"doc_id": "d1", "text": "काठमाडौं नेपालको राजधानी हो।"}],
            "split": "test", "created_by": "human", "verified": True}
    base.update(kw)
    return base


def errors_for(*questions):
    errs, _, _ = validate(CORPUS, {"questions": list(questions)})
    return errs


def test_valid_question_passes():
    assert errors_for(q()) == []


def test_evidence_must_match_document():
    bad = q(supporting_evidence=[{"doc_id": "d1", "text": "पोखरा राजधानी हो"}])
    assert any("not found" in e for e in errors_for(bad))


def test_evidence_doc_must_exist():
    bad = q(supporting_document_ids=["d9"], supporting_evidence=[{"doc_id": "d9", "text": "x"}])
    assert any("not in corpus" in e for e in errors_for(bad))


def test_answer_in_question_rejected():
    assert any("appears in the question" in e for e in errors_for(q(question="काठमाडौं कहाँ छ?")))


def test_duplicate_ids_and_text():
    errs = errors_for(q(), q())
    assert any("duplicate question_id" in e for e in errs)
    assert any("same question text" in e for e in errs)


def test_multi_hop_needs_two_documents():
    mh = q(question_id="q2", question="काठमाडौं रहेको प्रदेशको राजधानी कुन हो?", expected_answer="हेटौंडा",
           answer_aliases=[], question_type="multi-hop")
    assert any("at least 2 documents" in e for e in errors_for(mh))
    mh["supporting_document_ids"] = ["d1", "d2"]
    mh["supporting_evidence"] = [{"doc_id": "d1", "text": "यो बागमती प्रदेशमा छ।"},
                                 {"doc_id": "d2", "text": "बागमती प्रदेशको राजधानी हेटौंडा हो।"}]
    assert errors_for(mh) == []


def test_unanswerable_rules():
    un = q(question="नेपालको राष्ट्रिय खेल कुन हो?", question_type="unanswerable",
           expected_answer=REFUSAL_ANSWER, supporting_document_ids=[], supporting_evidence=[])
    assert errors_for(un) == []
    assert errors_for(dict(un, expected_answer="भलिबल"))


def test_enums_and_types():
    errs = errors_for(q(split="train", question_type="trivia", verified="yes", language="hi"))
    assert len(errs) >= 4


def test_not_nfc_rejected():
    import unicodedata
    decomposed = unicodedata.normalize("NFD", "\u0929 कुन हो?")  # ऩ decomposes, NFC recomposes
    assert any("NFC" in e for e in errors_for(q(question=decomposed)))


def test_select_questions_filters_verified_and_split():
    qa = {"questions": [q(), q(question_id="q2", question="अर्को?", verified=False, split="dev")]}
    assert [x["question_id"] for x in select_questions(qa)] == ["q1"]
    assert [x["question_id"] for x in select_questions(qa, split="dev", verified_only=False)] == ["q2"]


def test_convert_csv_end_to_end(tmp_path):
    path = tmp_path / "qa.csv"
    rows = [
        {"title": "सुगौली सन्धि", "title_en": "Sugauli Treaty", "title_bn": "", "cluster": "historical",
         "full_context": "सुगौली सन्धि नेपाल र कम्पनी बीचको सम्झौता हो।यसले युद्ध अन्त्य गर्‍यो।",
         "context_2line": "सुगौली सन्धि नेपाल र कम्पनी बीचको सम्झौता हो। यसले युद्ध अन्त्य गर्‍यो।",
         "question_2line": "नेपाल र कम्पनी बीचको सम्झौता कुन हो?", "is_cultural": "False"},
        {"title": "पोखरा", "title_en": "Pokhara", "title_bn": "", "cluster": "locations",
         "full_context": "पोखरा एक सहर हो।", "context_2line": "पोखरा एक सहर हो।",
         "question_2line": "पोखरा कहाँ छ?", "is_cultural": "False"},
        {"title": "फेवा ताल", "title_en": "Phewa Lake", "title_bn": "", "cluster": "locations",
         "full_context": "फेवा ताल पोखरामा छ।", "context_2line": "यो पाठ कागजातमा छैन।",
         "question_2line": "पोखराको ठूलो ताल कुन हो?", "is_cultural": "False"},
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    out = tmp_path / "out"
    report = convert(str(path), str(out))
    assert report["documents"] == 3 and report["questions"] == 1
    assert report["skipped_by_reason"] == {"answer appears in the question": 1,
                                           "context_2line not found in full_context": 1}
    corpus = json.loads((out / "corpus.json").read_text(encoding="utf-8"))
    qa = json.loads((out / "nepali_qa.json").read_text(encoding="utf-8"))
    assert qa["questions"][0]["verified"] is False
    assert qa["questions"][0]["expected_answer"] == "सुगौली सन्धि"
    errs, _, _ = validate(corpus, qa)
    assert errs == []
