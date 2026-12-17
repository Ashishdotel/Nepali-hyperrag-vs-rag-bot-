"""Schema, loading and validation for the HyperNepaliRAG evaluation data.

Two JSON files (UTF-8, NFC):

evaluation/datasets/corpus.json
    {"name", "version", "language", "documents": [
        {"doc_id", "title", "text", "source", "url", "license", "language",
         ...optional metadata such as "title_en", "cluster"}]}

evaluation/datasets/nepali_qa.json
    {"name", "version", "language", "corpus_version", "questions": [
        {"question_id", "question", "expected_answer", "answer_aliases",
         "question_type", "language", "supporting_document_ids",
         "supporting_evidence": [{"doc_id", "text"}],
         "split", "created_by", "verified", ...optional "notes"}]}

`validate()` returns (errors, warnings, stats). Errors must be fixed before
an experiment; warnings are reported but do not block.
"""

import json
from collections import Counter
from typing import Dict, List, Tuple

from backend.services.nepali_text import compact, nfc, normalize_for_match

QUESTION_TYPES = ("single-hop", "multi-hop", "comparison", "list", "unanswerable")
SPLITS = ("dev", "test")
LANGUAGES = ("ne", "en", "mixed")
CREATED_BY = ("human", "llm", "llm+human", "csv-import")

# Gold answer for unanswerable questions; also used by the answer prompt.
REFUSAL_ANSWER = "मलाई थाहा छैन"

# Target shares from the research design (used only for the report).
TARGET_SHARES = {
    "single-hop": 0.40,
    "multi-hop": 0.30,
    "comparison": 0.10,
    "list": 0.10,
    "unanswerable": 0.10,
}

DOC_FIELDS = ("doc_id", "title", "text", "source", "url", "license", "language")
QUESTION_FIELDS = (
    "question_id", "question", "expected_answer", "answer_aliases",
    "question_type", "language", "supporting_document_ids",
    "supporting_evidence", "split", "created_by", "verified",
)


def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, data: Dict) -> None:
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _is_nfc(value) -> bool:
    return not isinstance(value, str) or nfc(value) == value


def validate(corpus: Dict, qa: Dict) -> Tuple[List[str], List[str], Dict]:
    errors: List[str] = []
    warnings: List[str] = []

    # ---- corpus ---------------------------------------------------------
    docs = corpus.get("documents")
    if not isinstance(docs, list) or not docs:
        errors.append("corpus: 'documents' must be a non-empty list")
        docs = []
    doc_text: Dict[str, str] = {}
    for i, d in enumerate(docs):
        where = f"corpus[{i}]"
        for field in DOC_FIELDS:
            if field not in d:
                errors.append(f"{where}: missing field '{field}'")
        doc_id = d.get("doc_id")
        if not doc_id:
            continue
        if doc_id in doc_text:
            errors.append(f"{where}: duplicate doc_id '{doc_id}'")
        if not (d.get("text") or "").strip():
            errors.append(f"{doc_id}: empty text")
        for field in ("title", "text"):
            if not _is_nfc(d.get(field)):
                errors.append(f"{doc_id}: '{field}' is not NFC normalised")
        if "\ufffd" in (d.get("text") or ""):
            errors.append(f"{doc_id}: text contains U+FFFD (broken characters)")
        if d.get("license") in (None, "", "unknown"):
            warnings.append(f"{doc_id}: license unknown")
        doc_text[doc_id] = d.get("text") or ""
    license_unknown = sum(1 for w in warnings if w.endswith("license unknown"))
    if license_unknown > 3:
        # Collapse the per-document warning into one line.
        warnings = [w for w in warnings if not w.endswith("license unknown")]
        warnings.append(f"corpus: license unknown for {license_unknown} documents")

    # ---- questions -------------------------------------------------------
    questions = qa.get("questions")
    if not isinstance(questions, list):
        errors.append("qa: 'questions' must be a list")
        questions = []

    seen_ids = set()
    seen_text: Dict[str, str] = {}
    for i, q in enumerate(questions):
        qid = q.get("question_id") or f"#{i}"
        for field in QUESTION_FIELDS:
            if field not in q:
                errors.append(f"{qid}: missing field '{field}'")
        if qid in seen_ids:
            errors.append(f"{qid}: duplicate question_id")
        seen_ids.add(qid)

        qtext = q.get("question") or ""
        answer = q.get("expected_answer") or ""
        qtype = q.get("question_type")
        if not qtext.strip():
            errors.append(f"{qid}: empty question")
        if not answer.strip():
            errors.append(f"{qid}: empty expected_answer")
        for field in ("question", "expected_answer"):
            if not _is_nfc(q.get(field)):
                errors.append(f"{qid}: '{field}' is not NFC normalised")

        key = normalize_for_match(qtext)
        if key in seen_text:
            errors.append(f"{qid}: same question text as {seen_text[key]}")
        else:
            seen_text[key] = qid

        if qtype not in QUESTION_TYPES:
            errors.append(f"{qid}: question_type '{qtype}' not in {QUESTION_TYPES}")
        if q.get("split") not in SPLITS:
            errors.append(f"{qid}: split '{q.get('split')}' not in {SPLITS}")
        if q.get("language") not in LANGUAGES:
            errors.append(f"{qid}: language '{q.get('language')}' not in {LANGUAGES}")
        if q.get("created_by") not in CREATED_BY:
            errors.append(f"{qid}: created_by '{q.get('created_by')}' not in {CREATED_BY}")
        if not isinstance(q.get("verified"), bool):
            errors.append(f"{qid}: verified must be true or false")
        if not isinstance(q.get("answer_aliases", []), list):
            errors.append(f"{qid}: answer_aliases must be a list")

        # The answer must not be given away by the question.
        if qtype != "unanswerable":
            for cand in [answer] + list(q.get("answer_aliases") or []):
                norm = normalize_for_match(cand)
                if norm and norm in key:
                    errors.append(f"{qid}: answer '{cand}' appears in the question")
                    break

        evidence = q.get("supporting_evidence") or []
        ev_docs = []
        for j, ev in enumerate(evidence):
            doc_id = ev.get("doc_id")
            text = ev.get("text") or ""
            if doc_id not in doc_text:
                errors.append(f"{qid}: evidence[{j}] doc_id '{doc_id}' not in corpus")
                continue
            ev_docs.append(doc_id)
            if not text.strip():
                errors.append(f"{qid}: evidence[{j}] has empty text")
            elif compact(text) not in compact(doc_text[doc_id]):
                errors.append(f"{qid}: evidence[{j}] text not found in {doc_id}")

        declared = q.get("supporting_document_ids") or []
        if set(declared) != set(ev_docs) and not any(e.startswith(f"{qid}: evidence") for e in errors):
            errors.append(
                f"{qid}: supporting_document_ids {sorted(set(declared))} "
                f"do not match evidence documents {sorted(set(ev_docs))}"
            )

        distinct = len(set(ev_docs))
        if qtype == "unanswerable":
            if evidence:
                errors.append(f"{qid}: unanswerable question must have no evidence")
            if normalize_for_match(answer) != normalize_for_match(REFUSAL_ANSWER):
                errors.append(f"{qid}: unanswerable expected_answer must be '{REFUSAL_ANSWER}'")
        elif qtype in QUESTION_TYPES:
            if not evidence:
                errors.append(f"{qid}: needs at least one supporting_evidence entry")
            if qtype in ("multi-hop", "comparison") and distinct < 2:
                errors.append(f"{qid}: {qtype} needs evidence from at least 2 documents")

    stats = _stats(docs, questions)
    for qtype in QUESTION_TYPES:
        for split in SPLITS:
            if qtype in ("single-hop", "multi-hop") and stats["questions"] and not stats["by_type_split"].get(f"{qtype}/{split}"):
                warnings.append(f"no {qtype} questions in the {split} split")
    if stats["verified"] < 60:
        warnings.append(f"only {stats['verified']} verified questions (target: at least 60)")
    return errors, warnings, stats


def _stats(docs: List[Dict], questions: List[Dict]) -> Dict:
    by_type = Counter(q.get("question_type") for q in questions)
    by_split = Counter(q.get("split") for q in questions)
    by_type_split = Counter(f"{q.get('question_type')}/{q.get('split')}" for q in questions)
    by_lang = Counter(q.get("language") for q in questions)
    verified = sum(1 for q in questions if q.get("verified") is True)
    verified_by_type = Counter(q.get("question_type") for q in questions if q.get("verified") is True)
    total = len(questions) or 1
    return {
        "documents": len(docs),
        "questions": len(questions),
        "verified": verified,
        "by_type": dict(by_type),
        "verified_by_type": dict(verified_by_type),
        "by_split": dict(by_split),
        "by_type_split": dict(by_type_split),
        "by_language": dict(by_lang),
        "type_share_vs_target": {
            t: {"actual": round(by_type.get(t, 0) / total, 3), "target": share}
            for t, share in TARGET_SHARES.items()
        },
    }


def select_questions(qa: Dict, split: str = None, verified_only: bool = True,
                     limit: int = None) -> List[Dict]:
    """Questions for an experiment run, in file order."""
    out = [
        q for q in qa.get("questions", [])
        if (split is None or q.get("split") == split)
        and (not verified_only or q.get("verified") is True)
    ]
    return out[:limit] if limit else out
