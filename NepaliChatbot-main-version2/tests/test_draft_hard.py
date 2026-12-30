"""Drafting of new hard questions: no overlap, document-level split, checks, resumable output."""
import csv
import json

from evaluation import draft_hard_questions as D

DOCS = {
    "d1": {"doc_id": "d1", "title": "क", "text": "क ले ख लाई चिन्छ।"},
    "d2": {"doc_id": "d2", "title": "ख", "text": "ख को राजधानी ग हो।"},
    "d3": {"doc_id": "d3", "title": "ग", "text": "ग सहर सन् १९५० मा बनेको हो। ग ठूलो छ।"},
}


def pair(a, b, s):
    return {"doc_a": a, "doc_b": b, "sentence_in_a": s}


def test_chains_exclude_used_docs_and_never_share_a_document_across_splits():
    pairs = []
    ids = [f"x{i:02d}" for i in range(30)]
    for i in range(len(ids) - 2):
        pairs.append(pair(ids[i], ids[i + 1], f"s{i}"))
        pairs.append(pair(ids[i], ids[i + 2], f"t{i}"))
    chains = D.chains_from_pairs(pairs, exclude={"x05"})
    assert chains
    where = {}
    for c in chains:
        docs = {c["doc_a"], c["doc_b"], c["doc_c"]}
        assert "x05" not in docs and len(docs) == 3
        for d in docs:
            assert where.setdefault(d, c["split"]) == c["split"]
    assert len({c["doc_c"] for c in chains}) == len(chains)  # each document is C at most once
    assert chains == D.chains_from_pairs(pairs, exclude={"x05"})  # deterministic


def test_duplicate_sentence_chains_are_skipped():
    pairs = [pair("a", "b", "same sentence"), pair("b", "c", "same sentence")]
    assert D.chains_from_pairs(pairs, exclude=set()) == []


def test_auto_check_and_snap():
    good = {"doc_a": "d1", "doc_b": "d2", "doc_c": "d3", "question": "क ले चिन्ने ठाउँको राजधानी कहिले बनेको हो?",
            "answer": "१९५०", "answer_sentence": "ग सहर सन् १९५० मा बनेको हो।"}
    assert D.auto_check(good, DOCS) == []
    named = dict(good, question="ख को राजधानी कहिले बनेको हो?")
    assert any("bridge title" in p for p in D.auto_check(named, DOCS))
    near = dict(good, answer_sentence="ग सहर सन् १९५० मा बनेको थियो।")
    assert "answer sentence not in document C" in D.auto_check(near, DOCS)
    D.snap_sentence(near, DOCS)
    assert near["answer_sentence"] == "ग सहर सन् १९५० मा बनेको हो।" and D.auto_check(near, DOCS) == []


def test_draft_one_retries_once_and_finalize_writes_unverified(tmp_path):
    replies = iter([
        {"question": "ख को राजधानी कहिले बनेको हो?", "answer": "१९५०", "answer_sentence": "ग सहर सन् १९५० मा बनेको हो।"},
        {"question": "क ले चिन्ने ठाउँको राजधानी कहिले बनेको हो?", "answer": "१९५०",
         "answer_sentence": "ग सहर सन् १९५० मा बनेको हो।"},
    ])
    gen = lambda prompt, **kw: {"text": json.dumps(next(replies), ensure_ascii=False)}  # noqa: E731
    ch = {"chain_id": "d1-d2-d3", "doc_a": "d1", "doc_b": "d2", "doc_c": "d3",
          "sent_a": "क ले ख लाई चिन्छ।", "sent_b": "ख को राजधानी ग हो।", "split": "test"}
    rec = D.draft_one(ch, DOCS, gen, "m")
    assert rec["problems"] == [] and rec["first_try"]["problems"]
    (tmp_path / "drafts_raw.jsonl").write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = D.finalize(str(tmp_path), DOCS)
    assert summary["passed_auto_check"] == 1 and summary["test"] == 1
    data = json.loads((tmp_path / "multihop_hard_v3_drafts.json").read_text(encoding="utf-8"))
    q = data["questions"][0]
    assert q["verified"] is False and q["supporting_document_ids"] == ["d1", "d2", "d3"]
    rows = list(csv.DictReader(open(tmp_path / "review_sheet.csv", encoding="utf-8-sig")))
    assert rows[0]["ok_yes_no"] == "" and "【१९५०】" in rows[0]["step3"]
    assert D.read_done(str(tmp_path / "drafts_raw.jsonl")).keys() == {"d1-d2-d3"}  # resume skips it
