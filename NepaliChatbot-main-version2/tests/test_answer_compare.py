from evaluation import answer_compare as A


def rec(qid, auto, judged=None, qtype="multi_hop"):
    m = {"automatic": auto}
    if judged is not None:
        m["llm_judged"] = judged
    return {"question_id": qid, "question_type": qtype, "metrics": m}


def test_value_reads_automatic_and_judged_metrics():
    r = rec("q1", {"answer_correct": 1, "token_f1": 0.5}, {"judge_correct": 0.0})
    assert A.value(r, "answer_correct") == 1.0
    assert A.value(r, "token_f1") == 0.5
    assert A.value(r, "judge_correct") == 0.0
    assert A.value(rec("q2", {}), "judge_correct") is None


def test_refusals_count_only_answerable_questions():
    recs = [rec("a", {"refused": True}), rec("b", {"refused": False}),
            rec("c", {"refused": True}, qtype="unanswerable")]
    assert A.refusals(recs) == 1


def test_table_skips_missing_pairs_and_reports_holm():
    a = {q: rec(q, {"answer_correct": 0}) for q in "abcd"}
    b = {q: rec(q, {"answer_correct": 1 if q in "ab" else 0}) for q in "abcd"}
    lines = A.table("t", [("rag", a, b)])
    row = next(l for l in lines if l.startswith("| rag"))
    assert "| 4 | 0.000 | 0.500 |" in row
    assert not any("judge_correct" in l for l in lines)
