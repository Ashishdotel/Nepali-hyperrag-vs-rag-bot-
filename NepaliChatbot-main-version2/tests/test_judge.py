from evaluation.judge import apply_refusal_rule


def rec(answer, judge_correct=1.0, qtype="multi-hop"):
    return {"answer": answer, "question_type": qtype,
            "metrics": {"llm_judged": {"judge_correct": judge_correct}}}


def test_refusal_judged_correct_becomes_wrong():
    r = rec("मलाई थाहा छैन")
    assert apply_refusal_rule(r) is True
    j = r["metrics"]["llm_judged"]
    assert j["judge_correct"] == 0.0 and j["judge_correct_raw"] == 1.0 and j["judge_refusal_rule"] == 1.0


def test_real_answer_and_unanswerable_are_left_alone():
    r = rec("पोखरा")
    assert apply_refusal_rule(r) is False and r["metrics"]["llm_judged"]["judge_correct"] == 1.0
    u = rec("मलाई थाहा छैन", qtype="unanswerable")
    assert apply_refusal_rule(u) is False and u["metrics"]["llm_judged"]["judge_correct"] == 1.0


def test_unjudged_record_is_ignored():
    assert apply_refusal_rule({"answer": "मलाई थाहा छैन", "metrics": {}}) is False
