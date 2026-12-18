"""End-to-end: build an experiment index, run all three systems, analyse."""
import json
import os

import pytest

from backend import llm
from backend.config import settings
from backend.services import rag_service
from evaluation import analyze_results, build_eval_index, metrics as M, run_eval
from tests.conftest import fake_embed

DOCS = [
    ("d1", "काठमाडौं", "Kathmandu", "काठमाडौं नेपालको राजधानी हो। यो सहर बागमती प्रदेशमा पर्छ।"),
    ("d2", "बागमती प्रदेश", "Bagmati Province", "बागमती प्रदेशको राजधानी हेटौंडा हो।"),
    ("d3", "हेटौंडा", "Hetauda", "हेटौंडा मकवानपुर जिल्लामा पर्ने सहर हो।"),
    ("d4", "पोखरा", "Pokhara", "पोखरा गण्डकी प्रदेशको सहर हो। फेवा ताल पोखरामा छ।"),
]


def q(qid, text, answer, qtype, evidence, split="test"):
    return {"question_id": qid, "question": text, "expected_answer": answer, "answer_aliases": [],
            "question_type": qtype, "language": "ne",
            "supporting_document_ids": sorted({d for d, _ in evidence}),
            "supporting_evidence": [{"doc_id": d, "text": t} for d, t in evidence],
            "split": split, "created_by": "human", "verified": True}


@pytest.fixture
def project(offline, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "eval_store_dir", str(tmp_path / "eval_store"))
    monkeypatch.setattr(run_eval, "RESULTS_DIR", str(tmp_path / "results"))
    corpus = {"version": "t", "documents": [
        {"doc_id": d, "title": t, "title_en": e, "text": x, "source": "test", "url": "", "license": "CC0",
         "language": "ne"} for d, t, e, x in DOCS]}
    qa = {"name": "t", "version": "t", "questions": [
        q("q1", "फेवा ताल कुन सहरमा छ?", "पोखरा", "single-hop", [("d4", "फेवा ताल पोखरामा छ।")]),
        q("q2", "काठमाडौं रहेको प्रदेशको राजधानी कुन हो?", "हेटौंडा", "multi-hop",
          [("d1", "यो सहर बागमती प्रदेशमा पर्छ।"), ("d2", "बागमती प्रदेशको राजधानी हेटौंडा हो।")]),
        q("q3", "नेपालको राष्ट्रिय खेल कुन हो?", "मलाई थाहा छैन", "unanswerable", []),
    ]}
    cp, qp = tmp_path / "corpus.json", tmp_path / "qa.json"
    cp.write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
    qp.write_text(json.dumps(qa, ensure_ascii=False), encoding="utf-8")
    answers = {"फेवा": "पोखरा", "काठमाडौं रहेको": "काठमाडौं", "राष्ट्रिय खेल": "मलाई थाहा छैन"}

    def fake_generate(prompt, system=None, **kw):
        question = prompt.split("प्रश्न (Question):")[1].split("\n")[0]
        text = next(v for k, v in answers.items() if k in question)
        return {"text": text, "prompt_tokens": len(prompt.split()), "completion_tokens": 3, "llm_ms": 1.0}

    monkeypatch.setattr(llm, "generate", fake_generate)
    return cp, qp, tmp_path


def test_build_and_run_main_comparison(project):
    cp, qp, tmp = project
    stats = build_eval_index.build(str(cp), name="t", log=lambda *a: None)
    assert stats["documents"] == 4 and stats["graph"]["hyperedges"] > 0
    assert stats["index_version"] and stats["config"]["extractor"] == "gazetteer"
    assert not rag_service.has_indexed_documents()  # chatbot store untouched

    assert run_eval.main(["--index", "t", "--questions", str(qp), "--corpus", str(cp)]) == 0
    run = next(os.scandir(tmp / "results")).path
    config = json.load(open(os.path.join(run, "config.json"), encoding="utf-8"))
    assert [s["name"] for s in config["systems"]] == ["rag", "hyperrag", "hybrid"]
    assert config["llm"]["temperature"] == settings.llm_temperature and config["index"]["version"]
    for system in ("rag", "hyperrag", "hybrid"):
        rows = [json.loads(l) for l in open(os.path.join(run, "raw", f"{system}.jsonl"), encoding="utf-8")]
        assert [r["question_id"] for r in rows] == ["q1", "q2", "q3"]  # every question, every system
        assert all(r["status"] == "ok" and r["n_passages"] <= 5 for r in rows)
    summary = json.load(open(os.path.join(run, "summary.json"), encoding="utf-8"))
    rag = summary["overall"]["rag"]["automatic"]
    assert rag["answer_correct"]["mean"] == pytest.approx(2 / 3)  # q2 answered wrongly by the fake LLM
    assert summary["failures"]["counts"]["rag"]["evidence_ignored_by_llm"] == 1
    for f in ("summary_overall.csv", "summary_by_type.csv", "significance.csv", "failures.csv",
              "charts/main_comparison.png", "charts/by_question_type.png", "charts/latency.png"):
        assert os.path.exists(os.path.join(run, f)), f


def test_errors_are_recorded_not_skipped(project, monkeypatch):
    cp, qp, tmp = project
    build_eval_index.build(str(cp), name="t", log=lambda *a: None)

    def broken(prompt, **kw):
        raise ConnectionError("ollama down")
    monkeypatch.setattr(llm, "generate", broken)
    assert run_eval.main(["--index", "t", "--questions", str(qp), "--corpus", str(cp), "--name", "err"]) == 0
    run = next(os.scandir(tmp / "results")).path
    rows = [json.loads(l) for l in open(os.path.join(run, "raw", "hybrid.jsonl"), encoding="utf-8")]
    assert len(rows) == 3 and all(r["status"] == "error" and "ollama down" in r["error"] for r in rows)
    summary = json.load(open(os.path.join(run, "summary.json"), encoding="utf-8"))
    assert summary["overall"]["hybrid"]["error_rate"] == 1.0


def test_ablation_and_retrieval_only(project):
    cp, qp, tmp = project
    build_eval_index.build(str(cp), name="t", log=lambda *a: None)
    assert run_eval.main(["--index", "t", "--questions", str(qp), "--corpus", str(cp),
                          "--ablation", "fusion", "--no-generate"]) == 0
    run = next(os.scandir(tmp / "results")).path
    names = [s["name"] for s in json.load(open(os.path.join(run, "config.json")))["systems"]]
    assert names[0] == "hybrid-rrf" and len(names) == 4
    summary = json.load(open(os.path.join(run, "summary.json"), encoding="utf-8"))
    assert "answer_correct" not in summary["overall"]["hybrid-rrf"]["automatic"]
    assert "recall@5" in summary["overall"]["hybrid-rrf"]["automatic"]


def test_unverified_questions_need_explicit_flag(project):
    cp, qp, tmp = project
    data = json.loads(qp.read_text(encoding="utf-8"))
    for item in data["questions"]:
        item["verified"] = False
    qp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    build_eval_index.build(str(cp), name="t", log=lambda *a: None)
    assert run_eval.main(["--index", "t", "--questions", str(qp), "--corpus", str(cp), "--no-generate"]) == 1


def test_metrics_nepali_normalisation_and_stats():
    assert M.exact_match("पोखरा।", "पोखरा") == 1.0
    assert M.token_f1("सुगौली सन्धि हो", "सुगौली सन्धि") == pytest.approx(0.8)
    assert M.is_refusal("मलाई थाहा छैन।")
    r = M.retrieval_metrics(["d9", "d2", "d1"], ["x", "बागमती प्रदेशको राजधानी हेटौंडा हो।", "y"],
                            {"supporting_document_ids": ["d1", "d2"],
                             "supporting_evidence": [{"doc_id": "d2", "text": "बागमती प्रदेशको राजधानी हेटौंडा हो।"}]})
    assert r["recall@1"] == 0 and r["recall@3"] == 1 and r["mrr"] == 0.5 and r["doc_hit"] == 1.0
    assert r["precision@3"] == pytest.approx(2 / 3) and r["evidence_hit"] == 1.0
    assert r["all_gold@1"] == 0.0 and r["all_gold@3"] == 1.0
    assert M.retrieval_metrics(["d1", "d9", "d8", "d2"], ["", "", "", ""],
                               {"supporting_document_ids": ["d1", "d2"]})["all_gold@3"] == 0.0
    same = M.paired_bootstrap([1, 0, 1, 0] * 10, [1, 0, 1, 0] * 10)
    assert same["diff"] == 0 and same["p_value"] == 1.0
    better = M.paired_permutation([0] * 40, [1] * 40)
    assert better["p_value"] < 0.01
    assert M.holm({"a": 0.01, "b": 0.04, "c": 0.5}) == {"a": 0.03, "b": 0.08, "c": 0.5}


def test_llm_judge_scores_are_kept_separate(project, monkeypatch):
    from evaluation import judge
    cp, qp, tmp = project
    build_eval_index.build(str(cp), name="t", log=lambda *a: None)
    run_eval.main(["--index", "t", "--questions", str(qp), "--corpus", str(cp)])
    run = next(os.scandir(tmp / "results")).path
    monkeypatch.setattr(llm, "generate", lambda prompt, **kw: {
        "text": '{"correct": 1, "faithful": 1, "relevant": 1}'})
    assert judge.judge_run(run, "judge-model") == 9
    summary = json.load(open(os.path.join(run, "summary.json"), encoding="utf-8"))
    assert summary["overall"]["rag"]["llm_judged"]["judge_correct"]["mean"] == 1.0
    assert summary["overall"]["rag"]["automatic"]["answer_correct"]["mean"] < 1.0
