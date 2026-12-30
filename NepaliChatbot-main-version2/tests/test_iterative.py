"""Iterative (two-round) retrieval: off by default, same passage budget when on."""
import json
import os

from backend import llm
from evaluation import experiment, run_eval
from evaluation import build_eval_index
from tests.test_experiment import project  # noqa: F401 - pytest fixture


def P(key, doc):
    return {"chunk_key": key, "doc_id": doc, "text": f"text {key}"}


def test_merge_rounds_keeps_budget_order_and_no_duplicates():
    first = [P("a", "d1"), P("b", "d2"), P("c", "d3"), P("d", "d4"), P("e", "d5")]
    second = [P("b", "d2"), P("x", "d9"), P("y", "d8")]
    out = experiment.merge_rounds(first, second, budget=5, keep=3)
    assert [p["chunk_key"] for p in out] == ["a", "b", "c", "x", "y"]
    assert [p["round"] for p in out] == [1, 1, 1, 2, 2]
    assert [p["rank"] for p in out] == [1, 2, 3, 4, 5]
    # round 2 finds nothing new: round 1 is returned unchanged
    same = experiment.merge_rounds(first, first[:2], budget=5, keep=3)
    assert [p["chunk_key"] for p in same] == ["a", "b", "c", "d", "e"]


def test_follow_up_query_llm_reader_and_bad_json():
    cfg = dict(experiment.ITERATIVE_DEFAULTS)
    seen = {}

    def reader(prompt, **kw):
        seen["prompt"], seen["kw"] = prompt, kw
        return {"text": json.dumps({"next_query": "  बागमती   प्रदेश "}, ensure_ascii=False)}

    out = experiment.follow_up_query("प्रश्न?", [P("a", "d1")], cfg, reader=reader)
    assert out["next_query"] == "बागमती प्रदेश"
    assert seen["kw"]["json_mode"] is True and "प्रश्न?" in seen["prompt"]
    bad = experiment.follow_up_query("प्रश्न?", [P("a", "d1")], cfg, reader=lambda p, **k: {"text": "no json"})
    assert bad["next_query"] == ""


class FakeGraph:
    nodes = {"काठमाडौं": {"label": "काठमाडौं"}, "बागमती प्रदेश": {"label": "बागमती प्रदेश"},
             "नेपाल": {"label": "नेपाल"}}

    def query_entities(self, text):
        return [n for n in self.nodes if n in text]

    def _index(self):
        return {"नेपाल": list(range(500)), "बागमती प्रदेश": [1, 2], "काठमाडौं": [3]}


def test_follow_up_query_entities_skips_question_entities_and_hubs():
    cfg = dict(experiment.ITERATIVE_DEFAULTS, read="entities")
    passages = [{"text": "काठमाडौं नेपालको राजधानी हो र बागमती प्रदेशमा पर्छ।"}]
    out = experiment.follow_up_query("काठमाडौं कहाँ छ?", passages, cfg, graph=FakeGraph())
    assert out["entities"] == ["बागमती प्रदेश"]  # not the question's entity, not the hub नेपाल


def test_with_iterative_copies_and_leaves_systems_unchanged():
    systems = experiment.main_systems(5)
    it = experiment.with_iterative(systems, "entities", keep=2)
    assert [s["name"] for s in it] == ["rag-iter", "hyperrag-iter", "hybrid-iter"]
    assert it[0]["iterative"] == {"read": "entities", "keep": 2, "query": "next"}
    assert all("iterative" not in s for s in systems)


def test_run_eval_iterative_end_to_end(project, monkeypatch):  # noqa: F811
    cp, qp, tmp = project
    calls = []

    def fake_generate(prompt, system=None, **kw):
        calls.append(prompt)
        if "still be looked up" in prompt:
            return {"text": json.dumps({"next_query": "बागमती प्रदेशको राजधानी"}, ensure_ascii=False)}
        raise AssertionError("no answer generation in a --no-generate run")

    monkeypatch.setattr(llm, "generate", fake_generate)
    build_eval_index.build(str(cp), name="t", log=lambda *a: None)
    assert run_eval.main(["--index", "t", "--questions", str(qp), "--corpus", str(cp),
                          "--no-generate", "--iterative", "llm"]) == 0
    run = next(os.scandir(tmp / "results")).path
    config = json.load(open(os.path.join(run, "config.json"), encoding="utf-8"))
    assert [s["name"] for s in config["systems"]] == ["rag-iter", "hyperrag-iter", "hybrid-iter"]
    for name in ("rag-iter", "hyperrag-iter", "hybrid-iter"):
        rows = [json.loads(l) for l in open(os.path.join(run, "raw", f"{name}.jsonl"), encoding="utf-8")]
        assert all(r["status"] == "ok" for r in rows), [r["error"] for r in rows]
        assert all(r["n_passages"] <= 5 for r in rows)  # same budget as the plain systems
        assert all(r["iterative"]["next_query"] == "बागमती प्रदेशको राजधानी" for r in rows)
    assert len(calls) == 3 * 3  # one reader call per question and system
