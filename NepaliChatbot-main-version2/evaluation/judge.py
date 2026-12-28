"""Optional LLM-judged metrics for a finished run.

    python -m evaluation.judge evaluation/results/<run> --judge-model qwen2.5:14b

For every answered record a judge model (use a different model from the
generator, or the judge favours its own style) rates:
    judge_correct   1 if the answer means the same as the gold answer
    judge_faithful  1 if every claim in the answer is supported by the context
    judge_relevant  1 if the answer addresses the question
Scores are stored under metrics.llm_judged in the raw files, kept apart from
the automatic metrics, and the run is re-analysed. Before reporting them,
mark about 30 answers yourself and report how often you agree with the judge.

Refusal rule: a refusal ("मलाई थाहा छैन" ...) to an answerable question is never
correct, whatever the judge says (the judge accepted 14 such refusals on the
75 hard test questions). judge_correct is then 0, the judge's own score is kept
as judge_correct_raw, and judge_refusal_rule = 1. To apply the rule to a run
judged before the rule existed, without new LLM calls and without changing it:

    python -m evaluation.judge evaluation/results/<judged run> --refusal-rule-copy evaluation/results/<new folder>
"""

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend import llm  # noqa: E402
from backend.config import settings  # noqa: E402
from evaluation import analyze_results  # noqa: E402
from evaluation.experiment import read_jsonl  # noqa: E402
from evaluation.metrics import is_refusal  # noqa: E402

JUDGE_PROMPT = """You grade answers to Nepali questions. Reply with JSON only.

Question: {question}
Gold answer: {gold}
Context given to the system:
{context}

System answer: {answer}

Return {{"correct": 0 or 1, "faithful": 0 or 1, "relevant": 0 or 1}} where
correct = the answer means the same as the gold answer (spelling variants are fine);
faithful = every claim in the answer is supported by the context;
relevant = the answer addresses the question."""


def apply_refusal_rule(record: dict) -> bool:
    """Score a judged refusal to an answerable question as wrong. Returns True if changed."""
    judged = (record.get("metrics") or {}).get("llm_judged")
    if not judged or "judge_correct" not in judged or record.get("question_type") == "unanswerable":
        return False
    if not is_refusal(record.get("answer", "")):
        return False
    judged.setdefault("judge_correct_raw", judged["judge_correct"])
    judged["judge_refusal_rule"] = 1.0
    changed = judged["judge_correct"] != 0.0
    judged["judge_correct"] = 0.0
    return changed


def refusal_rule_copy(run_dir: str, out_dir: str) -> dict:
    """Copy a judged run to out_dir and apply the refusal rule there (the original is unchanged)."""
    if os.path.exists(out_dir):
        raise FileExistsError(out_dir)
    shutil.copytree(run_dir, out_dir)
    with open(os.path.join(out_dir, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    changed = {}
    for s in config["systems"]:
        path = os.path.join(out_dir, "raw", f"{s['name']}.jsonl")
        rows = read_jsonl(path)
        changed[s["name"]] = sum(apply_refusal_rule(r) for r in rows)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    config.setdefault("llm_judge", {})["refusal_rule"] = {"source_run": os.path.basename(run_dir.rstrip("/\\")),
                                                         "changed": changed}
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    analyze_results.analyze(out_dir)
    return changed


def judge_run(run_dir: str, judge_model: str, overwrite: bool = False) -> int:
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    if judge_model == config["llm"]["model"]:
        print("Warning: the judge is the same model as the generator.")
    judged = 0
    for s in config["systems"]:
        path = os.path.join(run_dir, "raw", f"{s['name']}.jsonl")
        rows = read_jsonl(path)
        for r in rows:
            if r["status"] != "ok" or "answer" not in r:
                continue
            if r.get("metrics", {}).get("llm_judged") and not overwrite:
                continue
            prompt = JUDGE_PROMPT.format(question=r["question"], gold=r["expected_answer"],
                                         context=r.get("context", "")[:6000], answer=r["answer"])
            try:
                out = llm.generate(prompt, model=judge_model, json_mode=True, max_tokens=64)
                data = json.loads(out["text"])
                r["metrics"]["llm_judged"] = {
                    "judge_correct": float(bool(data.get("correct"))),
                    "judge_faithful": float(bool(data.get("faithful"))),
                    "judge_relevant": float(bool(data.get("relevant"))),
                    "judge_model": judge_model,
                }
                apply_refusal_rule(r)
            except Exception as exc:  # noqa: BLE001 - recorded, not hidden
                r["metrics"]["llm_judged"] = {"judge_error": f"{type(exc).__name__}: {exc}",
                                              "judge_model": judge_model}
            judged += 1
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    config.setdefault("llm_judge", {})["model"] = judge_model
    config["llm_judge"]["temperature"] = settings.llm_temperature
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    analyze_results.analyze(run_dir)
    return judged


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--judge-model")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--refusal-rule-copy", metavar="OUT_DIR",
                   help="apply the refusal rule to a judged run, in a copy; no LLM calls")
    a = p.parse_args(argv)
    if a.refusal_rule_copy:
        print(f"refusals re-scored as wrong: {refusal_rule_copy(a.run_dir, a.refusal_rule_copy)}")
        return
    if not a.judge_model:
        p.error("--judge-model is required")
    print(f"judged {judge_run(a.run_dir, a.judge_model, a.overwrite)} answers")


if __name__ == "__main__":
    main()
