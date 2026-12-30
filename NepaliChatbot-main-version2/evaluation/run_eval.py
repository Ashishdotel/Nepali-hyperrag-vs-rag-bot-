"""
run_eval.py — RAG vs HyperRAG vs Hybrid RAG experiment runner
--------------------------------------------------------------
Runs every selected question through every system on one experiment index,
generates answers with the same prompt and LLM settings, scores them, and
saves raw and aggregated results.

1. Build an index once (see evaluation/build_eval_index.py):
       python -m evaluation.build_eval_index --name default
2. Main comparison on the test split (verified questions only):
       python -m evaluation.run_eval --index default --split test
3. Retrieval only, no LLM (fast; for development):
       python -m evaluation.run_eval --index default --split dev --no-generate --allow-unverified
4. An ablation, on the dev split:
       python -m evaluation.run_eval --index default --split dev --ablation expansion
5. Resume an interrupted run:
       python -m evaluation.run_eval --resume evaluation/results/<run folder>

Outputs evaluation/results/<run>/:
    config.json        every setting needed to reproduce the run
    raw/<system>.jsonl one record per question (errors included)
    summary.json, summary_overall.csv, summary_by_type.csv,
    summary_by_language.csv, significance.json, failures.csv
    (see evaluation/analyze_results.py)

The old latency demo through the running chat server is still available:
       python -m evaluation.run_eval --chat-api
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.config import settings  # noqa: E402

DEFAULT_QA = os.path.join("evaluation", "datasets", "nepali_qa.json")
DEFAULT_CORPUS = os.path.join("evaluation", "datasets", "corpus.json")
RESULTS_DIR = os.path.join("evaluation", "results")

# Small-talk set used by the original latency demo (--chat-api).
TEST_CASES = [
    "नमस्ते",
    "तपाईंलाई कस्तो छ?",
    "नेपालको राजधानी कुन हो?",
    "नेपालको सबैभन्दा अग्लो हिमाल कुन हो?",
    "नेपालका प्रमुख नदीहरूको नाम बताउनुहोस्।",
    "What is the population of Nepal?",
]


def run_chat_api_demo():
    from evaluation.evaluator import ChatbotEvaluator
    base_url = os.getenv("EVAL_BASE_URL", "http://localhost:8000")
    evaluator = ChatbotEvaluator(base_url=base_url)
    results = evaluator.run(TEST_CASES, use_fresh_session=True)
    evaluator.print_summary(results)
    path = evaluator.save_report(results, output_dir=os.getenv("EVAL_OUTPUT_DIR", "./evaluation/eval_results"))
    print(f"Report saved to: {path}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", default="default", help="name of the index under data/eval_store/")
    p.add_argument("--questions", default=DEFAULT_QA)
    p.add_argument("--corpus", default=DEFAULT_CORPUS)
    p.add_argument("--split", choices=["dev", "test"], help="default: all questions")
    p.add_argument("--limit", type=int)
    p.add_argument("--question-types", nargs="*")
    p.add_argument("--allow-unverified", action="store_true",
                   help="include unverified questions (development only; recorded in config.json)")
    p.add_argument("--budget", type=int, default=5, help="passages in the prompt for every system")
    p.add_argument("--ablation", choices=["expansion", "hops", "expand-limit", "seeds", "fusion", "rerank", "topk"])
    p.add_argument("--systems-config", help="systems.json from evaluation.tune_dev (settings chosen on dev)")
    p.add_argument("--iterative", choices=["llm", "entities"],
                   help="add two-round (iterative) retrieval to every system; off by default")
    p.add_argument("--iterative-keep", type=int, default=3, help="round-1 passages kept before round-2 ones")
    p.add_argument("--iterative-query", choices=["next", "question+next"], default="next")
    p.add_argument("--no-generate", action="store_true", help="retrieval metrics only, no LLM calls")
    p.add_argument("--no-diagnostics", action="store_true")
    p.add_argument("--name", help="run folder name prefix")
    p.add_argument("--resume", help="existing run folder to continue")
    p.add_argument("--chat-api", action="store_true", help="old latency demo through the chat server")
    a = p.parse_args(argv)

    if a.chat_api:
        run_chat_api_demo()
        return 0

    from backend import llm
    from backend.services import hybrid_retrieval as hr
    from backend.services import rag_service
    from evaluation import analyze_results, experiment
    from evaluation.dataset import load_json, select_questions, validate

    # --- dataset: validate first, never run on a broken file ---
    qa = load_json(a.questions)
    errors, warnings, _ = validate(load_json(a.corpus), qa)
    if errors:
        print(f"Dataset has {len(errors)} errors; run python -m evaluation.validate_dataset")
        return 1
    questions = select_questions(qa, split=a.split, verified_only=not a.allow_unverified)
    if a.question_types:
        questions = [q for q in questions if q["question_type"] in a.question_types]
    if a.limit:
        questions = questions[: a.limit]
    if not questions:
        print("No questions selected. Verified questions are required unless --allow-unverified is given.")
        return 1

    # --- index: load once ---
    store = os.path.join(settings.eval_store_dir, a.index)
    stats_path = os.path.join(store, "index_stats.json")
    if not os.path.exists(stats_path):
        print(f"Index '{a.index}' not found. Build it: python -m evaluation.build_eval_index --name {a.index}")
        return 1
    with open(stats_path, encoding="utf-8") as f:
        index_stats = json.load(f)
    # the query must be embedded with the model the index was built with
    settings.rag_embedding_model = index_stats["config"]["embedding_model"]
    rag_service.load_store(store)
    graph = hr.load_graph(store)

    tuned = None
    if a.systems_config:
        with open(a.systems_config, encoding="utf-8") as f:
            tuned = json.load(f)
        if tuned["index_version"] != index_stats["index_version"]:
            print("--systems-config was tuned on a different index version; tune again on this index.")
            return 1
        systems = tuned["systems"]
    else:
        systems = (experiment.ablation_systems(a.ablation, a.budget) if a.ablation
                   else experiment.main_systems(a.budget))

    if a.iterative:
        systems = experiment.with_iterative(systems, a.iterative, keep=a.iterative_keep, query=a.iterative_query)

    if any(s.get("xling") for s in systems):  # English titles for cross-lingual linking
        n_alias = graph.set_english_titles(load_json(a.corpus)["documents"])
        print(f"cross-lingual linking: {n_alias} English title aliases")

    if a.resume:
        run_dir = a.resume
        with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
            old = json.load(f)
        if [s["name"] for s in old["systems"]] != [s["name"] for s in systems]:
            print("Resume: systems differ from the original run; use the same options.")
            return 1
        if old["index"]["version"] != index_stats["index_version"]:
            print("Resume: the index was rebuilt since this run started; start a new run.")
            return 1
    else:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        label = a.name or (a.ablation and f"ablation-{a.ablation}") or "main"
        run_dir = os.path.join(RESULTS_DIR, f"{label}-{a.split or 'all'}-{stamp}")
        os.makedirs(os.path.join(run_dir, "raw"), exist_ok=True)
        config = experiment.run_config(systems, index_stats, qa, a.split, not a.allow_unverified,
                                       len(questions), not a.no_generate,
                                       {"ablation": a.ablation, "budget": a.budget,
                                        "systems_config": a.systems_config,
                                        "question_ids": [q["question_id"] for q in questions],
                                        "dataset_warnings": warnings})
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

    done = {}
    for s in systems:
        done[s["name"]] = {r["question_id"] for r in
                           experiment.read_jsonl(os.path.join(run_dir, "raw", f"{s['name']}.jsonl"))}
    todo = [q for q in questions if not all(q["question_id"] in done[s["name"]] for s in systems)]
    if a.resume:
        print(f"Resuming: {len(questions) - len(todo)} questions already done, {len(todo)} to go")

    generate = None if a.no_generate else llm.generate
    start = time.perf_counter()
    errors_seen = 0
    for i, q in enumerate(todo, start=1):
        pending = [s for s in systems if q["question_id"] not in done[s["name"]]]
        records = experiment.evaluate_question(q, pending, store, graph, generate,
                                               rag_service.embed_texts, diagnostics=not a.no_diagnostics)
        for rec in records:
            errors_seen += rec["status"] == "error"
            experiment.write_jsonl(os.path.join(run_dir, "raw", f"{rec['system']}.jsonl"), [rec])
        if i % 10 == 0 or i == len(todo):
            el = time.perf_counter() - start
            print(f"  {i}/{len(todo)} questions, {errors_seen} errors, {el:.0f}s elapsed")

    summary = analyze_results.analyze(run_dir)
    analyze_results.print_main_table(summary)
    print(f"\nResults: {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
