"""
reproduce.py - rebuild the experiment indexes and rerun the frozen evaluations.

    python -m evaluation.reproduce                 # print the plan, run nothing
    python -m evaluation.reproduce --run           # run it
    python -m evaluation.reproduce --run --only index nepali
    python -m evaluation.reproduce --run --with-generation   # also the slow LLM answers (~2 h on CPU)

Indexes are built in a separate store (default data/eval_store_repro), so the
original data/eval_store is never touched; the LLM extraction cache is copied
from it when present, so the fact graph is rebuilt without new LLM calls.
Every run uses the frozen, dev-tuned systems files that the reported results
used (an index rebuilt from the same corpus and settings has the same
index_version, so run_eval accepts them). Result folders start with "repro-";
old result folders are never changed. The plan and every command's exit code
are written to evaluation/results/repro-<time>.log.

Groups: index, nepali (single-hop, two-hop, hard test), language (English and
code-mixed, human-checked), ablation, budget10, improved (Hybrid with the
lexical reranker; English/mixed with cross-lingual linking), analysis (power),
generation.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time

PY = sys.executable
R = os.path.join("evaluation", "results")
D = os.path.join("evaluation", "datasets")
TUNED_ENT = os.path.join(R, "tune-bge-m3-20261218-235238", "systems.json")
TUNED_FACT = os.path.join(R, "tune-bge-m3-llm-norm-cooc-20261218-235520", "systems.json")
ENT, FACT = "bge-m3", "bge-m3-llm-norm-cooc"


def ev(index, questions, split, systems, name, *extra):
    return [PY, "-m", "evaluation.run_eval", "--index", index, "--questions", questions,
            "--split", split, "--systems-config", systems, "--no-generate", "--name", f"repro-{name}", *extra]


def plan():
    sh = os.path.join(D, "nepali_qa.json")
    mh = os.path.join(D, "multihop_drafts.json")
    hard = os.path.join(D, "multihop_hard_v2_checked.json")
    steps = [
        ("index", [PY, "-m", "evaluation.build_eval_index", "--name", ENT, "--embedding-model", "bge-m3",
                   "--extractor", "gazetteer"]),
        ("index", [PY, "-m", "evaluation.build_eval_index", "--name", FACT, "--embedding-model", "bge-m3",
                   "--extractor", "llm", "--llm-entity-mode", "gazetteer", "--llm-add-cooccurrence"]),
    ]
    for idx, tuned in ((ENT, TUNED_ENT), (FACT, TUNED_FACT)):
        steps += [
            ("nepali", ev(idx, sh, "test", tuned, f"{idx}-sh-test", "--limit", "200", "--allow-unverified")),
            ("nepali", ev(idx, mh, "test", tuned, f"{idx}-mh-test")),
            ("nepali", ev(idx, hard, "test", tuned, f"{idx}-hard75-test")),
        ]
    for lang in ("en", "mixed"):
        steps += [
            ("language", ev(ENT, os.path.join(D, f"multihop_test47_{lang}_checked.json"), "test", TUNED_ENT,
                            f"lang-2hop-{lang}-checked")),
            ("language", ev(ENT, os.path.join(D, f"hard75_{lang}_checked.json"), "test", TUNED_ENT,
                            f"lang-hard75-{lang}-checked")),
        ]
    abl = os.path.join(R, "ablation-bge-m3", "systems.json")
    steps += [
        ("ablation", ev(ENT, mh, "dev", abl, "abl-2hop-dev")),
        ("ablation", ev(ENT, mh, "test", abl, "abl-2hop-test")),
        ("ablation", ev(ENT, hard, "test", abl, "abl-hard75-test")),
        ("budget10", ev(ENT, hard, "test", os.path.join(R, "budget10-bge-m3", "systems.json"),
                        "b10-ent-hard75", "--budget", "10")),
        ("budget10", ev(FACT, hard, "test", os.path.join(R, "budget10-bge-m3-llm-norm-cooc", "systems.json"),
                        "b10-fact-hard75", "--budget", "10")),
    ]
    rer = os.path.join(R, "rerank-final-bge-m3", "systems.json")
    xl = os.path.join(R, "xling-final-bge-m3", "systems.json")
    steps += [
        ("improved", ev(ENT, sh, "test", rer, "rerank-sh-test", "--limit", "200", "--allow-unverified")),
        ("improved", ev(ENT, mh, "test", rer, "rerank-mh-test")),
        ("improved", ev(ENT, hard, "test", rer, "rerank-hard75-test")),
    ]
    for lang in ("en", "mixed"):
        steps += [
            ("improved", ev(ENT, os.path.join(D, f"multihop_test47_{lang}_checked.json"), "test", xl,
                            f"xling-2hop-{lang}")),
            ("improved", ev(ENT, os.path.join(D, f"hard75_{lang}_checked.json"), "test", xl,
                            f"xling-hard75-{lang}")),
        ]
    steps += [
        ("analysis", [PY, "-m", "evaluation.power_analysis", "@latest:repro-bge-m3-hard75-test",
                      "@latest:repro-bge-m3-mh-test", "@latest:repro-bge-m3-sh-test"]),
        ("generation", [a for a in ev(ENT, hard, "test", TUNED_ENT, "gen-hard75") if a != "--no-generate"]),
    ]
    return steps


def resolve(arg):
    """@latest:<prefix> -> newest result folder starting with prefix."""
    if not arg.startswith("@latest:"):
        return arg
    prefix = arg.split(":", 1)[1]
    found = sorted(d for d in os.listdir(R) if d.startswith(prefix) and os.path.isdir(os.path.join(R, d)))
    return os.path.join(R, found[-1]) if found else arg


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="store_true", help="execute (default: print the plan)")
    p.add_argument("--only", nargs="*", help="groups to run")
    p.add_argument("--with-generation", action="store_true")
    p.add_argument("--store-dir", default=os.path.join("data", "eval_store_repro"))
    a = p.parse_args(argv)

    groups = set(a.only) if a.only else {"index", "nepali", "language", "ablation", "budget10", "improved", "analysis"}
    if a.with_generation:
        groups.add("generation")
    steps = [(g, cmd) for g, cmd in plan() if g in groups]
    if os.path.abspath(a.store_dir) == os.path.abspath(os.path.join("data", "eval_store")):
        print("Refusing to rebuild into data/eval_store; choose another --store-dir.")
        return 1
    env = dict(os.environ, EVAL_STORE_DIR=a.store_dir)
    log_path = os.path.join(R, f"repro-{time.strftime('%Y%m%d-%H%M%S')}.log")
    lines = [f"store: {a.store_dir}"] + [f"[{g}] " + " ".join(cmd) for g, cmd in steps]
    print("\n".join(lines))
    if not a.run:
        print("\n(plan only; add --run to execute)")
        return 0
    os.makedirs(a.store_dir, exist_ok=True)
    cache = os.path.join("data", "eval_store", "extraction_cache.jsonl")
    if os.path.exists(cache) and not os.path.exists(os.path.join(a.store_dir, "extraction_cache.jsonl")):
        shutil.copy2(cache, a.store_dir)
    with open(log_path, "w", encoding="utf-8") as log:
        log.write("\n".join(lines) + "\n\n")
        for g, cmd in steps:
            cmd = [resolve(c) for c in cmd]
            t0 = time.time()
            code = subprocess.call(cmd, env=env)
            log.write(f"exit {code} after {time.time() - t0:.0f}s: {' '.join(cmd)}\n")
            log.flush()
            if code != 0:
                print(f"Stopped: exit {code} in {' '.join(cmd)} (log {log_path})")
                return code
    print(f"Done. Log: {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
