"""Draft new hard three-document questions for a person to review.

    python -m evaluation.draft_hard_questions --out-dir evaluation/datasets/hard_v3 --target 250

Method (same idea as the existing hard set, MuSiQue style):
  1. Find chains A -> B -> C where a sentence of A names the title of B and a
     sentence of B names the title of C (plain title matching from
     find_multihop_candidates, not the hypergraph, so the set does not favour
     HyperRAG). Hub titles are skipped.
  2. Skip every document already used by an existing multi-hop question, so
     no new chain overlaps an existing dev or test item.
  3. Split by document: once a document is in a dev (or test) chain, every
     later chain with that document goes to the same split, and chains whose
     documents are already in different splits are skipped. A document
     therefore never appears in both splits (about 1 in 3 chains is dev).
  4. gemma3:12b (temperature 0, seed 42) writes a question that starts from A,
     names neither B nor C (hidden bridges), and is answered by one sentence
     of C, which it copies.
  5. If a check below fails, the model gets one more try with the problem
     named. A copied sentence that differs from a real sentence of C by a
     word or two is replaced by the real sentence (similarity >= 0.85).
  6. An automatic check confirms the copied sentence is really in C, the
     answer is in that sentence, and the question names neither the answer
     nor the bridge titles.

Every draft has verified = false. Nothing here is a gold question until a
person accepts it in the review sheet.

Resumable: each chain's result is appended to drafts_raw.jsonl as soon as it
is done, and a restart skips chains already there. Pause: create the file
PAUSE in the output folder; the script waits after the current question and
continues when the file is deleted. Existing datasets are only read.
"""

import argparse
import csv
import difflib
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.services.nepali_text import split_sentences  # noqa: E402
from evaluation.dataset import load_json  # noqa: E402
from evaluation.find_multihop_candidates import find_pairs  # noqa: E402

DATASETS = os.path.join("evaluation", "datasets")
EXISTING_MULTIHOP = ["multihop_drafts.json", "multihop_batch3.json", "multihop_hard.json",
                     "multihop_hard_v2.json", "multihop_hard_v2_checked.json"]

PROMPT = """You write one hard Nepali quiz question that needs three documents.

Document A ("{title_a}") says:
{sent_a}

Document B ("{title_b}") says:
{sent_b}

Document C ("{title_c}") says:
{text_c}

Write ONE question in Nepali that:
- starts from something in document A,
- refers to "{title_b}" and to "{title_c}" only indirectly (by a description), never by name,
- can only be answered by following A -> B -> C,
- has a short answer (a name, number, date or place, at most 6 words) copied from ONE sentence of document C.

Reply with JSON only:
{{"question": "...", "answer": "...", "answer_sentence": "<that sentence of document C, copied exactly>"}}"""


def norm(s) -> str:
    s = unicodedata.normalize("NFC", s or "")
    return re.sub(r"\s+", " ", s).strip()


def clean_title(t: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*", " ", t).strip()


def split_of(doc_id: str, dev_share: int = 3) -> str:
    """dev for about 1 in dev_share documents, else test; fixed by the id."""
    h = int(hashlib.sha256(doc_id.encode()).hexdigest(), 16)
    return "dev" if h % dev_share == 0 else "test"


def used_documents(datasets_dir: str = DATASETS) -> set:
    used = set()
    for name in EXISTING_MULTIHOP:
        path = os.path.join(datasets_dir, name)
        if not os.path.exists(path):
            continue
        d = load_json(path)
        for q in d["questions"] if isinstance(d, dict) else d:
            used.update(q.get("supporting_document_ids", []))
    return used


def chains_from_pairs(pairs, exclude: set, seed: int = 42, max_uses: int = 2):
    """Chains A->B->C with A, B, C distinct and not used by earlier sets.

    Split by document: a chain takes the split already given to any of its
    documents (or, for new documents, the hash split of A), and is skipped if
    its documents already sit in different splits. So no document is ever in
    both dev and test. Each document is C at most once and used at most
    max_uses times overall, to spread the questions over the corpus.
    """
    out_of = {}
    for p in pairs:
        if p["doc_a"] in exclude or p["doc_b"] in exclude:
            continue
        out_of.setdefault(p["doc_a"], []).append(p)
    chains = []
    for a in sorted(out_of):
        for ab in out_of[a]:
            b = ab["doc_b"]
            for bc in out_of.get(b, []):
                c = bc["doc_b"]
                if c in (a, b) or norm(ab["sentence_in_a"]) == norm(bc["sentence_in_a"]):
                    continue  # same sentence in two near-duplicate documents
                chains.append({"chain_id": f"{a}-{b}-{c}", "doc_a": a, "doc_b": b, "doc_c": c,
                               "sent_a": ab["sentence_in_a"], "sent_b": bc["sentence_in_a"]})
    random.Random(seed).shuffle(chains)
    doc_split, seen_c, uses, picked = {}, set(), {}, []
    for ch in chains:
        ids = (ch["doc_a"], ch["doc_b"], ch["doc_c"])
        if ch["doc_c"] in seen_c or any(uses.get(i, 0) >= max_uses for i in ids):
            continue
        given = {doc_split[i] for i in ids if i in doc_split}
        if len(given) > 1:
            continue
        split = given.pop() if given else split_of(ch["doc_a"])
        for i in ids:
            doc_split[i] = split
            uses[i] = uses.get(i, 0) + 1
        seen_c.add(ch["doc_c"])
        ch["split"] = split
        picked.append(ch)
    return picked


def lead_text(text: str, max_chars: int = 900) -> str:
    out = []
    for s in split_sentences(text):
        if out and sum(len(x) for x in out) + len(s) > max_chars:
            break
        out.append(s)
    return "\n".join(out)


def snap_sentence(draft: dict, by_id: dict, min_ratio: float = 0.85) -> None:
    """If the copied sentence is a near copy of a real sentence of C, use the real one.

    The model sometimes changes a word or two when it copies. The evidence
    must be the document's own text, so the closest real sentence that
    contains the answer replaces the copy when they are at least min_ratio
    similar; otherwise the copy is left and the check below fails it.
    """
    sent, ans = norm(draft.get("answer_sentence")), norm(draft.get("answer"))
    if not sent:
        return
    best, best_r = None, 0.0
    for s in split_sentences(by_id[draft["doc_c"]]["text"]):
        s = norm(s)
        r = difflib.SequenceMatcher(None, sent, s).ratio()
        if r > best_r and (not ans or ans in s):
            best, best_r = s, r
    if best and best != sent and best_r >= min_ratio:
        draft["answer_sentence_llm"] = sent
        draft["answer_sentence"] = best


def auto_check(draft: dict, by_id: dict) -> list:
    """Return a list of problems; empty means the draft passed."""
    q, ans, sent = norm(draft.get("question")), norm(draft.get("answer")), norm(draft.get("answer_sentence"))
    if not q or not ans or not sent:
        return ["missing field"]
    problems = []
    c_text = by_id[draft["doc_c"]]["text"]
    if sent not in [norm(s) for s in split_sentences(c_text)] and sent not in norm(c_text):
        problems.append("answer sentence not in document C")
    if ans not in sent:
        problems.append("answer not in answer sentence")
    if ans in q:
        problems.append("answer appears in question")
    for key in ("doc_b", "doc_c"):
        t = norm(clean_title(by_id[draft[key]]["title"]))
        if t and t in q:
            problems.append(f"bridge title named in question ({t})")
    if len(ans.split()) > 8:
        problems.append("answer too long")
    if not q.endswith(("?", "।")):
        problems.append("question has no question mark")
    return problems


def read_done(path: str) -> dict:
    done = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done[r["chain_id"]] = r
    return done


def draft_one(ch: dict, by_id: dict, generate, model: str, retry: bool = True) -> dict:
    a, b, c = by_id[ch["doc_a"]], by_id[ch["doc_b"]], by_id[ch["doc_c"]]
    prompt = PROMPT.format(title_a=a["title"], title_b=clean_title(b["title"]), title_c=clean_title(c["title"]),
                           sent_a=ch["sent_a"], sent_b=ch["sent_b"], text_c=lead_text(c["text"]))
    rec = dict(ch)
    t0 = time.perf_counter()
    try:
        out = generate(prompt, model=model, json_mode=True, max_tokens=300)
        data = json.loads(out["text"])
        rec.update({k: norm(str(data.get(k, ""))) for k in ("question", "answer", "answer_sentence")})
        snap_sentence(rec, by_id)
        rec["problems"] = auto_check(rec, by_id)
        if rec["problems"] and retry:
            fix = (prompt + "\n\nYour first try had these problems: " + "; ".join(rec["problems"])
                   + ". Write a new question that avoids them.")
            out = generate(fix, model=model, json_mode=True, max_tokens=300)
            data = json.loads(out["text"])
            rec["first_try"] = {k: rec.get(k) for k in ("question", "answer", "answer_sentence", "problems")}
            rec.update({k: norm(str(data.get(k, ""))) for k in ("question", "answer", "answer_sentence")})
            rec.pop("answer_sentence_llm", None)
            snap_sentence(rec, by_id)
            rec["problems"] = auto_check(rec, by_id)
    except Exception as exc:  # noqa: BLE001 - recorded, not hidden
        rec["problems"] = [f"llm error: {type(exc).__name__}: {exc}"]
    rec["seconds"] = round(time.perf_counter() - t0, 1)
    rec["model"] = model
    return rec


def to_question(rec: dict, n: int, by_id: dict, tag: str = "3") -> dict:
    return {
        "question_id": f"mh-hard{tag}-{n:03d}",
        "question": rec["question"],
        "expected_answer": rec["answer"],
        "answer_aliases": [],
        "question_type": "multi-hop",
        "language": "ne",
        "supporting_document_ids": [rec["doc_a"], rec["doc_b"], rec["doc_c"]],
        "supporting_evidence": [{"doc_id": rec["doc_a"], "text": rec["sent_a"]},
                                {"doc_id": rec["doc_b"], "text": rec["sent_b"]},
                                {"doc_id": rec["doc_c"], "text": rec["answer_sentence"]}],
        "split": rec["split"],
        "verified": False,
        "created_by": "llm",
        "draft_model": rec.get("model"),
        "bridge_entities": [clean_title(by_id[rec["doc_b"]]["title"]), clean_title(by_id[rec["doc_c"]]["title"])],
        "hops": 3,
        "bridge_hidden": True,
        "chain_id": rec["chain_id"],
    }


def finalize(out_dir: str, by_id: dict, tag: str = "3", note: str = "") -> dict:
    """Write the draft dataset, the review sheet and a summary from drafts_raw.jsonl."""
    recs = list(read_done(os.path.join(out_dir, "drafts_raw.jsonl")).values())
    ok = sorted((r for r in recs if not r.get("problems")), key=lambda r: r["chain_id"])
    questions = [to_question(r, i + 1, by_id, tag) for i, r in enumerate(ok)]
    data = {"name": f"multihop_hard_v{tag}_drafts", "version": "1", "language": "ne",
            "note": note or "LLM-drafted 3-document questions (gemma3:12b), automatically checked, "
                    "verified=false until a person accepts them in review_sheet.csv. "
                    "Documents used by earlier multi-hop sets are excluded; split is by document.",
            "questions": questions}
    with open(os.path.join(out_dir, f"multihop_hard_v{tag}_drafts.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "review_sheet.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "split", "question", "step1", "step2", "step3", "expected_answer",
                    "ok_yes_no", "reason_if_no"])
        for q in questions:
            ev = q["supporting_evidence"]
            w.writerow([q["question_id"], q["split"], q["question"], ev[0]["text"], ev[1]["text"],
                        ev[2]["text"].replace(q["expected_answer"], f"【{q['expected_answer']}】", 1),
                        q["expected_answer"], "", ""])
    reasons = {}
    for r in recs:
        for p in r.get("problems", []):
            k = p.split(" (")[0].split(":")[0]
            reasons[k] = reasons.get(k, 0) + 1
    summary = {"chains_drafted": len(recs), "passed_auto_check": len(ok),
               "dev": sum(q["split"] == "dev" for q in questions),
               "test": sum(q["split"] == "test" for q in questions),
               "failed_reasons": reasons}
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", default=os.path.join(DATASETS, "corpus.json"))
    p.add_argument("--out-dir", default=os.path.join(DATASETS, "hard_v3"))
    p.add_argument("--target", type=int, default=250, help="stop after this many drafts pass the check")
    p.add_argument("--max-chains", type=int, default=700)
    p.add_argument("--max-title-docs", type=int, default=15)
    p.add_argument("--model", default="gemma3:12b")
    p.add_argument("--list-only", action="store_true", help="only count the chains")
    p.add_argument("--finalize-only", action="store_true")
    a = p.parse_args(argv)

    documents = load_json(a.corpus)["documents"]
    by_id = {d["doc_id"]: d for d in documents}
    if a.finalize_only:
        print(json.dumps(finalize(a.out_dir, by_id), ensure_ascii=False))
        return
    chains = chains_from_pairs(find_pairs(documents, max_title_docs=a.max_title_docs), used_documents())[: a.max_chains]
    if a.list_only:
        print(f"{len(chains)} chains; dev {sum(c['split'] == 'dev' for c in chains)}")
        return

    from backend import llm
    os.makedirs(a.out_dir, exist_ok=True)
    raw_path = os.path.join(a.out_dir, "drafts_raw.jsonl")
    done = read_done(raw_path)
    passed = sum(1 for r in done.values() if not r.get("problems"))
    print(f"{len(chains)} chains available, {len(done)} already drafted, {passed} passed", flush=True)
    pause = os.path.join(a.out_dir, "PAUSE")
    for i, ch in enumerate(chains):
        if passed >= a.target:
            break
        if ch["chain_id"] in done:
            continue
        if os.path.exists(pause):
            print(f"[{time.strftime('%H:%M:%S')}] paused (delete {pause} to continue)", flush=True)
            while os.path.exists(pause):
                time.sleep(10)
            print(f"[{time.strftime('%H:%M:%S')}] resumed", flush=True)
        rec = draft_one(ch, by_id, llm.generate, a.model)
        with open(raw_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        passed += not rec["problems"]
        print(f"[{time.strftime('%H:%M:%S')}] chain {i + 1}/{len(chains)} {rec['seconds']}s "
              f"{'ok' if not rec['problems'] else rec['problems'][0][:60]} | passed {passed}/{a.target}", flush=True)
        if (i + 1) % 10 == 0:
            finalize(a.out_dir, by_id)
    print(json.dumps(finalize(a.out_dir, by_id), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
