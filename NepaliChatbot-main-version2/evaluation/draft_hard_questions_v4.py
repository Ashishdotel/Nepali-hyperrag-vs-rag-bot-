"""Stricter drafting of hard three-document questions (version 4) for a person to review.

    python -m evaluation.draft_hard_questions_v4 --out-dir evaluation/datasets/hard_v4

The person who reviewed version 3 found that many chains were linked only by
a general topic word (for example "diplomacy" -> "ambassador"), so no fact
carried from one document to the next, and that the model often joined two
questions or described the last document so plainly that step 3 alone
answered the question. Version 4 changes three things and keeps the rest of
version 3 (title-match chains, exclusion of documents used by earlier
multi-hop sets, document-level dev/test split, hidden bridges, automatic
check, resumable output, PAUSE file):

  1. Named bridges only. The titles of B and C must name one specific thing
     (a person, place, organisation, event, work, or a year/date), not a
     general concept or kind of thing. gemma3:12b labels each title once
     (cached in title_kinds.json); titles with digits count as named. B's
     title is in the A sentence and C's title is in the B sentence by
     construction, so the fact that leads to the next document is in the
     evidence of the step before.
  2. A stricter prompt: one question asking for one thing, the bridges only
     through the linking fact, the year when the answer can change.
  3. A screen of the question text only (never any system's retrieval or
     answers, so the set does not favour any system):
       - two questions: a second "?", "साथै" or ", र", or the model says it asks
         more than one thing;
       - bridge guessable: from the question alone, the model names the
         title of B or C as something to look up;
       - step3 alone answers it: given only the question and the answer
         sentence of C, the model says it can answer.
     A draft that fails gets one more try with the problems named.

Every draft has verified = false until a person accepts it.
"""

import argparse
import csv
import difflib
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evaluation import draft_hard_questions as v3  # noqa: E402
from evaluation.dataset import load_json  # noqa: E402
from evaluation.find_multihop_candidates import find_pairs  # noqa: E402

TAG = "4"
NOTE = ("LLM-drafted 3-document questions (gemma3:12b), version 4: bridges are named entities, "
        "stricter prompt, question-only screen against two-part questions, guessable bridges and "
        "step-3 shortcuts. verified=false until a person accepts them in review_sheet.csv. "
        "Documents used by earlier multi-hop sets are excluded; split is by document.")

KIND_PROMPT = """Below are titles of Nepali Wikipedia articles. For each title say "named" if it is the
name of ONE particular thing: a particular person, place (country, city, river, mountain...),
organisation, party, event, book, film or other work, or a year/date. Say "general" if it is a
concept, a field of study, a kind or class of things (an animal, plant, food, job, tool, material,
disease...), or any common noun.

Titles:
{titles}

Reply with JSON only: {{"kinds": {{"<title>": "named" or "general", ...}}}}"""

PROMPT = """You write one hard Nepali quiz question that needs three documents, linked as a chain.

Document A ("{title_a}") says, and this sentence names {title_b}:
{sent_a}

Document B ("{title_b}") says, and this sentence names {title_c}:
{sent_b}

Document C ("{title_c}") says:
{text_c}

The question must work like this example (A = सेती गण्डकी नदी, B = पोखरा, C = कास्की जिल्ला):
  A says: सेती गण्डकी नदी पोखरा हुँदै बग्छ।
  B says: पोखरा कास्की जिल्लामा पर्छ।
  C says: कास्की जिल्ला गण्डकी प्रदेशमा पर्छ।
  Question: सेती गण्डकी नदी बग्ने सहर जुन जिल्लामा पर्छ, त्यो जिल्ला कुन प्रदेशमा पर्छ?
  Answer: गण्डकी प्रदेश
Each step gives the thing needed for the next step. The question names the start (A) but never
names B or C, and does not describe them so that a reader could guess them; it asks for one thing
only (here the province, not also the district).

Rules:
- ONE question that asks for ONE thing. Never join two questions with "र", "साथै" or a second "?".
- Start from the subject of document A, which you may name.
- Never name "{title_b}" or "{title_c}". Refer to each only through the fact that links it to the
  step before, never through a description that gives it away.
- The answer is short (a name, number, date or place, at most 6 words), copied from ONE sentence
  of document C.
- If the answer can change over time (a count, population, record, office holder), include the
  year or date that the sentence gives.
- Natural, grammatical Nepali.

Reply with JSON only:
{{"question": "...", "answer": "...", "answer_sentence": "<that sentence of document C, copied exactly>"}}"""

SCREEN_TOPICS = """Here is a Nepali quiz question:
{question}

A chain question such as "X जुन जिल्लामा पर्छ, त्यो जिल्ला कुन प्रदेशमा पर्छ?" counts as ONE question,
because it asks for one final answer. It is two questions only if it wants two separate answers
(for example "X कहाँ छ, र Y कति हो?").

Without any documents, answer in JSON only:
{{"one_question": true or false,
 "topics": [up to 3 specific names (people, places, organisations, works...) that you think a reader
 must look up to answer it, written in Nepali]}}"""

SCREEN_ALONE = """Question: {question}

This sentence is about "{title_c}":
{sentence}

Does the question itself name "{title_c}", or describe it so exactly that a reader knows the question
is about "{title_c}" without reading any other document? Reply with JSON only:
{{"answerable_alone": true or false}}"""


def has_digit(t: str) -> bool:
    return bool(re.search(r"[0-9०-९]", t))


def classify_titles(titles, generate, model, cache_path, batch=25):
    """Return {title: "named"|"general"}; labels are cached so a restart does not redo them."""
    kinds = {}
    if os.path.exists(cache_path):
        kinds = json.load(open(cache_path, encoding="utf-8"))
    todo = [t for t in sorted(set(titles)) if t not in kinds]
    for t in [t for t in todo if has_digit(t)]:
        kinds[t] = "named"
    todo = [t for t in todo if t not in kinds]
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        try:
            out = generate(KIND_PROMPT.format(titles="\n".join(part)), model=model, json_mode=True,
                           max_tokens=60 * len(part))
            got = json.loads(out["text"]).get("kinds", {})
        except Exception:  # noqa: BLE001 - unlabelled titles count as general (strict)
            got = {}
        got = {v3.norm(k): str(v).lower() for k, v in got.items()}
        for t in part:
            kinds[t] = "named" if got.get(v3.norm(t)) == "named" else "general"
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(kinds, f, ensure_ascii=False, indent=0)
        print(f"[{time.strftime('%H:%M:%S')}] labelled titles {min(i + batch, len(todo))}/{len(todo)}", flush=True)
    return kinds


def chain_targets(pairs, exclude):
    """Documents that can be B or C of a chain A -> B -> C (so only their titles need a label)."""
    ok = [p for p in pairs if p["doc_a"] not in exclude and p["doc_b"] not in exclude]
    has_in = {p["doc_b"] for p in ok}
    bs = {p["doc_a"] for p in ok if p["doc_a"] in has_in}
    return bs | {p["doc_b"] for p in ok if p["doc_a"] in bs}


def named_pairs(pairs, by_id, kinds):
    return [p for p in pairs if kinds.get(v3.clean_title(by_id[p["doc_b"]]["title"])) == "named"]


def similar(guess: str, title: str) -> bool:
    """True if a guessed topic names the bridge, not just a shared word such as "प्रदेश".

    The first word of a title is its proper-name part (घोराही in "घोराही उपमहानगरपालिका",
    कोशी in "कोशी प्रदेश"), so a guess counts only if one of its words matches that word.
    """
    words, t = v3.norm(guess).split(), v3.norm(title).split()
    if not words or not t:
        return False
    head = t[0]
    for w in words:
        if w == head or (min(len(w), len(head)) >= 3 and (w.startswith(head) or head.startswith(w))):
            return True
        if difflib.SequenceMatcher(None, w, head).ratio() >= 0.85:
            return True
    return False


def screen(rec: dict, by_id: dict, generate, model: str) -> list:
    q = rec["question"]
    problems = []
    if q.count("?") > 1 or "साथै" in q or re.search(r",\s*र\s", q):  # ", र ..." adds a second ask
        problems.append("two questions")
    s = {}
    try:
        t = json.loads(generate(SCREEN_TOPICS.format(question=q), model=model, json_mode=True,
                                max_tokens=150)["text"])
        s["topics"] = [v3.norm(str(x)) for x in t.get("topics", [])][:3]
        s["one_question"] = bool(t.get("one_question", True))
        if not s["one_question"] and "two questions" not in problems:
            problems.append("two questions")
        for key in ("doc_b", "doc_c"):
            title = v3.clean_title(by_id[rec[key]]["title"])
            if any(similar(x, title) for x in s["topics"]):
                problems.append(f"bridge guessable ({title})")
        al = json.loads(generate(SCREEN_ALONE.format(question=q, sentence=rec["answer_sentence"],
                                                     title_c=v3.clean_title(by_id[rec["doc_c"]]["title"])),
                                 model=model, json_mode=True, max_tokens=30)["text"])
        s["answerable_alone"] = bool(al.get("answerable_alone", False))
        if s["answerable_alone"]:
            problems.append("step3 alone answers it")
    except Exception as exc:  # noqa: BLE001 - recorded, not hidden
        problems.append(f"screen error: {type(exc).__name__}")
    rec["screen"] = s
    return problems


def draft_one(ch: dict, by_id: dict, generate, model: str, tries: int = 2) -> dict:
    a, b, c = by_id[ch["doc_a"]], by_id[ch["doc_b"]], by_id[ch["doc_c"]]
    prompt = PROMPT.format(title_a=a["title"], title_b=v3.clean_title(b["title"]),
                           title_c=v3.clean_title(c["title"]), sent_a=ch["sent_a"], sent_b=ch["sent_b"],
                           text_c=v3.lead_text(c["text"]))
    rec = dict(ch)
    rec["attempts"] = []
    t0 = time.perf_counter()
    ask = prompt
    for n in range(tries):
        try:
            data = json.loads(generate(ask, model=model, json_mode=True, max_tokens=300)["text"])
            rec.update({k: v3.norm(str(data.get(k, ""))) for k in ("question", "answer", "answer_sentence")})
            rec.pop("answer_sentence_llm", None)
            v3.snap_sentence(rec, by_id)
            rec["problems"] = v3.auto_check(rec, by_id)
            rec.pop("screen", None)
            if not rec["problems"]:
                rec["problems"] = screen(rec, by_id, generate, model)
        except Exception as exc:  # noqa: BLE001
            rec["problems"] = [f"llm error: {type(exc).__name__}: {exc}"]
        rec["attempts"].append({k: rec.get(k) for k in ("question", "answer", "problems", "screen")})
        if not rec["problems"]:
            break
        ask = (prompt + "\n\nYour last try had these problems: " + "; ".join(rec["problems"])
               + ". Write a new question that avoids them.")
    rec["seconds"] = round(time.perf_counter() - t0, 1)
    rec["model"] = model
    return rec


def finalize(out_dir: str, by_id: dict) -> dict:
    """Version 3 output with v4 names; the review sheet also shows the hidden bridges and doc ids."""
    summary = v3.finalize(out_dir, by_id, TAG, NOTE)
    data = json.load(open(os.path.join(out_dir, f"multihop_hard_v{TAG}_drafts.json"), encoding="utf-8"))
    with open(os.path.join(out_dir, "review_sheet.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "split", "question", "bridge1", "bridge2", "step1", "step2", "step3",
                    "expected_answer", "doc_ids", "ok_yes_no", "reason_if_no"])
        for q in data["questions"]:
            ev = q["supporting_evidence"]
            w.writerow([q["question_id"], q["split"], q["question"], *q["bridge_entities"], ev[0]["text"],
                        ev[1]["text"], ev[2]["text"].replace(q["expected_answer"], f"【{q['expected_answer']}】", 1),
                        q["expected_answer"], " ".join(q["supporting_document_ids"]), "", ""])
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", default=os.path.join(v3.DATASETS, "corpus.json"))
    p.add_argument("--out-dir", default=os.path.join(v3.DATASETS, "hard_v4"))
    p.add_argument("--target", type=int, default=250, help="stop after this many drafts pass")
    p.add_argument("--max-chains", type=int, default=700)
    p.add_argument("--max-title-docs", type=int, default=25)
    p.add_argument("--model", default="gemma3:12b")
    p.add_argument("--limit", type=int, default=0, help="draft only this many chains (a trial)")
    p.add_argument("--list-only", action="store_true", help="label titles and count the chains")
    p.add_argument("--finalize-only", action="store_true")
    a = p.parse_args(argv)

    documents = load_json(a.corpus)["documents"]
    by_id = {d["doc_id"]: d for d in documents}
    if a.finalize_only:
        print(json.dumps(finalize(a.out_dir, by_id), ensure_ascii=False))
        return

    from backend import llm
    os.makedirs(a.out_dir, exist_ok=True)
    exclude = v3.used_documents()
    pairs = find_pairs(documents, max_title_docs=a.max_title_docs)
    targets = chain_targets(pairs, exclude)
    kinds = classify_titles([v3.clean_title(by_id[t]["title"]) for t in targets], llm.generate, a.model,
                            os.path.join(a.out_dir, "title_kinds.json"))
    chains = v3.chains_from_pairs(named_pairs(pairs, by_id, kinds), exclude)[: a.max_chains]
    print(f"{sum(v == 'named' for v in kinds.values())} of {len(kinds)} titles named; "
          f"{len(chains)} chains, dev {sum(c['split'] == 'dev' for c in chains)}", flush=True)
    if a.list_only:
        return
    if a.limit:
        chains = chains[: a.limit]

    raw_path = os.path.join(a.out_dir, "drafts_raw.jsonl")
    done = v3.read_done(raw_path)
    passed = sum(1 for r in done.values() if not r.get("problems"))
    print(f"{len(done)} already drafted, {passed} passed", flush=True)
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
              f"{'ok' if not rec['problems'] else rec['problems'][0][:60]} | passed {passed}", flush=True)
        if (i + 1) % 10 == 0:
            finalize(a.out_dir, by_id)
    print(json.dumps(finalize(a.out_dir, by_id), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
