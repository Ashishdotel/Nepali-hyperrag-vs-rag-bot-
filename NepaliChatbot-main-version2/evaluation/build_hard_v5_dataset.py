"""Build evaluation/datasets/multihop_hard_v5.json from the author's CSV (CSV is only read)."""
import csv, hashlib, json, os, random, sys, unicodedata
sys.path.insert(0, os.getcwd())
from evaluation.dataset import load_json, save_json, validate

SRC = "evaluation/datasets/hard_v5/HyperNepaliRAG_three_hop_v5.csv"
OUT = "evaluation/datasets/multihop_hard_v5.json"
EXPECT = "eceb80ae0613a04067b2fcffba58d2536ff6bb1fe22cb4d96d52ed4173a4a3a5"
SEED, DEV_TARGET = 42, 15

raw = open(SRC, "rb").read()
sha = hashlib.sha256(raw).hexdigest()
if sha != EXPECT:
    sys.exit(f"CSV changed: {sha}")
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists; not overwriting")
nfc = lambda s: unicodedata.normalize("NFC", (s or "").strip())
rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))

# connected groups of questions that share any document
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
for r in rows:
    ids = [nfc(r[f"step{k}_document_id"]) for k in (1, 2, 3)]
    for d in ids[1:]:
        parent[find(d)] = find(ids[0])
groups = {}
for r in rows:
    groups.setdefault(find(nfc(r["step1_document_id"])), []).append(r["id"])
glist = sorted(groups.values())
random.Random(SEED).shuffle(glist)
dev = set()
for g in glist:
    if len(dev) + len(g) <= DEV_TARGET:
        dev.update(g)

qs = []
for r in rows:
    ids = [nfc(r[f"step{k}_document_id"]) for k in (1, 2, 3)]
    qs.append({
        "question_id": nfc(r["id"]),
        "question": nfc(r["question"]),
        "expected_answer": nfc(r["gold_answer"]),
        "answer_aliases": [],
        "question_type": "multi-hop",
        "language": "ne",
        "supporting_document_ids": ids,
        "supporting_evidence": [{"doc_id": ids[k - 1], "step": k, "text": part}
                                for k in (1, 2, 3)
                                for part in (nfc(x) for x in r[f"step{k}_evidence"].split("…")) if part],
        "split": "dev" if r["id"] in dev else "test",
        "created_by": "llm+human",
        "provenance": "author_with_ai_assistant",
        "verified": True,
        "auto_checked": True,
        "hops": 3,
        "bridge_hidden": True,
        "difficulty": nfc(r.get("difficulty")),
    })
qa = {
    "name": "nepali-multihop-hard-v5",
    "version": "0.1.0",
    "language": "ne",
    "corpus_version": "0.1.0",
    "note": ("Three-hop questions drafted by the author with an AI assistant from corpus documents; "
             "every evidence sentence auto-checked against corpus.json; all 50 read and corrected by the author. "
             "Split into dev/test by connected documents (no document shared across splits)."),
    "source_csv": SRC,
    "source_sha256": sha,
    "split_seed": SEED,
    "split_method": "union-find over supporting docs; groups shuffled with seed; greedy fill dev to <= 15",
    "n_doc_groups": len(glist),
    "questions": qs,
}
errors, warnings, stats = validate(load_json("evaluation/datasets/corpus.json"), qa)
print("errors:", errors); print("warnings:", warnings)
if errors:
    sys.exit("validation failed; nothing written")
dev_docs = {d for q in qs if q["split"] == "dev" for d in q["supporting_document_ids"]}
test_docs = {d for q in qs if q["split"] == "test" for d in q["supporting_document_ids"]}
assert not dev_docs & test_docs
save_json(OUT, qa)
print("groups:", len(glist), "sizes>1:", sorted(len(g) for g in glist if len(g) > 1))
print("dev:", sum(q["split"] == "dev" for q in qs), "test:", sum(q["split"] == "test" for q in qs))
print("dev ids:", sorted(dev))
print("wrote", OUT)
