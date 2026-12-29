"""Build (anchor, positive) training pairs for fine-tuning bge-m3 from public data only.

Sources (all public, licences recorded in stats.json):
  - CohereLabs/aya_dataset, Nepali rows (Apache-2.0): instruction/question -> answer
  - iwasbinod/QA_nepali_5000_pairs_syn (MIT): question -> context (unanswerable rows dropped)
  - Helsinki-NLP/opus-100 en-ne (licence listed as "unknown" on the card): en <-> ne sentences,
    filtered for quality and capped at 2x the QA pair count, both directions

Leakage filter against the thesis evaluation data:
  - drop a pair if either side equals (after normalisation) any evaluation question
    (all splits, Nepali and translated versions)
  - drop a pair if >= 50% of either side's word 4-grams occur in the corpus (all 2,405 documents),
    or >= 50% of its word 3-grams occur in the evaluation questions
Usage: python build_pairs.py <data_dir> <datasets_dir> <out_dir>
"""
import json, os, random, re, sys, unicodedata, glob
import pandas as pd

DATA, DS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
rng = random.Random(42)
DEV = re.compile(r"[\u0900-\u097F]")


def norm(t):
    t = unicodedata.normalize("NFC", str(t)).lower()
    t = re.sub(r"[^\w\u0900-\u097F]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def grams(t, n):
    w = norm(t).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


# ---------- evaluation data to protect
def strings_under(obj, keys):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and k in keys:
                yield v
            else:
                yield from strings_under(v, keys)
    elif isinstance(obj, list):
        for v in obj:
            yield from strings_under(v, keys)


QKEYS = {"question", "question_en", "question_mixed", "original_question", "translation", "question_ne"}
eval_q = set()
for f in glob.glob(os.path.join(DS, "*.json")) + glob.glob(os.path.join(DS, "*.jsonl")):
    if os.path.basename(f) == "corpus.json":
        continue
    with open(f, encoding="utf8") as fh:
        txt = fh.read()
    objs = [json.loads(l) for l in txt.splitlines() if l.strip()] if f.endswith(".jsonl") else [json.loads(txt)]
    for o in objs:
        eval_q.update(norm(s) for s in strings_under(o, QKEYS) if s.strip())
for f in glob.glob(os.path.join(DS, "*.csv")):
    df = pd.read_csv(f, dtype=str).fillna("")
    for c in df.columns:
        if "question" in c.lower() or "translation" in c.lower():
            eval_q.update(norm(s) for s in df[c] if s.strip())
eval_q.discard("")
q3 = set().union(*(grams(q, 3) for q in eval_q))

corpus = json.load(open(os.path.join(DS, "corpus.json"), encoding="utf8"))
c4 = set()
for d in corpus["documents"]:
    for k in ("title", "text", "content", "body"):
        if isinstance(d.get(k), str):
            c4 |= grams(d[k], 4)


def leaks(t):
    n = norm(t)
    if n in eval_q:
        return "eval_question"
    g4 = grams(t, 4)
    if g4 and len(g4 & c4) / len(g4) >= 0.5:
        return "corpus_overlap"
    g3 = grams(t, 3)
    if g3 and len(g3 & q3) / len(g3) >= 0.5:
        return "question_overlap"
    return None


# ---------- sources
pairs, stats = [], {"sources": {}, "removed": {}}
aya = pd.read_parquet(os.path.join(DATA, "aya_train.parquet"))
aya = aya[aya["language"] == "Nepali"]
qa = [(r.inputs.strip(), r.targets.strip(), "aya") for r in aya.itertuples() if r.inputs.strip() and r.targets.strip()]
stats["sources"]["aya_nepali"] = {"rows": len(aya), "licence": "apache-2.0"}

iw = [json.loads(l) for l in open(os.path.join(DATA, "iwasbinod.jsonl"), encoding="utf8")]
NOANS = "यो जानकारी दिइएको खण्डमा उपलब्ध छैन"
iw_ok = [r for r in iw if NOANS not in str(r.get("answer", "")) and r.get("question") and r.get("context")]
qa += [(r["question"].strip(), r["context"].strip(), "iwasbinod") for r in iw_ok]
stats["sources"]["iwasbinod_qa"] = {"rows": len(iw), "answerable": len(iw_ok), "licence": "mit"}

op = pd.read_parquet(os.path.join(DATA, "opus_en_ne_train.parquet"))
par = []
for t in op["translation"]:
    en, ne = t["en"].strip(), t["ne"].strip()
    if not (4 <= len(en.split()) <= 60 and 3 <= len(ne.split()) <= 60):
        continue
    if not DEV.search(ne) or DEV.search(en) or not re.search(r"[A-Za-z]{3}", en):
        continue
    if re.search(r"[_%&<>{}\\/]|\.\w{2,4}\b", en):  # software strings, paths, markup
        continue
    par.append((en, ne))
stats["sources"]["opus100_en_ne"] = {"rows": len(op), "after_quality_filter": len(par), "licence": "unknown (OPUS-100 card)"}


def dedupe(items):
    seen, out = set(), []
    for a, p, s in items:
        k = (norm(a), norm(p))
        if k in seen or not k[0] or not k[1] or k[0] == k[1]:
            continue
        seen.add(k); out.append((a, p, s))
    return out


def clean(items):
    out = []
    for a, p, s in items:
        why = leaks(a) or leaks(p)
        if why:
            stats["removed"][f"{s}:{why}"] = stats["removed"].get(f"{s}:{why}", 0) + 1
        else:
            out.append((a, p, s))
    return out


qa = clean(dedupe(qa))
rng.shuffle(par)
cap = 2 * len(qa)
par_pairs = []
for en, ne in par:
    if len(par_pairs) >= cap:
        break
    a, b = (en, ne) if len(par_pairs) % 2 == 0 else (ne, en)
    if leaks(en) or leaks(ne):
        key = "opus:leak"
        stats["removed"][key] = stats["removed"].get(key, 0) + 1
        continue
    par_pairs.append((a, b, "opus"))
par_pairs = dedupe(par_pairs)

pairs = qa + par_pairs
rng.shuffle(pairs)
nval = max(1, round(0.05 * len(pairs)))
splits = {"val": pairs[:nval], "train": pairs[nval:]}
for name, items in splits.items():
    with open(os.path.join(OUT, f"{name}.jsonl"), "w", encoding="utf8") as fh:
        for a, p, s in items:
            fh.write(json.dumps({"anchor": a, "positive": p, "source": s}, ensure_ascii=False) + "\n")
stats["eval_questions_protected"] = len(eval_q)
stats["pairs"] = {"qa": len(qa), "parallel": len(par_pairs), "train": len(splits["train"]), "val": len(splits["val"])}
stats["by_source"] = {s: sum(1 for _, _, x in pairs if x == s) for s in ("aya", "iwasbinod", "opus")}
json.dump(stats, open(os.path.join(OUT, "stats.json"), "w", encoding="utf8"), ensure_ascii=False, indent=2)
print(json.dumps(stats, ensure_ascii=False, indent=2))
