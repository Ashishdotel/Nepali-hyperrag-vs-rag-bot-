"""
Make English and code-mixed versions of verified Nepali questions (for a
language-robustness check). Gold documents and answers are copied unchanged,
because the documents are the same. The new questions are written with
verified=false and a review CSV, so a person can check each translation.
The source dataset is never modified.

    python -m evaluation.translate_questions --questions evaluation/datasets/multihop_drafts.json \
        --split test --out-prefix evaluation/datasets/multihop_test47
"""

import argparse
import csv
import json
import os
import re

from backend import llm

PROMPTS = {
    "en": ("Translate this Nepali question into natural English. Use the usual English spelling "
           "for names of people, places and organisations. Output only the translated question.\n\n{q}"),
    "mixed": ("Rewrite this Nepali question in code-mixed form: keep every ordinary Nepali word in "
              "Devanagari script exactly as it is, and replace only the names of people, places, "
              "organisations and technical terms with their usual English spelling in Roman script. "
              "Do not romanise the Nepali words. Example: 'काठमाडौँ महानगरपालिका कुन प्रदेशमा पर्छ?' -> "
              "'Kathmandu Metropolitan City कुन प्रदेशमा पर्छ?'. Output only the rewritten question.\n\n{q}"),
}


def clean(text: str) -> str:
    text = text.strip().strip('"“”').strip()
    text = re.sub(r"^(English|Translation|Rewritten question)\s*:\s*", "", text, flags=re.I)
    return text.splitlines()[0].strip() if text else text


def devanagari_share(text: str) -> float:
    """Share of letters in Devanagari: near 0 means the 'mixed' version was romanised."""
    deva = sum(1 for ch in text if "\u0900" <= ch <= "\u097F")
    latin = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    return round(deva / max(deva + latin, 1), 2)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--questions", required=True)
    p.add_argument("--split", choices=["dev", "test"])
    p.add_argument("--out-prefix", required=True)
    p.add_argument("--model", default=None, help="default: settings.ollama_model")
    a = p.parse_args(argv)

    with open(a.questions, encoding="utf-8") as f:
        data = json.load(f)
    src = [q for q in data["questions"] if q.get("verified") is True
           and (a.split is None or q.get("split") == a.split)]
    cache_path = a.out_prefix + "_translations.jsonl"
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                cache[(r["question_id"], r["variant"])] = r
    with open(cache_path, "a", encoding="utf-8") as out:
        for i, q in enumerate(src, 1):
            for variant, prompt in PROMPTS.items():
                if (q["question_id"], variant) in cache:
                    continue
                r = llm.generate(prompt.format(q=q["question"]), model=a.model, max_tokens=200)
                rec = {"question_id": q["question_id"], "variant": variant,
                       "text": clean(r["text"]), "raw": r["text"], "model": r["model"],
                       "options": r["options"]}
                cache[(q["question_id"], variant)] = rec
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
            print(f"{i}/{len(src)} {q['question_id']}", flush=True)

    model = next(iter(cache.values()))["model"] if cache else a.model
    for variant in PROMPTS:
        qs = []
        for q in src:
            nq = dict(q)
            nq["question"] = cache[(q["question_id"], variant)]["text"]
            nq["language"] = variant
            nq["verified"] = False
            nq["created_by"] = "llm"
            nq["notes"] = f"{variant} version made by {model} from a verified Nepali question; not yet checked"
            nq["source_question"] = q["question"]
            for k in ("verified_by", "verified_date"):
                nq.pop(k, None)
            qs.append(nq)
        out = {**{k: v for k, v in data.items() if k != "questions"},
               "name": f"{data.get('name', 'questions')}-{variant}",
               "language": variant,
               "note": (f"UNVERIFIED {variant} versions of the verified {a.split or 'all'} questions in "
                        f"{os.path.basename(a.questions)}, made with {model} (temperature 0, seed 42). "
                        "Gold documents and answers unchanged."),
               "questions": qs}
        with open(f"{a.out_prefix}_{variant}.json", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    with open(a.out_prefix + "_translation_review.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "nepali_original", "english", "code_mixed",
                    "mixed_devanagari_share", "english_ok (y/n)", "mixed_ok (y/n)", "comment"])
        for q in src:
            w.writerow([q["question_id"], q["question"], cache[(q["question_id"], "en")]["text"],
                        cache[(q["question_id"], "mixed")]["text"],
                        devanagari_share(cache[(q["question_id"], "mixed")]["text"]), "", "", ""])
    print(f"wrote {a.out_prefix}_en.json, _mixed.json, _translation_review.csv ({len(src)} questions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
