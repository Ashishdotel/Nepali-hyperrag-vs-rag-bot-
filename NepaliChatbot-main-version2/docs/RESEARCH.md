# HyperNepaliRAG research workflow

This guide covers how to compare conventional RAG, HyperRAG and Hybrid RAG on Nepali questions, and how to reproduce every number in the thesis. The chatbot itself is unchanged in use: the same routes, the same UI and the same PDF upload.

## 1. What each system does

| System | Retriever | Passages in the prompt (default) |
|---|---|---|
| RAG | FAISS cosine search over chunks (`hybrid_retrieval.retrieve_vector`) | 5 |
| HyperRAG | 3 seed hyperedges chosen by similarity plus an entity bonus, then expansion through shared entities, returned as their source passages (`retrieve_hypergraph`) | 3 seed passages + 2 expanded = 5 |
| Hybrid RAG | Both lists fused by reciprocal rank fusion, or weighted score fusion (`retrieve_hybrid`) | 5 |

Every run holds the following fixed: the same corpus, chunks, chunk embeddings, query embedding, answer prompt (`evaluation/prompts.py`), LLM and generation settings (`llm.generate`: temperature 0, seed 42), and passage budget.

### The hypergraph

- A **node** is an entity under its canonical name: NFC, zero-width characters removed, ँ folded to ं, and Latin text lower-cased. Each node is resolved to a corpus title where possible, including after removing a Nepali case ending such as मा, को, ले or बाट.
- A **hyperedge** links every entity in one fact, so a single edge can join more than two nodes. It always keeps its source chunk, `doc_id`, page and the exact supporting sentence.
  - `fact` edges come from the `llm` extractor. A fact is kept only if its evidence sentence is found in the chunk and at least one of its entities appears in that sentence. Unsupported facts are counted and dropped.
  - `cooccurrence` edges come from the `gazetteer` and `basic` extractors and mean only "named in the same sentence". They are never reported as semantic relations.
- **Hub control.** During expansion each entity counts 1 / (1 + ln(degree)), and each neighbour is scaled by (1 + its cosine similarity to the query).
- **Generic terms.** Corpus titles that are everyday words (directions, नाम, समय and similar) are not matched as entities. The list is `GENERIC_TERMS` in `backend/services/entity_extraction.py`.

| Extractor | How entities are found | Cost |
|---|---|---|
| `basic` | The original 11 names plus a regex for capitalised English words | none |
| `gazetteer` | Corpus titles and English titles, with Nepali case endings allowed | seconds |
| `llm` | `gemma3:12b` extracts facts as JSON, with gazetteer fallback when a call fails. Results are cached in `data/eval_store/extraction_cache.jsonl` | about one LLM call per chunk |

## 2. Data

| File | Content |
|---|---|
| `evaluation/datasets/corpus.json` | Documents: `doc_id`, `title`, `text`, `source`, `url`, `license`, `language` (plus `title_en`, `cluster`) |
| `evaluation/datasets/nepali_qa.json` | Questions: `question_id`, `question`, `expected_answer`, `answer_aliases`, `question_type`, `language`, `supporting_document_ids`, `supporting_evidence` [{`doc_id`, `text`}], `split`, `created_by`, `verified` |
| `evaluation/datasets/conversion_report.json` | Rows the CSV converter left out, and why |
| `evaluation/datasets/multihop_candidates.csv` | Document pairs where one document names another's title, as a worklist for writing multi-hop questions by hand |

```bash
# Convert the Nepali Q&A CSV. The CSV itself is never modified.
python -m evaluation.convert_csv --csv path/to/nepali_qa.csv --source "<where it came from>" --license "<license>"
# Optional: keep a single domain
python -m evaluation.convert_csv --csv path/to/nepali_qa.csv --clusters locations

python -m evaluation.validate_dataset        # must print RESULT: OK before any experiment
python -m evaluation.find_multihop_candidates
```

Every converted question starts with `verified: false` and `created_by: "csv-import"`. The runner uses verified questions only, unless you pass `--allow-unverified` for development, and that choice is recorded in `config.json`.

**Writing multi-hop, comparison, list and unanswerable questions.** Pick a pair from `multihop_candidates.csv`. Write a question that needs one fact from each document, and confirm that neither document alone answers it. Copy the supporting sentence from each document exactly into `supporting_evidence`, set `created_by: "human"`, and set `verified: true` only after checking. The validator rejects multi-hop and comparison questions that have fewer than 2 evidence documents. Aim for a total mix of 40% single-hop, at least 30% multi-hop, and about 10% each of comparison, list and unanswerable. Start with 60 verified questions.

## 3. Build the experiment index

```bash
python -m evaluation.build_eval_index --name default                      # gazetteer, chunk vectors
python -m evaluation.build_eval_index --name llm --extractor llm --edge-vectors edge
python -m evaluation.build_eval_index --name quick --limit-docs 100      # smoke test
```

The index is written to `data/eval_store/<name>/`, which is deleted and rebuilt on every run and never touched by the chatbot. `index_stats.json` records counts for documents, chunks, nodes and hyperedges (fact and co-occurrence), isolated nodes, average entities per hyperedge, chunks without entities, top hubs, chunking, embedding and graph build times, the extractor, the embedding model, LLM calls and tokens, fallbacks, and dropped facts. It also has an `index_version` hash, which each run records.

Changing the extractor, chunking or embedding model needs a new index under a new `--name`.

## 4. Run the comparison

```bash
# Development: retrieval only, fast, no LLM
python -m evaluation.run_eval --index default --split dev --no-generate --allow-unverified

# Main result (once settings are frozen): test split, verified questions, with answers
python -m evaluation.run_eval --index default --split test

# Ablations, one variable at a time, on dev
python -m evaluation.run_eval --index default --split dev --ablation expansion      # HyperRAG with and without expansion
python -m evaluation.run_eval --index default --split dev --ablation hops           # 0, 1, 2
python -m evaluation.run_eval --index default --split dev --ablation expand-limit   # 1, 2, 4
python -m evaluation.run_eval --index default --split dev --ablation seeds          # 2, 4, 6
python -m evaluation.run_eval --index default --split dev --ablation fusion         # RRF vs weighted 0.3/0.5/0.7
python -m evaluation.run_eval --index default --split dev --ablation rerank         # RAG with and without lexical rerank
python -m evaluation.run_eval --index default --split dev --ablation topk           # budgets 3, 5, 8
# Extractor, chunking and embedding ablations: build one index per value, then run each with --index

# An interrupted run continues where it stopped
python -m evaluation.run_eval --index default --split test --resume evaluation/results/<run>

# Optional LLM-judged metrics, with a judge model different from the generator
python -m evaluation.judge evaluation/results/<run> --judge-model <other model>

# Re-analyse a run (tables, statistics, failures, charts)
python -m evaluation.analyze_results evaluation/results/<run>
```

The dataset is validated before every run, and a run on an invalid file is refused. A failed question is stored with `status: "error"` and its message, never skipped.

### Output of a run (`evaluation/results/<run>/`)

| File | Content |
|---|---|
| `config.json` | Systems and parameters, LLM model, temperature, seed and prompt version, embedding model, index name, version and config, dataset version, split, verified-only flag, question ids, git commit |
| `raw/<system>.jsonl` | Per question: retrieved passages with rank, score, `found_by`, hop and via entities, the context, answer, tokens, timings, metrics and diagnostics |
| `summary.json`, `summary_overall.csv` | Means with 95% bootstrap CIs, and performance mean, median and p95 |
| `summary_by_type.csv`, `summary_by_language.csv` | The same, broken down by group |
| `significance.csv` | Paired bootstrap CI of the difference, paired permutation p-value, Holm-adjusted p-value and a verdict |
| `failures.csv`, `failure_examples.json` | Failure categories with a `manual_label` column for review |
| `charts/*.png` | Main comparison, by question type, latency and failure categories |

## 5. Metrics

| Family | Metric | Definition |
|---|---|---|
| automatic, answer | exact match, token F1, contains-gold | Best over the gold answer and its aliases, after Nepali normalisation (NFC, punctuation removed by Unicode category, vowel signs untouched) |
| | answer correct | The gold answer or an alias appears in the reply, and the reply is not a refusal. For unanswerable questions: the reply is a refusal |
| | answer support | Share of the answer's words found in the retrieved context. A faithfulness proxy, not a judge |
| automatic, retrieval | recall@1/3/5 | Share of gold documents among the first k passages |
| | precision@1/3/5 | Share of the first k passages that come from a gold document |
| | MRR | 1 / rank of the first gold passage |
| | doc hit | 1 if every gold document was retrieved |
| | evidence hit | Share of gold evidence sentences present in the retrieved text |
| performance | | Retrieval ms (including the shared query embedding), generation ms, total ms, passages, context words, prompt and completion tokens, answer length, success, error and empty-retrieval rates |
| llm_judged | judge_correct, judge_faithful, judge_relevant | From `evaluation/judge.py` only. Check them against your own marks on about 30 answers |
| human | verified questions, `manual_label` in `failures.csv` | |

**Statistics.** Every comparison is paired by question. Each test gets a bootstrap 95% CI of the mean difference (10,000 resamples) and a sign-flip permutation test, with the p-values Holm-adjusted across the comparisons of one metric. A difference is called "significant" only if the adjusted p is below 0.05 and at least 30 paired questions exist.

## 6. Failure categories

Each failure gets the first category that applies, in this order: execution error, empty retrieval, unanswerable mishandled, false refusal, entity not extracted (graph systems), gold not retrieved (not even in the top 20), gold ranked too low (in the top 20 but outside the budget), unhelpful expansion, duplicate retrieval, evidence ignored by the LLM, unsupported answer, other wrong answer.

"Incorrect hyperedge" cannot be detected automatically. Review fact edges in `failure_examples.json` and record the label in `manual_label`.

## 7. Recommended order

1. Validate the dataset, build the index, and read `index_stats.json`. Check that few chunks lack entities and that the hubs make sense.
2. Run retrieval-only on dev, and fix extraction and chunking problems on dev only.
3. Run the ablations on dev and choose the settings.
4. Freeze the settings, then run the test split once with answers.
5. Run `analyze_results` (and optionally `judge`), and label 20 failures per system by hand.

## 7a. The chatbot uses the experiment corpus

With `CHATBOT_STORE=eval` (default) the chatbot searches the same corpus, bge-m3 embeddings and
hypergraph as the experiments. On first start it copies `data/eval_store/<CHATBOT_EVAL_INDEX>` to
`data/chatbot_store/<index>`; PDF uploads and deletions change only that copy, so `eval_store` and
the thesis results are never touched. The chat menu (RAG / HyperRAG / Hybrid) uses the dev-tuned
settings (`CHAT_MODES` in `backend/services/hybrid_retrieval.py`), and each answer lists its
passages under "Sources".

- Back to the old PDF index: put `CHATBOT_STORE=legacy` in `.env` and restart.
- Start the copy again from the experiment index: stop the server, delete `data/chatbot_store`, restart.

## 8. Tests

```bash
python -m pytest tests                              # no Ollama needed: fake embeddings and LLM
python backend/services/test_hybrid_offline.py
```

## 9. Known limitations

- The converted CSV questions are all single-hop, and each is a paraphrase of its own document. Retrieval is easy for every system on them, so multi-hop questions must be written by hand.
- The CSV's source and license are unknown until you fill them in.
- `answer correct` is string-based. A correct answer phrased differently from the gold answer counts as wrong, which is why aliases and the optional judge exist.
- The lexical reranker is a simple baseline, not a trained reranker.
- LLM extraction over the full corpus is slow on a local GPU. Use `--limit-docs` or `--clusters` first, and the cache makes rebuilds cheap.
- Results depend on one generator model (`gemma3:12b`). Report this as a threat to validity.
