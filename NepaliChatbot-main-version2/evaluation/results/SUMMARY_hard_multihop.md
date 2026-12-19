# Hard multi-hop set (`multihop_hard.json`), retrieval only

**All numbers: auto-checked, not human-reviewed.** The 52 questions were drafted by an LLM with a hidden bridge
entity; every one is `verified: false` and was only checked automatically (the evidence sentences exist in the
cited documents). Run with `--allow-unverified`. Treat as a development result until the set is reviewed.

- Set: 52 questions, dev 18 / test 34; 48 are 3-document chains (dev 16 / test 32), 4 are 2-document.
- Indexes: `bge-m3` (entity / gazetteer graph) and `bge-m3-llm-norm-cooc` (normalized LLM fact graph with
  co-occurrence edges). Same corpus, chunks and bge-m3 vectors; only the graph differs, so RAG rows are identical.
- Embeddings: bge-m3 on the PC's Ollama 0.40.22, CPU. No LLM calls (`--no-generate`).
- Systems: the dev-tuned settings from the previous round, loaded unchanged from
  `tune-bge-m3-20261218-235238/systems.json` and `tune-bge-m3-llm-norm-cooc-20261218-235520/systems.json`:
  RAG = top-5 with lexical rerank; HyperRAG = entity_weight 0.3, seed 2 / expand 3 (entity graph) or
  seed 3 / expand 2 (fact graph); Hybrid = RRF, 10 candidates per retriever. Budget 5 passages for all.
  **Nothing was retuned on this set** (neither dev nor test).
- Metrics: R@k = share of gold documents in the top k; all-gold@k = every gold document in the top k;
  doc_hit = all gold documents among the 5 passages (equals all-gold@5 here); MRR = first gold document.
- Tests: paired bootstrap CI and paired permutation p, each system vs RAG; Holm over the two comparisons
  per metric (`python -m evaluation.subset_report`). `*` = p_Holm < 0.05. Dev n = 18 / 16 is below the
  project's 30-question minimum, so dev p-values are descriptive only.
- Result folders: `hard-ent-dev-dev-20261219-214947`, `hard-ent-test-test-20261219-214956`,
  `hard-fact-dev-dev-20261219-215004`, `hard-fact-test-test-20261219-215010` (logs `hard-*.log`).

## Main table, test split (34), auto-checked, not human-reviewed

R@3 / R@5 / all-gold@3 / all-gold@5 / MRR

| System | Entity graph index | Fact graph index |
|---|---|---|
| RAG (rerank) | 0.534 / 0.613 / 0.088 / 0.235 / 0.919 | same |
| HyperRAG | 0.603 / 0.642 / 0.176 / 0.265 / 0.941 | 0.554 / 0.672 / 0.059 / 0.294 / 0.922 |
| Hybrid | 0.544 / 0.701 / 0.118 / 0.382 / 0.892 | 0.534 / 0.691 / 0.088 / 0.353 / 0.882 |

3-document subset of test (32): RAG 0.521 / 0.604 / 0.062 / 0.219 / 0.914; HyperRAG (entity) 0.594 / 0.635 /
0.156 / 0.250 / 0.938; Hybrid (entity) 0.531 / 0.698 / 0.094 / 0.375 / 0.901; HyperRAG (fact) 0.542 / 0.667 /
0.031 / 0.281 / 0.917; Hybrid (fact) 0.521 / 0.688 / 0.062 / 0.344 / 0.891.

**No difference vs RAG is significant after Holm, on any split, index or subset.** Largest effects on test:
Hybrid all-gold@5 +0.147 (entity graph, p_Holm 0.25) and +0.118 (fact graph, p_Holm 0.43); HyperRAG (entity)
R@3 +0.069 (p_Holm 0.44). With 34 questions a difference of about 0.15 in a 0/1 metric is not detectable.

Compared with the earlier (easier, human-verified) multi-hop test set, the set is clearly harder:
RAG all-gold@3 falls from 0.617 to 0.088 and R@5 from 0.840 to 0.613, so the three-document chains are
rarely fully retrieved by any system within 5 passages. Direction of effects (not significant): graph
expansion and fusion help R@5 / all-gold@5 on test; on dev (18) the fact-graph HyperRAG is below RAG.

## Full tables, all questions
Run `hard-ent-dev-dev-20261219-214947` - index `bge-m3`, split dev, n = 18

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|
| rag | 0.611 | 0.704 | 0.222 | 0.389 | 0.389 | 0.917 |
| hyperrag | 0.630 | 0.704 | 0.222 | 0.333 | 0.333 | 0.972 |
| hybrid | 0.630 | 0.722 | 0.222 | 0.444 | 0.444 | 0.972 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | hyperrag vs rag | +0.019 | [-0.074, +0.111] | 1.000 | 1.000 |
| recall@3 | hybrid vs rag | +0.019 | [-0.093, +0.130] | 1.000 | 1.000 |
| recall@5 | hyperrag vs rag | +0.000 | [-0.093, +0.111] | 1.000 | 1.000 |
| recall@5 | hybrid vs rag | +0.019 | [-0.037, +0.074] | 1.000 | 1.000 |
| all_gold@3 | hyperrag vs rag | +0.000 | [-0.167, +0.167] | 1.000 | 1.000 |
| all_gold@3 | hybrid vs rag | +0.000 | [-0.222, +0.222] | 1.000 | 1.000 |
| all_gold@5 | hyperrag vs rag | -0.056 | [-0.222, +0.111] | 1.000 | 1.000 |
| all_gold@5 | hybrid vs rag | +0.056 | [+0.000, +0.167] | 1.000 | 1.000 |
| mrr | hyperrag vs rag | +0.056 | [-0.056, +0.194] | 0.750 | 1.000 |
| mrr | hybrid vs rag | +0.056 | [+0.000, +0.139] | 0.503 | 1.000 |

Run `hard-ent-test-test-20261219-214956` - index `bge-m3`, split test, n = 34

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|
| rag | 0.534 | 0.613 | 0.088 | 0.235 | 0.235 | 0.919 |
| hyperrag | 0.603 | 0.642 | 0.176 | 0.265 | 0.265 | 0.941 |
| hybrid | 0.544 | 0.701 | 0.118 | 0.382 | 0.382 | 0.892 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | hyperrag vs rag | +0.069 | [-0.020, +0.157] | 0.221 | 0.442 |
| recall@3 | hybrid vs rag | +0.010 | [-0.049, +0.069] | 1.000 | 1.000 |
| recall@5 | hyperrag vs rag | +0.029 | [-0.069, +0.137] | 0.712 | 0.712 |
| recall@5 | hybrid vs rag | +0.088 | [+0.000, +0.186] | 0.126 | 0.251 |
| all_gold@3 | hyperrag vs rag | +0.088 | [-0.029, +0.206] | 0.374 | 0.747 |
| all_gold@3 | hybrid vs rag | +0.029 | [-0.059, +0.147] | 1.000 | 1.000 |
| all_gold@5 | hyperrag vs rag | +0.029 | [-0.118, +0.176] | 1.000 | 1.000 |
| all_gold@5 | hybrid vs rag | +0.147 | [+0.000, +0.294] | 0.126 | 0.253 |
| mrr | hyperrag vs rag | +0.022 | [-0.051, +0.103] | 0.753 | 1.000 |
| mrr | hybrid vs rag | -0.027 | [-0.132, +0.081] | 0.712 | 1.000 |

Run `hard-fact-dev-dev-20261219-215004` - index `bge-m3-llm-norm-cooc`, split dev, n = 18

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|
| rag | 0.611 | 0.704 | 0.222 | 0.389 | 0.389 | 0.917 |
| hyperrag | 0.574 | 0.630 | 0.167 | 0.278 | 0.278 | 0.917 |
| hybrid | 0.611 | 0.685 | 0.222 | 0.333 | 0.333 | 0.944 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | hyperrag vs rag | -0.037 | [-0.130, +0.056] | 0.683 | 1.000 |
| recall@3 | hybrid vs rag | +0.000 | [-0.111, +0.093] | 1.000 | 1.000 |
| recall@5 | hyperrag vs rag | -0.074 | [-0.148, +0.000] | 0.220 | 0.441 |
| recall@5 | hybrid vs rag | -0.019 | [-0.056, +0.000] | 1.000 | 1.000 |
| all_gold@3 | hyperrag vs rag | -0.056 | [-0.222, +0.111] | 1.000 | 1.000 |
| all_gold@3 | hybrid vs rag | +0.000 | [-0.222, +0.222] | 1.000 | 1.000 |
| all_gold@5 | hyperrag vs rag | -0.111 | [-0.333, +0.111] | 0.627 | 1.000 |
| all_gold@5 | hybrid vs rag | -0.056 | [-0.167, +0.000] | 1.000 | 1.000 |
| mrr | hyperrag vs rag | +0.000 | [-0.083, +0.083] | 1.000 | 1.000 |
| mrr | hybrid vs rag | +0.028 | [+0.000, +0.083] | 1.000 | 1.000 |

Run `hard-fact-test-test-20261219-215010` - index `bge-m3-llm-norm-cooc`, split test, n = 34

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|
| rag | 0.534 | 0.613 | 0.088 | 0.235 | 0.235 | 0.919 |
| hyperrag | 0.554 | 0.672 | 0.059 | 0.294 | 0.294 | 0.922 |
| hybrid | 0.534 | 0.691 | 0.088 | 0.353 | 0.353 | 0.882 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | hyperrag vs rag | +0.020 | [-0.049, +0.088] | 0.785 | 1.000 |
| recall@3 | hybrid vs rag | +0.000 | [-0.069, +0.069] | 1.000 | 1.000 |
| recall@5 | hyperrag vs rag | +0.059 | [-0.039, +0.167] | 0.372 | 0.372 |
| recall@5 | hybrid vs rag | +0.078 | [-0.010, +0.167] | 0.135 | 0.269 |
| all_gold@3 | hyperrag vs rag | -0.029 | [-0.088, +0.000] | 1.000 | 1.000 |
| all_gold@3 | hybrid vs rag | +0.000 | [-0.088, +0.088] | 1.000 | 1.000 |
| all_gold@5 | hyperrag vs rag | +0.059 | [-0.118, +0.235] | 0.758 | 0.758 |
| all_gold@5 | hybrid vs rag | +0.118 | [+0.000, +0.265] | 0.216 | 0.432 |
| mrr | hyperrag vs rag | +0.002 | [-0.083, +0.096] | 1.000 | 1.000 |
| mrr | hybrid vs rag | -0.037 | [-0.125, +0.059] | 0.509 | 1.000 |

## Full tables, 3-document subset only (dev 16 / test 32)

Run `hard-ent-dev-dev-20261219-214947` - index `bge-m3`, split dev, n = 16

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|
| rag | 0.562 | 0.667 | 0.125 | 0.312 | 0.312 | 0.906 |
| hyperrag | 0.583 | 0.667 | 0.125 | 0.250 | 0.250 | 0.969 |
| hybrid | 0.583 | 0.688 | 0.125 | 0.375 | 0.375 | 0.969 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | hyperrag vs rag | +0.021 | [-0.083, +0.125] | 1.000 | 1.000 |
| recall@3 | hybrid vs rag | +0.021 | [-0.104, +0.146] | 1.000 | 1.000 |
| recall@5 | hyperrag vs rag | +0.000 | [-0.104, +0.125] | 1.000 | 1.000 |
| recall@5 | hybrid vs rag | +0.021 | [-0.042, +0.083] | 1.000 | 1.000 |
| all_gold@3 | hyperrag vs rag | +0.000 | [-0.188, +0.188] | 1.000 | 1.000 |
| all_gold@3 | hybrid vs rag | +0.000 | [-0.250, +0.250] | 1.000 | 1.000 |
| all_gold@5 | hyperrag vs rag | -0.062 | [-0.250, +0.125] | 1.000 | 1.000 |
| all_gold@5 | hybrid vs rag | +0.062 | [+0.000, +0.188] | 1.000 | 1.000 |
| mrr | hyperrag vs rag | +0.062 | [-0.062, +0.219] | 0.747 | 1.000 |
| mrr | hybrid vs rag | +0.062 | [+0.000, +0.156] | 0.501 | 1.000 |

Run `hard-ent-test-test-20261219-214956` - index `bge-m3`, split test, n = 32

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|
| rag | 0.521 | 0.604 | 0.062 | 0.219 | 0.219 | 0.914 |
| hyperrag | 0.594 | 0.635 | 0.156 | 0.250 | 0.250 | 0.938 |
| hybrid | 0.531 | 0.698 | 0.094 | 0.375 | 0.375 | 0.901 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | hyperrag vs rag | +0.073 | [-0.021, +0.167] | 0.217 | 0.435 |
| recall@3 | hybrid vs rag | +0.010 | [-0.052, +0.083] | 1.000 | 1.000 |
| recall@5 | hyperrag vs rag | +0.031 | [-0.073, +0.146] | 0.714 | 0.714 |
| recall@5 | hybrid vs rag | +0.094 | [+0.000, +0.198] | 0.121 | 0.241 |
| all_gold@3 | hyperrag vs rag | +0.094 | [-0.031, +0.219] | 0.366 | 0.733 |
| all_gold@3 | hybrid vs rag | +0.031 | [-0.062, +0.125] | 1.000 | 1.000 |
| all_gold@5 | hyperrag vs rag | +0.031 | [-0.125, +0.188] | 1.000 | 1.000 |
| all_gold@5 | hybrid vs rag | +0.156 | [+0.000, +0.312] | 0.125 | 0.251 |
| mrr | hyperrag vs rag | +0.023 | [-0.055, +0.109] | 0.754 | 1.000 |
| mrr | hybrid vs rag | -0.013 | [-0.120, +0.102] | 0.917 | 1.000 |

Run `hard-fact-dev-dev-20261219-215004` - index `bge-m3-llm-norm-cooc`, split dev, n = 16

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|
| rag | 0.562 | 0.667 | 0.125 | 0.312 | 0.312 | 0.906 |
| hyperrag | 0.521 | 0.583 | 0.062 | 0.188 | 0.188 | 0.906 |
| hybrid | 0.562 | 0.646 | 0.125 | 0.250 | 0.250 | 0.938 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | hyperrag vs rag | -0.042 | [-0.146, +0.062] | 0.691 | 1.000 |
| recall@3 | hybrid vs rag | +0.000 | [-0.104, +0.104] | 1.000 | 1.000 |
| recall@5 | hyperrag vs rag | -0.083 | [-0.167, +0.000] | 0.218 | 0.437 |
| recall@5 | hybrid vs rag | -0.021 | [-0.062, +0.000] | 1.000 | 1.000 |
| all_gold@3 | hyperrag vs rag | -0.062 | [-0.250, +0.125] | 1.000 | 1.000 |
| all_gold@3 | hybrid vs rag | +0.000 | [-0.250, +0.250] | 1.000 | 1.000 |
| all_gold@5 | hyperrag vs rag | -0.125 | [-0.375, +0.125] | 0.628 | 1.000 |
| all_gold@5 | hybrid vs rag | -0.062 | [-0.188, +0.000] | 1.000 | 1.000 |
| mrr | hyperrag vs rag | +0.000 | [-0.094, +0.094] | 1.000 | 1.000 |
| mrr | hybrid vs rag | +0.031 | [+0.000, +0.094] | 1.000 | 1.000 |

Run `hard-fact-test-test-20261219-215010` - index `bge-m3-llm-norm-cooc`, split test, n = 32

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|
| rag | 0.521 | 0.604 | 0.062 | 0.219 | 0.219 | 0.914 |
| hyperrag | 0.542 | 0.667 | 0.031 | 0.281 | 0.281 | 0.917 |
| hybrid | 0.521 | 0.688 | 0.062 | 0.344 | 0.344 | 0.891 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | hyperrag vs rag | +0.021 | [-0.052, +0.094] | 0.793 | 1.000 |
| recall@3 | hybrid vs rag | +0.000 | [-0.073, +0.073] | 1.000 | 1.000 |
| recall@5 | hyperrag vs rag | +0.062 | [-0.042, +0.177] | 0.370 | 0.370 |
| recall@5 | hybrid vs rag | +0.083 | [-0.010, +0.177] | 0.132 | 0.264 |
| all_gold@3 | hyperrag vs rag | -0.031 | [-0.094, +0.000] | 1.000 | 1.000 |
| all_gold@3 | hybrid vs rag | +0.000 | [-0.094, +0.094] | 1.000 | 1.000 |
| all_gold@5 | hyperrag vs rag | +0.062 | [-0.125, +0.250] | 0.757 | 0.757 |
| all_gold@5 | hybrid vs rag | +0.125 | [+0.000, +0.281] | 0.220 | 0.440 |
| mrr | hyperrag vs rag | +0.003 | [-0.083, +0.102] | 1.000 | 1.000 |
| mrr | hybrid vs rag | -0.023 | [-0.109, +0.070] | 0.723 | 1.000 |

