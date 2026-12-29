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


---

# v2: `multihop_hard_v2.json` (111 questions, test split 93), retrieval only

**All numbers: auto-checked, not human-reviewed.** v2 = the 52 questions above (unchanged, byte-identical records)
plus 59 new LLM-drafted 3-document test questions (mh-hard-053 to mh-hard-111), all `verified: false`.
Test split: 93 questions, 91 of them 3-document chains. Dev split unchanged (18) and not re-run.

- Same setup as the v1 run: same two indexes, same `systems.json` files (dev-tuned in the earlier round),
  same budget, bge-m3 on the PC's Ollama 0.40.22 (CPU), `--no-generate --allow-unverified`. **No retuning.**
- Reproducibility check: for the 34 test questions shared with v1, every system on both indexes retrieved
  exactly the same documents as in the v1 run (34/34 identical lists).
- Tests as above: paired bootstrap CI + permutation p vs RAG, Holm over the two comparisons per metric.
- Result folders: `hardv2-ent-test-test-20261219-222509`, `hardv2-fact-test-test-20261219-222533`
  (logs `hardv2-*.log`).

## v2 main table, test split (93), auto-checked, not human-reviewed

R@3 / R@5 / all-gold@3 / all-gold@5 / MRR

| System | Entity graph index | Fact graph index |
|---|---|---|
| RAG (rerank) | 0.522 / 0.640 / 0.108 / 0.301 / 0.849 | same |
| HyperRAG | 0.543 / 0.625 / 0.140 / 0.258 / 0.898 | 0.536 / 0.651 / 0.108 / 0.301 / 0.888 |
| Hybrid | 0.572 / 0.694 / 0.151 / 0.355 / 0.871 | 0.547 / 0.683 / 0.129 / 0.333 / 0.845 |

3-document subset (91): RAG 0.516 / 0.637 / 0.099 / 0.297 / 0.846; HyperRAG (entity) 0.538 / 0.623 / 0.132 /
0.253 / 0.896; Hybrid (entity) 0.568 / 0.692 / 0.143 / 0.352 / 0.874; HyperRAG (fact) 0.531 / 0.648 / 0.099 /
0.297 / 0.885; Hybrid (fact) 0.542 / 0.681 / 0.121 / 0.330 / 0.847.

**No difference vs RAG is significant after Holm** (all 93, and the 3-document subset, on both indexes).
Closest: Hybrid (entity graph) R@3 +0.050, 95% CI [+0.004, +0.097], p 0.046 uncorrected, p_Holm 0.092;
Hybrid (entity graph) R@5 +0.054, CI [+0.004, +0.108], p_Holm 0.139. HyperRAG MRR +0.048 (entity) / +0.038
(fact), not significant. With 93 questions the effects shrank compared with v1 (34): the v1 gaps of about +0.15
in all-gold@5 for Hybrid are +0.05 / +0.03 here, so the v1 trend was partly small-sample noise.
Direction is stable: Hybrid >= RAG on every recall metric on both indexes; HyperRAG mainly gains MRR.

## v2 full tables, all 93 test questions
Run `hardv2-ent-test-test-20261219-222509` - index `bge-m3`, split test, n = 93

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|
| rag | 0.522 | 0.640 | 0.108 | 0.301 | 0.301 | 0.849 |
| hyperrag | 0.543 | 0.625 | 0.140 | 0.258 | 0.258 | 0.898 |
| hybrid | 0.572 | 0.694 | 0.151 | 0.355 | 0.355 | 0.871 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | hyperrag vs rag | +0.022 | [-0.032, +0.075] | 0.533 | 0.533 |
| recall@3 | hybrid vs rag | +0.050 | [+0.004, +0.097] | 0.046 | 0.092 |
| recall@5 | hyperrag vs rag | -0.014 | [-0.075, +0.050] | 0.746 | 0.746 |
| recall@5 | hybrid vs rag | +0.054 | [+0.004, +0.108] | 0.069 | 0.139 |
| all_gold@3 | hyperrag vs rag | +0.032 | [-0.032, +0.097] | 0.538 | 0.684 |
| all_gold@3 | hybrid vs rag | +0.043 | [-0.022, +0.108] | 0.342 | 0.684 |
| all_gold@5 | hyperrag vs rag | -0.043 | [-0.140, +0.054] | 0.535 | 0.623 |
| all_gold@5 | hybrid vs rag | +0.054 | [-0.022, +0.140] | 0.311 | 0.623 |
| mrr | hyperrag vs rag | +0.048 | [-0.007, +0.107] | 0.109 | 0.219 |
| mrr | hybrid vs rag | +0.022 | [-0.042, +0.089] | 0.541 | 0.541 |

Run `hardv2-fact-test-test-20261219-222533` - index `bge-m3-llm-norm-cooc`, split test, n = 93

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|
| rag | 0.522 | 0.640 | 0.108 | 0.301 | 0.301 | 0.849 |
| hyperrag | 0.536 | 0.651 | 0.108 | 0.301 | 0.301 | 0.888 |
| hybrid | 0.547 | 0.683 | 0.129 | 0.333 | 0.333 | 0.845 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | hyperrag vs rag | +0.014 | [-0.032, +0.061] | 0.660 | 0.671 |
| recall@3 | hybrid vs rag | +0.025 | [-0.022, +0.068] | 0.336 | 0.671 |
| recall@5 | hyperrag vs rag | +0.011 | [-0.050, +0.075] | 0.835 | 0.835 |
| recall@5 | hybrid vs rag | +0.043 | [-0.007, +0.097] | 0.145 | 0.290 |
| all_gold@3 | hyperrag vs rag | +0.000 | [-0.054, +0.065] | 1.000 | 1.000 |
| all_gold@3 | hybrid vs rag | +0.022 | [-0.043, +0.086] | 0.756 | 1.000 |
| all_gold@5 | hyperrag vs rag | +0.000 | [-0.108, +0.108] | 1.000 | 1.000 |
| all_gold@5 | hybrid vs rag | +0.032 | [-0.054, +0.118] | 0.615 | 1.000 |
| mrr | hyperrag vs rag | +0.038 | [-0.021, +0.099] | 0.226 | 0.451 |
| mrr | hybrid vs rag | -0.004 | [-0.064, +0.056] | 0.911 | 0.911 |

## v2 full tables, 3-document subset only (91)

Run `hardv2-ent-test-test-20261219-222509` - index `bge-m3`, split test, n = 91

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|
| rag | 0.516 | 0.637 | 0.099 | 0.297 | 0.297 | 0.846 |
| hyperrag | 0.538 | 0.623 | 0.132 | 0.253 | 0.253 | 0.896 |
| hybrid | 0.568 | 0.692 | 0.143 | 0.352 | 0.352 | 0.874 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | hyperrag vs rag | +0.022 | [-0.033, +0.077] | 0.533 | 0.533 |
| recall@3 | hybrid vs rag | +0.051 | [+0.004, +0.099] | 0.053 | 0.105 |
| recall@5 | hyperrag vs rag | -0.015 | [-0.077, +0.051] | 0.744 | 0.744 |
| recall@5 | hybrid vs rag | +0.055 | [+0.004, +0.110] | 0.069 | 0.139 |
| all_gold@3 | hyperrag vs rag | +0.033 | [-0.033, +0.099] | 0.549 | 0.688 |
| all_gold@3 | hybrid vs rag | +0.044 | [-0.022, +0.110] | 0.344 | 0.688 |
| all_gold@5 | hyperrag vs rag | -0.044 | [-0.154, +0.066] | 0.543 | 0.617 |
| all_gold@5 | hybrid vs rag | +0.055 | [-0.022, +0.143] | 0.309 | 0.617 |
| mrr | hyperrag vs rag | +0.049 | [-0.008, +0.108] | 0.104 | 0.208 |
| mrr | hybrid vs rag | +0.027 | [-0.038, +0.093] | 0.437 | 0.437 |

Run `hardv2-fact-test-test-20261219-222533` - index `bge-m3-llm-norm-cooc`, split test, n = 91

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|
| rag | 0.516 | 0.637 | 0.099 | 0.297 | 0.297 | 0.846 |
| hyperrag | 0.531 | 0.648 | 0.099 | 0.297 | 0.297 | 0.885 |
| hybrid | 0.542 | 0.681 | 0.121 | 0.330 | 0.330 | 0.847 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | hyperrag vs rag | +0.015 | [-0.033, +0.066] | 0.660 | 0.675 |
| recall@3 | hybrid vs rag | +0.026 | [-0.022, +0.070] | 0.337 | 0.675 |
| recall@5 | hyperrag vs rag | +0.011 | [-0.051, +0.077] | 0.827 | 0.827 |
| recall@5 | hybrid vs rag | +0.044 | [-0.007, +0.099] | 0.145 | 0.290 |
| all_gold@3 | hyperrag vs rag | +0.000 | [-0.055, +0.066] | 1.000 | 1.000 |
| all_gold@3 | hybrid vs rag | +0.022 | [-0.044, +0.088] | 0.760 | 1.000 |
| all_gold@5 | hyperrag vs rag | +0.000 | [-0.110, +0.110] | 1.000 | 1.000 |
| all_gold@5 | hybrid vs rag | +0.033 | [-0.044, +0.121] | 0.607 | 1.000 |
| mrr | hyperrag vs rag | +0.039 | [-0.023, +0.099] | 0.222 | 0.445 |
| mrr | hybrid vs rag | +0.001 | [-0.060, +0.061] | 1.000 | 1.000 |


---

# v2, human-checked sample: 32 verified test questions, retrieval only

**Human-checked, small sample.** A person (Ashish Dotel) reviewed 40 test questions drawn at random from v2
(mh-hard-009 and mh-hard-010 excluded from the draw because of known defects) on 2026-12-19. The review sheet was
saved at 22:58:46 local time; the review took about 12 minutes for 40 rows (about 18 s per row), which is
quick for three-passage chains, so treat it as a light check rather than a full audit.

- Outcome: 32 yes, 8 no, 0 blank. All 32 accepted questions are 3-document chains (10 from v1, 22 new).
- Rejection reasons, as written by the reviewer:
  mh-hard-008 step 2/3 branch and language-family link inconsistent;
  mh-hard-023 step 2 describes Andhra Pradesh, not the landlocked state asked about;
  mh-hard-026 step 1 names two merging parties, step 2 switches to a different party;
  mh-hard-045 step 2 describes the dynasty, not the associated farming caste group;
  mh-hard-051 step 3 missing (2-document question);
  mh-hard-066 question does not uniquely identify the other sour fruit;
  mh-hard-071 step 1 does not establish the link to Sindhuli district;
  mh-hard-085 step 1 does not connect the monument to the film or actor.
- So about 20% of auto-checked questions failed review (8/40, Wilson 95% CI 10%-35%). The auto-checked v2
  numbers above therefore include a sizeable share of flawed questions.
- Dataset: `evaluation/datasets/multihop_hard_v2_checked.json` = v2 with `verified: true`, `verified_by`,
  `verified_date` on the 32 accepted rows only; `multihop_hard_v2.json` unchanged. Sheet copied to
  `evaluation/datasets/multihop_hard_check40_checked.csv`.
- Run: same indexes and dev-tuned `systems.json` files, no retuning, `--no-generate`, **without**
  `--allow-unverified` (config records `verified_only: true`, 32 questions).
  Folders `hardv2chk-ent-test-test-20261219-225950`, `hardv2chk-fact-test-test-20261219-225959`.

## Human-checked test questions (32)

R@3 / R@5 / all-gold@3 / all-gold@5 / MRR

| System | Entity graph index | Fact graph index |
|---|---|---|
| RAG (rerank) | 0.542 / 0.656 / 0.094 / 0.344 / 0.844 | same |
| HyperRAG | 0.552 / 0.667 / 0.156 / 0.344 / 0.914 | 0.552 / 0.698 / 0.156 / 0.406 / 0.912 |
| Hybrid | 0.583 / 0.740 / 0.156 / 0.469 / 0.901 | 0.562 / 0.729 / 0.188 / 0.438 / 0.867 |

**No difference vs RAG is significant after Holm** (smallest p_Holm 0.24: Hybrid R@5 +0.083 on the entity graph,
CI [+0.010, +0.177]). Direction matches the 93-question auto-checked run (Hybrid and HyperRAG at or above RAG on every
metric here), but with n = 32 only effects of roughly 0.15 or more could be detected.

## Full tables
Run `hardv2chk-ent-test-test-20261219-225950` - index `bge-m3`, split test, n = 32

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|
| rag | 0.542 | 0.656 | 0.094 | 0.344 | 0.344 | 0.844 |
| hyperrag | 0.552 | 0.667 | 0.156 | 0.344 | 0.344 | 0.914 |
| hybrid | 0.583 | 0.740 | 0.156 | 0.469 | 0.469 | 0.901 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | hyperrag vs rag | +0.010 | [-0.094, +0.125] | 1.000 | 1.000 |
| recall@3 | hybrid vs rag | +0.042 | [-0.042, +0.125] | 0.483 | 0.966 |
| recall@5 | hyperrag vs rag | +0.010 | [-0.094, +0.135] | 1.000 | 1.000 |
| recall@5 | hybrid vs rag | +0.083 | [+0.010, +0.177] | 0.120 | 0.241 |
| all_gold@3 | hyperrag vs rag | +0.062 | [-0.094, +0.219] | 0.685 | 1.000 |
| all_gold@3 | hybrid vs rag | +0.062 | [-0.094, +0.219] | 0.681 | 1.000 |
| all_gold@5 | hyperrag vs rag | +0.000 | [-0.156, +0.188] | 1.000 | 1.000 |
| all_gold@5 | hybrid vs rag | +0.125 | [+0.000, +0.281] | 0.226 | 0.453 |
| mrr | hyperrag vs rag | +0.070 | [-0.023, +0.180] | 0.253 | 0.506 |
| mrr | hybrid vs rag | +0.057 | [-0.042, +0.172] | 0.403 | 0.506 |

Run `hardv2chk-fact-test-test-20261219-225959` - index `bge-m3-llm-norm-cooc`, split test, n = 32

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|
| rag | 0.542 | 0.656 | 0.094 | 0.344 | 0.344 | 0.844 |
| hyperrag | 0.552 | 0.698 | 0.156 | 0.406 | 0.406 | 0.912 |
| hybrid | 0.562 | 0.729 | 0.188 | 0.438 | 0.438 | 0.867 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | hyperrag vs rag | +0.010 | [-0.094, +0.115] | 1.000 | 1.000 |
| recall@3 | hybrid vs rag | +0.021 | [-0.073, +0.115] | 0.836 | 1.000 |
| recall@5 | hyperrag vs rag | +0.042 | [-0.073, +0.167] | 0.622 | 0.622 |
| recall@5 | hybrid vs rag | +0.073 | [+0.000, +0.167] | 0.179 | 0.359 |
| all_gold@3 | hyperrag vs rag | +0.062 | [-0.094, +0.219] | 0.697 | 0.913 |
| all_gold@3 | hybrid vs rag | +0.094 | [-0.062, +0.250] | 0.456 | 0.913 |
| all_gold@5 | hyperrag vs rag | +0.062 | [-0.125, +0.250] | 0.759 | 0.759 |
| all_gold@5 | hybrid vs rag | +0.094 | [-0.031, +0.219] | 0.372 | 0.743 |
| mrr | hyperrag vs rag | +0.069 | [-0.025, +0.178] | 0.253 | 0.506 |
| mrr | hybrid vs rag | +0.023 | [-0.062, +0.117] | 0.749 | 0.749 |


---

# v2, all human-checked test questions combined: 75 verified (batch 1 + batch 2), retrieval only

- Batch 2: the remaining 52 test questions of v2 (all test rows except batch 1 and mh-hard-009), reviewed by Ashish Dotel
  on 2026-12-19. The blank sheet was created at 23:02:58 and the checked copy saved at 23:06:34 local time, so
  **about 4 minutes for 52 rows (about 4 s per row)**. That is too fast for a careful three-passage check; report
  batch 2 as a light check and keep the 32-question batch 1 result alongside.
- Outcome: 43 yes, 9 no, 0 blank. Rejection reasons (reviewer's words, Nepali):
  mh-hard-014 दार्जिलिङ र मगधको ऐतिहासिक क्षेत्र मेल खाँदैन;
  mh-hard-015 जिल्लाको सीमा र झापा–कञ्चनपुर जोड्ने दाबी मिल्दैन;
  mh-hard-030 गण्डकीलाई सबैभन्दा गहिरो नदी भन्ने दाबी गलत/असमर्थित;
  mh-hard-050 तेस्रो चरण र उत्तर खाली छन्;
  mh-hard-062 हिउँचितुवाबाट साइबेरियासम्मको ऐतिहासिक फैलावट जोडिँदैन;
  mh-hard-064 दोस्रो विश्वयुद्धको अवधि गलत दिइएको छ;
  mh-hard-081 तेस्रो चरणमा उपत्यका कुन हो भन्ने स्पष्ट छैन;
  mh-hard-101 तनखमा ६६ पुस्तक हुँदैन; उत्तर बाइबलसँग मिसिएको छ;
  mh-hard-107 प्रतापसिंह शाह २७ वर्षमा राजा भएको दाबी मिल्दैन.
- Over both batches 17 of 92 reviewed test questions were rejected (18%).
- `multihop_hard_v2_checked.json` now has 75 verified questions (32 batch 1 + 43 batch 2, `verified_by` records
  the batch), all test split, all 3-document chains. Sheet copied to `evaluation/datasets/multihop_hard_check_batch2_checked.csv`.
- Run: same indexes and dev-tuned `systems.json`, no retuning, `--no-generate`, verified only (config
  `verified_only: true`, 75 questions). Folders `hardv2ver75-ent-test-test-20261219-230714`,
  `hardv2ver75-fact-test-test-20261219-230732`.

## Verified test questions (75)

R@3 / R@5 / all-gold@3 / all-gold@5 / MRR

| System | Entity graph index | Fact graph index |
|---|---|---|
| RAG (rerank) | 0.489 / 0.604 / 0.067 / 0.253 / 0.830 | same |
| HyperRAG | 0.502 / 0.591 / 0.093 / 0.213 / 0.880 | 0.498 / 0.618 / 0.067 / 0.267 / 0.876 |
| Hybrid | 0.529 / 0.653 / 0.093 / 0.280 / 0.853 | 0.502 / 0.640 / 0.080 / 0.253 / 0.828 |

**No difference vs RAG is significant after Holm** (smallest p_Holm 0.32: Hybrid R@5 +0.049 on the entity graph).
Effects are small: Hybrid gains about +0.04 to +0.05 recall on the entity graph and less on the fact graph;
HyperRAG gains MRR (+0.05) but not recall. Hard 3-document chains are rarely fully retrieved in 5 passages by any
system (all-gold@5 0.21-0.28). Conclusion for the thesis: on human-checked hard multi-hop questions, neither
graph-based system significantly outperforms tuned RAG at a 5-passage budget.

## Full tables
Run `hardv2ver75-ent-test-test-20261219-230714` - index `bge-m3`, split test, n = 75

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|
| rag | 0.489 | 0.604 | 0.067 | 0.253 | 0.253 | 0.830 |
| hyperrag | 0.502 | 0.591 | 0.093 | 0.213 | 0.213 | 0.880 |
| hybrid | 0.529 | 0.653 | 0.093 | 0.280 | 0.280 | 0.853 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | hyperrag vs rag | +0.013 | [-0.049, +0.080] | 0.784 | 0.784 |
| recall@3 | hybrid vs rag | +0.040 | [-0.013, +0.093] | 0.185 | 0.370 |
| recall@5 | hyperrag vs rag | -0.013 | [-0.084, +0.062] | 0.816 | 0.816 |
| recall@5 | hybrid vs rag | +0.049 | [-0.013, +0.111] | 0.162 | 0.324 |
| all_gold@3 | hyperrag vs rag | +0.027 | [-0.040, +0.107] | 0.724 | 1.000 |
| all_gold@3 | hybrid vs rag | +0.027 | [-0.040, +0.107] | 0.722 | 1.000 |
| all_gold@5 | hyperrag vs rag | -0.040 | [-0.147, +0.067] | 0.625 | 1.000 |
| all_gold@5 | hybrid vs rag | +0.027 | [-0.067, +0.120] | 0.781 | 1.000 |
| mrr | hyperrag vs rag | +0.050 | [-0.018, +0.119] | 0.172 | 0.343 |
| mrr | hybrid vs rag | +0.023 | [-0.051, +0.099] | 0.575 | 0.575 |

Run `hardv2ver75-fact-test-test-20261219-230732` - index `bge-m3-llm-norm-cooc`, split test, n = 75

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|
| rag | 0.489 | 0.604 | 0.067 | 0.253 | 0.253 | 0.830 |
| hyperrag | 0.498 | 0.618 | 0.067 | 0.267 | 0.267 | 0.876 |
| hybrid | 0.502 | 0.640 | 0.080 | 0.253 | 0.253 | 0.828 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | hyperrag vs rag | +0.009 | [-0.049, +0.067] | 0.883 | 1.000 |
| recall@3 | hybrid vs rag | +0.013 | [-0.036, +0.062] | 0.729 | 1.000 |
| recall@5 | hyperrag vs rag | +0.013 | [-0.062, +0.089] | 0.820 | 0.820 |
| recall@5 | hybrid vs rag | +0.036 | [-0.022, +0.098] | 0.318 | 0.636 |
| all_gold@3 | hyperrag vs rag | +0.000 | [-0.080, +0.080] | 1.000 | 1.000 |
| all_gold@3 | hybrid vs rag | +0.013 | [-0.067, +0.093] | 1.000 | 1.000 |
| all_gold@5 | hyperrag vs rag | +0.013 | [-0.107, +0.133] | 1.000 | 1.000 |
| all_gold@5 | hybrid vs rag | +0.000 | [-0.093, +0.093] | 1.000 | 1.000 |
| mrr | hyperrag vs rag | +0.046 | [-0.025, +0.117] | 0.210 | 0.421 |
| mrr | hybrid vs rag | -0.002 | [-0.071, +0.064] | 0.979 | 0.979 |


---

# Extra analysis: 10-passage budget on the 75 verified test questions (retrieval only)

**Extra analysis on a test set that has already been seen** (the 5-passage results above were looked at first).
Not part of the pre-planned comparison; treat as exploratory. Questions: the same 75 human-checked test questions.

- Systems: the dev-tuned settings scaled to 10 passages without any new tuning: RAG k=10 with lexical rerank;
  HyperRAG seed_k and expand_limit doubled (entity graph 4+6, fact graph 6+4), entity_weight 0.3; Hybrid RRF
  with k=10 and 20 candidates per retriever. Files `evaluation/results/budget10-*/systems.json`.
- recall@10 / all_gold@10 computed from the stored ranking (`subset_report --ks 10`; checked to reproduce
  the stored recall@3/@5 and all_gold@5 exactly). all_gold@10 = doc_hit here.
- Folders `b10-ent-ver75-test-20261220-013541`, `b10-fact-ver75-test-20261220-013602`.

R@10 / all-gold@10 / MRR (budget 10):

| System | Entity graph index | Fact graph index |
|---|---|---|
| RAG (rerank) | 0.733 / 0.440 / 0.843 | same |
| HyperRAG | 0.684 / 0.373 / 0.888 | 0.667 / 0.333 / 0.878 |
| Hybrid | 0.729 / 0.453 / 0.829 | 0.729 / 0.467 / 0.820 |

- Doubling the budget raises the share of fully retrieved chains for every system (all-gold 0.25 -> 0.44 for RAG).
- The graph systems do **not** gain more than RAG from the larger budget: HyperRAG is below RAG on R@10
  (-0.05 entity, -0.07 fact; fact p 0.043 uncorrected, p_Holm 0.086) and Hybrid is level with RAG.
  No difference vs RAG is significant after Holm. On the fact graph, the wider candidate pool lowers Hybrid's
  top-5 (all_gold@5 -0.08, p_Holm 0.056), which shows the fusion settings tuned for budget 5 do not transfer
  unchanged.
- So the 5-passage conclusion is not an artefact of a too-small budget: graph expansion does not recover the
  missing chain documents better than dense retrieval with more passages.

## Full tables (budget 10)
Run `b10-ent-ver75-test-20261220-013541` - index `bge-m3`, split test, n = 75

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr | recall@10 | all_gold@10 |
|---|---|---|---|---|---|---|---|---|
| rag | 0.498 | 0.618 | 0.067 | 0.253 | 0.440 | 0.843 | 0.733 | 0.440 |
| hyperrag | 0.511 | 0.582 | 0.093 | 0.267 | 0.373 | 0.888 | 0.684 | 0.373 |
| hybrid | 0.484 | 0.604 | 0.093 | 0.267 | 0.453 | 0.829 | 0.729 | 0.453 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | hyperrag vs rag | +0.013 | [-0.040, +0.071] | 0.754 | 1.000 |
| recall@3 | hybrid vs rag | -0.013 | [-0.067, +0.036] | 0.729 | 1.000 |
| recall@5 | hyperrag vs rag | -0.036 | [-0.098, +0.031] | 0.360 | 0.721 |
| recall@5 | hybrid vs rag | -0.013 | [-0.067, +0.040] | 0.754 | 0.754 |
| all_gold@3 | hyperrag vs rag | +0.027 | [-0.053, +0.107] | 0.750 | 1.000 |
| all_gold@3 | hybrid vs rag | +0.027 | [-0.040, +0.107] | 0.724 | 1.000 |
| all_gold@5 | hyperrag vs rag | +0.013 | [-0.080, +0.120] | 1.000 | 1.000 |
| all_gold@5 | hybrid vs rag | +0.013 | [-0.053, +0.080] | 1.000 | 1.000 |
| mrr | hyperrag vs rag | +0.045 | [-0.017, +0.108] | 0.169 | 0.338 |
| mrr | hybrid vs rag | -0.014 | [-0.080, +0.051] | 0.683 | 0.683 |
| recall@10 | hyperrag vs rag | -0.049 | [-0.107, +0.004] | 0.129 | 0.259 |
| recall@10 | hybrid vs rag | -0.004 | [-0.058, +0.049] | 1.000 | 1.000 |
| all_gold@10 | hyperrag vs rag | -0.067 | [-0.187, +0.053] | 0.383 | 0.766 |
| all_gold@10 | hybrid vs rag | +0.013 | [-0.107, +0.133] | 1.000 | 1.000 |

Run `b10-fact-ver75-test-20261220-013602` - index `bge-m3-llm-norm-cooc`, split test, n = 75

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr | recall@10 | all_gold@10 |
|---|---|---|---|---|---|---|---|---|
| rag | 0.498 | 0.618 | 0.067 | 0.253 | 0.440 | 0.843 | 0.733 | 0.440 |
| hyperrag | 0.511 | 0.573 | 0.093 | 0.160 | 0.333 | 0.878 | 0.667 | 0.333 |
| hybrid | 0.467 | 0.569 | 0.067 | 0.173 | 0.467 | 0.820 | 0.729 | 0.467 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | hyperrag vs rag | +0.013 | [-0.040, +0.071] | 0.754 | 0.754 |
| recall@3 | hybrid vs rag | -0.031 | [-0.080, +0.018] | 0.295 | 0.590 |
| recall@5 | hyperrag vs rag | -0.044 | [-0.102, +0.013] | 0.165 | 0.165 |
| recall@5 | hybrid vs rag | -0.049 | [-0.093, -0.009] | 0.042 | 0.083 |
| all_gold@3 | hyperrag vs rag | +0.027 | [-0.053, +0.107] | 0.750 | 1.000 |
| all_gold@3 | hybrid vs rag | +0.000 | [-0.080, +0.080] | 1.000 | 1.000 |
| all_gold@5 | hyperrag vs rag | -0.093 | [-0.187, -0.013] | 0.062 | 0.062 |
| all_gold@5 | hybrid vs rag | -0.080 | [-0.147, -0.027] | 0.028 | 0.056 |
| mrr | hyperrag vs rag | +0.035 | [-0.029, +0.099] | 0.295 | 0.589 |
| mrr | hybrid vs rag | -0.022 | [-0.088, +0.043] | 0.505 | 0.589 |
| recall@10 | hyperrag vs rag | -0.067 | [-0.124, -0.009] | 0.043 | 0.086 |
| recall@10 | hybrid vs rag | -0.004 | [-0.058, +0.049] | 1.000 | 1.000 |
| all_gold@10 | hyperrag vs rag | -0.107 | [-0.240, +0.027] | 0.190 | 0.381 |
| all_gold@10 | hybrid vs rag | +0.027 | [-0.093, +0.147] | 0.826 | 0.826 |


---

# Answer generation on the 75 verified test questions (entity-graph index, 5 passages)

- Generator: gemma3:12b (same model files as before), temperature 0, seed 42, max 1024 tokens, prompt
  `answer-ne-v1`, identical for all three systems; run on the PC's Ollama 0.40.22 on CPU (about 30 s per answer,
  225 answers, 01:41-03:29 local). Same dev-tuned retrieval settings; no retuning. 0 errors.
- Retrieval metrics of this run equal the retrieval-only run on the same 75 questions (sanity check).
- Automatic answer metrics only (no LLM judge yet): answer_correct = gold answer (or alias) contained in the
  answer and not a refusal; exact_match and token_f1 after Nepali normalisation.
- Folder `gen-ver75-ent-test-20261220-014110`.

| System | answer_correct | exact_match | token_f1 | refusals ("थाहा छैन") |
|---|---|---|---|---|
| RAG (rerank) | 0.253 | 0.173 | 0.351 | 20 / 75 |
| HyperRAG | 0.227 | 0.173 | 0.302 | 23 / 75 |
| Hybrid | 0.253 | 0.187 | 0.315 | 20 / 75 |

**No answer-metric difference vs RAG is significant** (paired, Holm over the two comparisons; smallest p_Holm 0.77).

Where the errors come from (answer_correct split by whether all 3 gold documents were in the 5 passages):

| System | all 3 retrieved | chain incomplete |
|---|---|---|
| RAG | 0.53 (n=19) | 0.16 (n=56) |
| HyperRAG | 0.75 (n=16) | 0.09 (n=59) |
| Hybrid | 0.57 (n=21) | 0.13 (n=54) |

When the full chain is retrieved, the LLM answers correctly about half to three quarters of the time; when it is not,
it rarely does. So answer quality on hard multi-hop questions is limited mainly by retrieval of the complete chain,
which none of the systems does well at 5 passages. (The HyperRAG 0.75 rests on 16 questions; descriptive only.)

## Full tables
Run `gen-ver75-ent-test-20261220-014110` - index `bge-m3`, split test, n = 75

| System | answer_correct | exact_match | token_f1 | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|---|---|---|
| rag | 0.253 | 0.173 | 0.351 | 0.489 | 0.604 | 0.067 | 0.253 | 0.253 | 0.830 |
| hyperrag | 0.227 | 0.173 | 0.302 | 0.502 | 0.591 | 0.093 | 0.213 | 0.213 | 0.880 |
| hybrid | 0.253 | 0.187 | 0.315 | 0.529 | 0.653 | 0.093 | 0.280 | 0.280 | 0.853 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| answer_correct | hyperrag vs rag | -0.027 | [-0.120, +0.067] | 0.787 | 1.000 |
| answer_correct | hybrid vs rag | +0.000 | [-0.093, +0.093] | 1.000 | 1.000 |
| exact_match | hyperrag vs rag | +0.000 | [-0.093, +0.093] | 1.000 | 1.000 |
| exact_match | hybrid vs rag | +0.013 | [-0.067, +0.107] | 1.000 | 1.000 |
| token_f1 | hyperrag vs rag | -0.049 | [-0.156, +0.059] | 0.385 | 0.770 |
| token_f1 | hybrid vs rag | -0.035 | [-0.132, +0.061] | 0.476 | 0.770 |
| recall@3 | hyperrag vs rag | +0.013 | [-0.049, +0.080] | 0.784 | 0.784 |
| recall@3 | hybrid vs rag | +0.040 | [-0.013, +0.093] | 0.185 | 0.370 |
| recall@5 | hyperrag vs rag | -0.013 | [-0.084, +0.062] | 0.816 | 0.816 |
| recall@5 | hybrid vs rag | +0.049 | [-0.013, +0.111] | 0.162 | 0.324 |
| all_gold@3 | hyperrag vs rag | +0.027 | [-0.040, +0.107] | 0.724 | 1.000 |
| all_gold@3 | hybrid vs rag | +0.027 | [-0.040, +0.107] | 0.722 | 1.000 |
| all_gold@5 | hyperrag vs rag | -0.040 | [-0.147, +0.067] | 0.625 | 1.000 |
| all_gold@5 | hybrid vs rag | +0.027 | [-0.067, +0.120] | 0.781 | 1.000 |
| mrr | hyperrag vs rag | +0.050 | [-0.018, +0.119] | 0.172 | 0.343 |
| mrr | hybrid vs rag | +0.023 | [-0.051, +0.099] | 0.575 | 0.575 |


## LLM judge on the same 225 answers (llama3.1, not reliable enough to report as a main result)

- Judge: llama3.1:latest (a different model family from the gemma3 generator), `evaluation.judge`, temperature 0,
  run on a copy of the run folder (`gen-ver75-ent-judged-llama3.1`, 06:2x-08:13 local, 225/225 judged, 0 errors).
  A first attempt with qwen3:8b returned empty output (its thinking used up the 64-token limit); it was stopped and
  discarded (`judge-ver75-qwen3-failed.log`).

| System | judge_correct | judge_faithful | judge_relevant |
|---|---|---|---|
| RAG (rerank) | 0.453 | 0.640 | 0.920 |
| HyperRAG | 0.453 | 0.640 | 0.907 |
| Hybrid | 0.440 | 0.680 | 0.880 |

No judged difference vs RAG is significant (all p_Holm >= 0.76).

**Judge validity:** judge_correct agrees with the automatic answer_correct on 78% of answers. In 48 cases the judge
says correct and the automatic metric says wrong: some are fair (partial-form matches such as "१३" vs "१३ देश",
spelling variants), but 14 of the 48 are refusals ("मलाई थाहा छैन") and others are plainly wrong (for example
"१९८४" for gold "१९८८", "गण्डकी अञ्चल" for gold "पोखरा"). The judge is therefore too lenient to use without a
human agreement check. The automatic answer_correct is a lower bound (strict containment); the true accuracy lies
between 0.25 and 0.45 for every system, and the ranking of systems is the same under both measures (no system
differs from RAG). Before quoting judge numbers, label about 30 answers by hand and report agreement.

---

# Ablation of HyperRAG (entity graph), additional analysis

- What: the dev-tuned HyperRAG (seed 2 / expand 3, entity_weight 0.3, budget 5) with parts removed:
  `hyp-no-expansion` (5 seed edges, no graph expansion), `hyp-no-entity-bonus` (entity_weight 0, seeds by vector
  similarity only), and both removed. RAG included for reference. Retrieval only, bge-m3, entity-graph index.
- Nothing tuned. Two-hop dev (54) is the clean set; two-hop test (47) and the 75 human-checked hard test questions
  were already examined, so this is an additional analysis, not a new main result.
- Comparisons are against the full HyperRAG (`subset_report --baseline hyperrag`), Holm over the four comparisons.
- Systems file `ablation-bge-m3/systems.json`; folders `abl-2hop-dev-dev-20261221-042529`,
  `abl-2hop-test-20261221-042509`, `abl-hard75-test-20261221-042445`.

R@5 / all-gold@5 / MRR

| System | Two-hop dev (54) | Two-hop test (47) | Hard 3-doc test (75) |
|---|---|---|---|
| RAG (rerank) | 0.880 / 0.759 / 0.991 | 0.840 / 0.681 / 0.957 | 0.604 / 0.253 / 0.830 |
| HyperRAG (full) | 0.870 / 0.741 / 0.991 | 0.830 / 0.681 / 0.968 | 0.591 / 0.213 / 0.880 |
| − graph expansion | 0.852 / 0.704 / 0.991 | 0.819 / 0.660 / 0.968 | 0.569 / 0.160 / 0.885 |
| − entity bonus | 0.852 / 0.741 / 0.944 | 0.830 / 0.660 / 0.951 | 0.556 / 0.160 / 0.827 |
| − both | 0.824 / 0.648 / 0.954 | 0.819 / 0.638 / 0.952 | 0.560 / 0.173 / 0.829 |

**No ablation differs significantly from the full HyperRAG on any set** (smallest p_Holm 0.30). The direction is
consistent: graph expansion mainly adds complete chains (all-gold@5 −0.02 to −0.05 without it) and the entity
bonus mainly improves the rank of the first relevant passage (MRR −0.02 to −0.05 without it); removing both is
worst on two-hop dev (all-gold@5 −0.09). Each component helps a little, but together they only bring HyperRAG to
the level of the reranked vector baseline, not beyond it.

## Full tables
Run `abl-2hop-dev-dev-20261221-042529` - index `bge-m3`, split dev, n = 54

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|
| rag | 0.824 | 0.880 | 0.648 | 0.759 | 0.759 | 0.991 |
| hyperrag | 0.824 | 0.870 | 0.648 | 0.741 | 0.741 | 0.991 |
| hyp-no-expansion | 0.806 | 0.852 | 0.611 | 0.704 | 0.704 | 0.991 |
| hyp-no-entity-bonus | 0.796 | 0.852 | 0.630 | 0.741 | 0.741 | 0.944 |
| hyp-no-exp-no-entity | 0.769 | 0.824 | 0.556 | 0.648 | 0.648 | 0.954 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | rag vs hyperrag | +0.000 | [-0.083, +0.083] | 1.000 | 1.000 |
| recall@3 | hyp-no-expansion vs hyperrag | -0.019 | [-0.074, +0.028] | 0.721 | 1.000 |
| recall@3 | hyp-no-entity-bonus vs hyperrag | -0.028 | [-0.083, +0.028] | 0.502 | 1.000 |
| recall@3 | hyp-no-exp-no-entity vs hyperrag | -0.056 | [-0.120, +0.009] | 0.179 | 0.718 |
| recall@5 | rag vs hyperrag | +0.009 | [-0.065, +0.083] | 1.000 | 1.000 |
| recall@5 | hyp-no-expansion vs hyperrag | -0.019 | [-0.083, +0.046] | 0.774 | 1.000 |
| recall@5 | hyp-no-entity-bonus vs hyperrag | -0.019 | [-0.056, +0.019] | 0.631 | 1.000 |
| recall@5 | hyp-no-exp-no-entity vs hyperrag | -0.046 | [-0.111, +0.009] | 0.219 | 0.875 |
| all_gold@3 | rag vs hyperrag | +0.000 | [-0.167, +0.167] | 1.000 | 1.000 |
| all_gold@3 | hyp-no-expansion vs hyperrag | -0.037 | [-0.148, +0.056] | 0.721 | 1.000 |
| all_gold@3 | hyp-no-entity-bonus vs hyperrag | -0.019 | [-0.111, +0.074] | 1.000 | 1.000 |
| all_gold@3 | hyp-no-exp-no-entity vs hyperrag | -0.093 | [-0.222, +0.037] | 0.268 | 1.000 |
| all_gold@5 | rag vs hyperrag | +0.019 | [-0.130, +0.167] | 1.000 | 1.000 |
| all_gold@5 | hyp-no-expansion vs hyperrag | -0.037 | [-0.167, +0.093] | 0.774 | 1.000 |
| all_gold@5 | hyp-no-entity-bonus vs hyperrag | +0.000 | [-0.056, +0.056] | 1.000 | 1.000 |
| all_gold@5 | hyp-no-exp-no-entity vs hyperrag | -0.093 | [-0.222, +0.019] | 0.219 | 0.875 |
| mrr | rag vs hyperrag | +0.000 | [-0.028, +0.028] | 1.000 | 1.000 |
| mrr | hyp-no-expansion vs hyperrag | +0.000 | [+0.000, +0.000] | 1.000 | 1.000 |
| mrr | hyp-no-entity-bonus vs hyperrag | -0.046 | [-0.102, +0.000] | 0.243 | 0.971 |
| mrr | hyp-no-exp-no-entity vs hyperrag | -0.036 | [-0.081, +0.000] | 0.243 | 0.971 |

Run `abl-2hop-test-20261221-042509` - index `bge-m3`, split test, n = 47

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|
| rag | 0.809 | 0.840 | 0.617 | 0.681 | 0.681 | 0.957 |
| hyperrag | 0.755 | 0.830 | 0.532 | 0.681 | 0.681 | 0.968 |
| hyp-no-expansion | 0.755 | 0.819 | 0.532 | 0.660 | 0.660 | 0.968 |
| hyp-no-entity-bonus | 0.723 | 0.830 | 0.468 | 0.660 | 0.660 | 0.951 |
| hyp-no-exp-no-entity | 0.734 | 0.819 | 0.489 | 0.638 | 0.638 | 0.952 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | rag vs hyperrag | +0.053 | [-0.021, +0.128] | 0.257 | 1.000 |
| recall@3 | hyp-no-expansion vs hyperrag | +0.000 | [-0.043, +0.043] | 1.000 | 1.000 |
| recall@3 | hyp-no-entity-bonus vs hyperrag | -0.032 | [-0.096, +0.043] | 0.554 | 1.000 |
| recall@3 | hyp-no-exp-no-entity vs hyperrag | -0.021 | [-0.096, +0.053] | 0.769 | 1.000 |
| recall@5 | rag vs hyperrag | +0.011 | [-0.074, +0.085] | 1.000 | 1.000 |
| recall@5 | hyp-no-expansion vs hyperrag | -0.011 | [-0.074, +0.053] | 1.000 | 1.000 |
| recall@5 | hyp-no-entity-bonus vs hyperrag | +0.000 | [-0.064, +0.064] | 1.000 | 1.000 |
| recall@5 | hyp-no-exp-no-entity vs hyperrag | -0.011 | [-0.085, +0.064] | 1.000 | 1.000 |
| all_gold@3 | rag vs hyperrag | +0.085 | [-0.064, +0.234] | 0.386 | 1.000 |
| all_gold@3 | hyp-no-expansion vs hyperrag | +0.000 | [-0.085, +0.085] | 1.000 | 1.000 |
| all_gold@3 | hyp-no-entity-bonus vs hyperrag | -0.064 | [-0.170, +0.043] | 0.449 | 1.000 |
| all_gold@3 | hyp-no-exp-no-entity vs hyperrag | -0.043 | [-0.170, +0.085] | 0.757 | 1.000 |
| all_gold@5 | rag vs hyperrag | +0.000 | [-0.149, +0.149] | 1.000 | 1.000 |
| all_gold@5 | hyp-no-expansion vs hyperrag | -0.021 | [-0.149, +0.106] | 1.000 | 1.000 |
| all_gold@5 | hyp-no-entity-bonus vs hyperrag | -0.021 | [-0.128, +0.085] | 1.000 | 1.000 |
| all_gold@5 | hyp-no-exp-no-entity vs hyperrag | -0.043 | [-0.191, +0.106] | 0.775 | 1.000 |
| mrr | rag vs hyperrag | -0.011 | [-0.074, +0.053] | 1.000 | 1.000 |
| mrr | hyp-no-expansion vs hyperrag | +0.000 | [+0.000, +0.000] | 1.000 | 1.000 |
| mrr | hyp-no-entity-bonus vs hyperrag | -0.017 | [-0.072, +0.032] | 0.747 | 1.000 |
| mrr | hyp-no-exp-no-entity vs hyperrag | -0.016 | [-0.069, +0.032] | 0.747 | 1.000 |

Run `abl-hard75-test-20261221-042445` - index `bge-m3`, split test, n = 75

| System | recall@3 | recall@5 | all_gold@3 | all_gold@5 | doc_hit | mrr |
|---|---|---|---|---|---|---|
| rag | 0.489 | 0.604 | 0.067 | 0.253 | 0.253 | 0.830 |
| hyperrag | 0.502 | 0.591 | 0.093 | 0.213 | 0.213 | 0.880 |
| hyp-no-expansion | 0.511 | 0.569 | 0.093 | 0.160 | 0.160 | 0.885 |
| hyp-no-entity-bonus | 0.476 | 0.556 | 0.107 | 0.160 | 0.160 | 0.827 |
| hyp-no-exp-no-entity | 0.458 | 0.560 | 0.053 | 0.173 | 0.173 | 0.829 |

| Metric | Comparison | diff | 95% CI | p (perm.) | p Holm |
|---|---|---|---|---|---|
| recall@3 | rag vs hyperrag | -0.013 | [-0.080, +0.049] | 0.784 | 1.000 |
| recall@3 | hyp-no-expansion vs hyperrag | +0.009 | [-0.031, +0.049] | 0.832 | 1.000 |
| recall@3 | hyp-no-entity-bonus vs hyperrag | -0.027 | [-0.084, +0.036] | 0.478 | 1.000 |
| recall@3 | hyp-no-exp-no-entity vs hyperrag | -0.044 | [-0.098, +0.009] | 0.135 | 0.542 |
| recall@5 | rag vs hyperrag | +0.013 | [-0.062, +0.084] | 0.816 | 1.000 |
| recall@5 | hyp-no-expansion vs hyperrag | -0.022 | [-0.071, +0.031] | 0.483 | 1.000 |
| recall@5 | hyp-no-entity-bonus vs hyperrag | -0.036 | [-0.098, +0.027] | 0.348 | 1.000 |
| recall@5 | hyp-no-exp-no-entity vs hyperrag | -0.031 | [-0.093, +0.031] | 0.404 | 1.000 |
| all_gold@3 | rag vs hyperrag | -0.027 | [-0.107, +0.040] | 0.724 | 1.000 |
| all_gold@3 | hyp-no-expansion vs hyperrag | +0.000 | [-0.080, +0.080] | 1.000 | 1.000 |
| all_gold@3 | hyp-no-entity-bonus vs hyperrag | +0.013 | [-0.053, +0.080] | 1.000 | 1.000 |
| all_gold@3 | hyp-no-exp-no-entity vs hyperrag | -0.040 | [-0.107, +0.027] | 0.457 | 1.000 |
| all_gold@5 | rag vs hyperrag | +0.040 | [-0.067, +0.147] | 0.625 | 1.000 |
| all_gold@5 | hyp-no-expansion vs hyperrag | -0.053 | [-0.147, +0.040] | 0.385 | 1.000 |
| all_gold@5 | hyp-no-entity-bonus vs hyperrag | -0.053 | [-0.147, +0.040] | 0.427 | 1.000 |
| all_gold@5 | hyp-no-exp-no-entity vs hyperrag | -0.040 | [-0.133, +0.053] | 0.579 | 1.000 |
| mrr | rag vs hyperrag | -0.050 | [-0.119, +0.018] | 0.172 | 0.343 |
| mrr | hyp-no-expansion vs hyperrag | +0.005 | [-0.001, +0.016] | 0.492 | 0.492 |
| mrr | hyp-no-entity-bonus vs hyperrag | -0.053 | [-0.114, +0.003] | 0.085 | 0.304 |
| mrr | hyp-no-exp-no-entity vs hyperrag | -0.051 | [-0.110, +0.002] | 0.076 | 0.304 |


---

# English and code-mixed questions (human-checked translations, additional analysis)

- Translations made by gemma3:12b (temperature 0, seed 42) from the verified Nepali test questions, then
  checked by Ashish Dotel (2026-12-21). Each row was marked y/n with a reason for most rejections
  (e.g. changed relation, wrong name, garbled romanisation). Approved, by set:

| Set | English approved | Code-mixed approved |
|---|---|---|
| Two-hop test | 29 / 47 | 37 / 47 |
| Hard 3-doc test | 44 / 75 | 55 / 75 |

- Only approved questions are evaluated below (`*_en_checked.json`, `*_mixed_checked.json`, built by
  `evaluation/apply_translation_review.py`; the rejected ones are kept with verified=false). Each is paired with
  the Nepali original of the same question. Retrieval only, frozen dev-tuned systems, nothing retuned;
  Holm per metric over the 6 comparisons. The test sets were already examined, so this is an additional
  analysis. Two-hop English has n = 29, just under the 30 pairs used elsewhere as a minimum.
- Runs: `lang-{2hop,hard75}-{en,mixed}-checked-test-*` against `lang-{2hop,hard75}-ne-test-*`.

R@5 / all-gold@5 / MRR, Nepali original → translated version, same questions

| Set | System | English (approved) | Code-mixed (approved) |
|---|---|---|---|
| Two-hop | RAG | 0.828/0.655/0.948 → 0.672/0.379/0.772 | 0.811/0.622/0.959 → 0.622/0.378/0.636 |
| (29 / 37) | HyperRAG | 0.845/0.690/0.983 → 0.655/0.483/0.714 | 0.811/0.649/0.973 → 0.541/0.378/0.676 |
| | Hybrid | 0.845/0.690/0.983 → 0.741/0.517/0.774 | 0.811/0.622/0.965 → 0.581/0.378/0.713 |
| Hard 3-doc | RAG | 0.629/0.295/0.812 → 0.424/0.091/0.589 | 0.612/0.291/0.829 → 0.436/0.109/0.704 |
| (44 / 55) | HyperRAG | 0.629/0.295/0.898 → 0.341/0.068/0.491 | 0.582/0.200/0.877 → 0.442/0.091/0.626 |
| | Hybrid | 0.697/0.341/0.867 → 0.394/0.091/0.567 | 0.661/0.291/0.839 → 0.473/0.109/0.675 |

Questions where the gazetteer found a query entity, translated vs Nepali (same questions):
two-hop English 0.10 vs 0.90, mixed 0.62 vs 0.89; hard English 0.18 vs 0.98, mixed 0.82 vs 1.00.

**What it shows:**
- The drop holds on the human-approved translations. MRR falls significantly for every system and set
  (p_Holm ≤ 0.03), and so does R@5 everywhere except two-hop English (p_Holm 0.06–0.11, n = 29).
  all-gold@5 falls in every cell; it is significant on the hard set (except HyperRAG code-mixed,
  p_Holm 0.107) and only partly on two-hop.
- HyperRAG loses the most MRR on English (−0.27 two-hop, −0.41 hard), in line with the gazetteer seeding
  only 10–18% of English questions. Code-mixed questions keep more entities (62–82%) because the
  Nepali words stay in Devanagari.
- The method was not changed. Possible fixes (future work): English titles (`title_en`) in the gazetteer,
  or translating the query to Nepali before retrieval.

## Earlier result on all translations, before the review (unverified, secondary)


- **UNVERIFIED.** The English and code-mixed questions were made by gemma3:12b (temperature 0, seed 42),
  with `evaluation/translate_questions.py`, from the 47 verified two-hop test questions and the 75
  human-checked hard test questions. Nobody has checked the translations yet. Review sheets:
  `evaluation/datasets/multihop_test47_translation_review.csv` and `hard75_translation_review.csv`.
  Gold documents and answers are unchanged, because the documents are the same.
- In "code-mixed" questions the sentence stays in Devanagari and names are in English. In 12/47 and 10/75
  questions the model romanised the whole sentence instead (Devanagari share < 0.3, column
  `mixed_devanagari_share`). These are still counted.
- Retrieval only, bge-m3 entity index, the same frozen dev-tuned systems (`tune-bge-m3-20261218-235238/systems.json`),
  nothing retuned. Each version is compared with the Nepali originals, paired by question
  (`evaluation/compare_runs.py`), Holm over the 6 (version × system) comparisons for each metric.
  These test sets were already examined, so this is an additional analysis.
- Runs: `lang-2hop-{ne,en,mixed}-test-*`, `lang-hard75-{ne,en,mixed}-test-*`.

R@5 / all-gold@5 / MRR

| Set | System | Nepali | English | Code-mixed |
|---|---|---|---|---|
| Two-hop (47) | RAG | 0.840 / 0.681 / 0.957 | 0.681 / 0.426 / 0.789 | 0.660 / 0.426 / 0.666 |
| | HyperRAG | 0.830 / 0.681 / 0.968 | 0.649 / 0.468 / 0.728 | 0.574 / 0.404 / 0.688 |
| | Hybrid | 0.840 / 0.681 / 0.962 | 0.723 / 0.511 / 0.790 | 0.617 / 0.404 / 0.724 |
| Hard 3-doc (75) | RAG | 0.604 / 0.253 / 0.830 | 0.418 / 0.093 / 0.606 | 0.400 / 0.107 / 0.640 |
| | HyperRAG | 0.591 / 0.213 / 0.880 | 0.360 / 0.093 / 0.529 | 0.373 / 0.080 / 0.542 |
| | Hybrid | 0.653 / 0.280 / 0.853 | 0.404 / 0.093 / 0.588 | 0.418 / 0.093 / 0.588 |

Questions in which the gazetteer found at least one query entity (seeds the hypergraph's entity bonus):

| Set | Nepali | English | Code-mixed |
|---|---|---|---|
| Two-hop (47) | 0.91 | 0.13 | 0.57 |
| Hard 3-doc (75) | 0.99 | 0.19 | 0.76 |

**What it shows (if the translations hold up on review):**
- All three systems lose a lot on English and code-mixed questions: R@5 drops by 0.12 to 0.26, MRR by
  0.17 to 0.35. Almost every drop is significant after Holm (exceptions: two-hop English all-gold@5 for
  HyperRAG and Hybrid, p_Holm 0.061).
- HyperRAG drops the most in MRR (−0.24 to −0.35). A likely reason is that the gazetteer only matches
  Devanagari titles: it found an entity in 13–19% of English questions, against 91–99% of Nepali
  ones, so the entity bonus and expansion seeds mostly fall away. The method was not changed in this run.
- For a Nepali chatbot that users may query in English or mixed script, this is the main weakness found
  so far. Two possible fixes for future work are adding English titles (`title_en`) to the gazetteer and
  translating the query before retrieval. Neither was tried here.

## Full tables

### Two-hop test (47)
Base: `lang-2hop-ne-test-20261221-050359`

**recall@3**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| lang-2hop-en-test-20261221-053720 | rag | 47 | 0.809 | 0.596 | -0.213 [-0.298, -0.128] | 0.000 | 0.001 |
| lang-2hop-en-test-20261221-053720 | hyperrag | 47 | 0.755 | 0.553 | -0.202 [-0.309, -0.096] | 0.001 | 0.002 |
| lang-2hop-en-test-20261221-053720 | hybrid | 47 | 0.819 | 0.649 | -0.170 [-0.277, -0.064] | 0.005 | 0.005 |
| lang-2hop-mixed-test-20261221-053752 | rag | 47 | 0.809 | 0.500 | -0.309 [-0.404, -0.213] | 0.000 | 0.001 |
| lang-2hop-mixed-test-20261221-053752 | hyperrag | 47 | 0.755 | 0.500 | -0.255 [-0.362, -0.160] | 0.000 | 0.001 |
| lang-2hop-mixed-test-20261221-053752 | hybrid | 47 | 0.819 | 0.553 | -0.266 [-0.372, -0.170] | 0.000 | 0.001 |

**recall@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| lang-2hop-en-test-20261221-053720 | rag | 47 | 0.840 | 0.681 | -0.160 [-0.255, -0.074] | 0.002 | 0.006 |
| lang-2hop-en-test-20261221-053720 | hyperrag | 47 | 0.830 | 0.649 | -0.181 [-0.298, -0.064] | 0.007 | 0.015 |
| lang-2hop-en-test-20261221-053720 | hybrid | 47 | 0.840 | 0.723 | -0.117 [-0.202, -0.043] | 0.013 | 0.015 |
| lang-2hop-mixed-test-20261221-053752 | rag | 47 | 0.840 | 0.660 | -0.181 [-0.277, -0.085] | 0.001 | 0.005 |
| lang-2hop-mixed-test-20261221-053752 | hyperrag | 47 | 0.830 | 0.574 | -0.255 [-0.372, -0.149] | 0.000 | 0.001 |
| lang-2hop-mixed-test-20261221-053752 | hybrid | 47 | 0.840 | 0.617 | -0.223 [-0.319, -0.138] | 0.000 | 0.001 |

**all_gold@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| lang-2hop-en-test-20261221-053720 | rag | 47 | 0.681 | 0.426 | -0.255 [-0.426, -0.085] | 0.007 | 0.022 |
| lang-2hop-en-test-20261221-053720 | hyperrag | 47 | 0.681 | 0.468 | -0.213 [-0.383, -0.043] | 0.030 | 0.061 |
| lang-2hop-en-test-20261221-053720 | hybrid | 47 | 0.681 | 0.511 | -0.170 [-0.319, -0.021] | 0.057 | 0.061 |
| lang-2hop-mixed-test-20261221-053752 | rag | 47 | 0.681 | 0.426 | -0.255 [-0.404, -0.106] | 0.004 | 0.018 |
| lang-2hop-mixed-test-20261221-053752 | hyperrag | 47 | 0.681 | 0.404 | -0.277 [-0.426, -0.149] | 0.001 | 0.007 |
| lang-2hop-mixed-test-20261221-053752 | hybrid | 47 | 0.681 | 0.404 | -0.277 [-0.426, -0.149] | 0.001 | 0.007 |

**mrr**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| lang-2hop-en-test-20261221-053720 | rag | 47 | 0.957 | 0.789 | -0.168 [-0.268, -0.074] | 0.001 | 0.003 |
| lang-2hop-en-test-20261221-053720 | hyperrag | 47 | 0.968 | 0.728 | -0.240 [-0.368, -0.117] | 0.001 | 0.002 |
| lang-2hop-en-test-20261221-053720 | hybrid | 47 | 0.962 | 0.790 | -0.171 [-0.281, -0.066] | 0.004 | 0.004 |
| lang-2hop-mixed-test-20261221-053752 | rag | 47 | 0.957 | 0.666 | -0.291 [-0.407, -0.179] | 0.000 | 0.001 |
| lang-2hop-mixed-test-20261221-053752 | hyperrag | 47 | 0.968 | 0.688 | -0.280 [-0.408, -0.160] | 0.000 | 0.001 |
| lang-2hop-mixed-test-20261221-053752 | hybrid | 47 | 0.962 | 0.724 | -0.238 [-0.358, -0.128] | 0.000 | 0.002 |

**Graph seeding: questions in which the gazetteer found at least one query entity**

| Run | share | mean entities |
|---|---|---|
| lang-2hop-ne-test-20261221-050359 | 0.91 | 2.49 |
| lang-2hop-en-test-20261221-053720 | 0.13 | 0.15 |
| lang-2hop-mixed-test-20261221-053752 | 0.57 | 0.98 |

### Hard 3-doc test (75)
Base: `lang-hard75-ne-test-20261221-050420`

**recall@3**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| lang-hard75-en-test-20261221-053735 | rag | 75 | 0.489 | 0.338 | -0.151 [-0.218, -0.089] | 0.000 | 0.001 |
| lang-hard75-en-test-20261221-053735 | hyperrag | 75 | 0.502 | 0.307 | -0.196 [-0.271, -0.120] | 0.000 | 0.001 |
| lang-hard75-en-test-20261221-053735 | hybrid | 75 | 0.529 | 0.329 | -0.200 [-0.267, -0.129] | 0.000 | 0.001 |
| lang-hard75-mixed-test-20261221-053802 | rag | 75 | 0.489 | 0.329 | -0.160 [-0.218, -0.102] | 0.000 | 0.001 |
| lang-hard75-mixed-test-20261221-053802 | hyperrag | 75 | 0.502 | 0.307 | -0.196 [-0.276, -0.116] | 0.000 | 0.001 |
| lang-hard75-mixed-test-20261221-053802 | hybrid | 75 | 0.529 | 0.316 | -0.213 [-0.276, -0.151] | 0.000 | 0.001 |

**recall@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| lang-hard75-en-test-20261221-053735 | rag | 75 | 0.604 | 0.418 | -0.187 [-0.258, -0.116] | 0.000 | 0.001 |
| lang-hard75-en-test-20261221-053735 | hyperrag | 75 | 0.591 | 0.360 | -0.231 [-0.316, -0.147] | 0.000 | 0.001 |
| lang-hard75-en-test-20261221-053735 | hybrid | 75 | 0.653 | 0.404 | -0.249 [-0.333, -0.164] | 0.000 | 0.001 |
| lang-hard75-mixed-test-20261221-053802 | rag | 75 | 0.604 | 0.400 | -0.204 [-0.267, -0.142] | 0.000 | 0.001 |
| lang-hard75-mixed-test-20261221-053802 | hyperrag | 75 | 0.591 | 0.373 | -0.218 [-0.307, -0.133] | 0.000 | 0.001 |
| lang-hard75-mixed-test-20261221-053802 | hybrid | 75 | 0.653 | 0.418 | -0.236 [-0.316, -0.156] | 0.000 | 0.001 |

**all_gold@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| lang-hard75-en-test-20261221-053735 | rag | 75 | 0.253 | 0.093 | -0.160 [-0.253, -0.067] | 0.002 | 0.006 |
| lang-hard75-en-test-20261221-053735 | hyperrag | 75 | 0.213 | 0.093 | -0.120 [-0.213, -0.027] | 0.025 | 0.025 |
| lang-hard75-en-test-20261221-053735 | hybrid | 75 | 0.280 | 0.093 | -0.187 [-0.293, -0.080] | 0.002 | 0.006 |
| lang-hard75-mixed-test-20261221-053802 | rag | 75 | 0.253 | 0.107 | -0.147 [-0.227, -0.067] | 0.001 | 0.005 |
| lang-hard75-mixed-test-20261221-053802 | hyperrag | 75 | 0.213 | 0.080 | -0.133 [-0.227, -0.040] | 0.011 | 0.022 |
| lang-hard75-mixed-test-20261221-053802 | hybrid | 75 | 0.280 | 0.093 | -0.187 [-0.293, -0.080] | 0.001 | 0.005 |

**mrr**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| lang-hard75-en-test-20261221-053735 | rag | 75 | 0.830 | 0.606 | -0.224 [-0.316, -0.134] | 0.000 | 0.001 |
| lang-hard75-en-test-20261221-053735 | hyperrag | 75 | 0.880 | 0.529 | -0.351 [-0.448, -0.257] | 0.000 | 0.001 |
| lang-hard75-en-test-20261221-053735 | hybrid | 75 | 0.853 | 0.595 | -0.258 [-0.349, -0.172] | 0.000 | 0.001 |
| lang-hard75-mixed-test-20261221-053802 | rag | 75 | 0.830 | 0.640 | -0.190 [-0.291, -0.096] | 0.000 | 0.001 |
| lang-hard75-mixed-test-20261221-053802 | hyperrag | 75 | 0.880 | 0.542 | -0.338 [-0.441, -0.240] | 0.000 | 0.001 |
| lang-hard75-mixed-test-20261221-053802 | hybrid | 75 | 0.853 | 0.588 | -0.265 [-0.363, -0.171] | 0.000 | 0.001 |

**Graph seeding: questions in which the gazetteer found at least one query entity**

| Run | share | mean entities |
|---|---|---|
| lang-hard75-ne-test-20261221-050420 | 0.99 | 3.03 |
| lang-hard75-en-test-20261221-053735 | 0.19 | 0.21 |
| lang-hard75-mixed-test-20261221-053802 | 0.76 | 1.32 |


## Full tables, human-approved translations

### Two-hop test
Base: `lang-2hop-ne-test-20261221-050359`

**recall@3**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| lang-2hop-en-checked-test-20261221-055400 | rag | 29 | 0.810 | 0.552 | -0.259 [-0.362, -0.155] | 0.000 | 0.002 |
| lang-2hop-en-checked-test-20261221-055400 | hyperrag | 29 | 0.776 | 0.534 | -0.241 [-0.379, -0.103] | 0.003 | 0.005 |
| lang-2hop-en-checked-test-20261221-055400 | hybrid | 29 | 0.828 | 0.638 | -0.190 [-0.310, -0.052] | 0.018 | 0.018 |
| lang-2hop-mixed-checked-test-20261221-055422 | rag | 37 | 0.784 | 0.446 | -0.338 [-0.446, -0.230] | 0.000 | 0.001 |
| lang-2hop-mixed-checked-test-20261221-055422 | hyperrag | 37 | 0.730 | 0.486 | -0.243 [-0.365, -0.135] | 0.000 | 0.002 |
| lang-2hop-mixed-checked-test-20261221-055422 | hybrid | 37 | 0.797 | 0.527 | -0.270 [-0.392, -0.162] | 0.000 | 0.001 |

**recall@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| lang-2hop-en-checked-test-20261221-055400 | rag | 29 | 0.828 | 0.672 | -0.155 [-0.259, -0.052] | 0.021 | 0.064 |
| lang-2hop-en-checked-test-20261221-055400 | hyperrag | 29 | 0.845 | 0.655 | -0.190 [-0.345, -0.052] | 0.032 | 0.065 |
| lang-2hop-en-checked-test-20261221-055400 | hybrid | 29 | 0.845 | 0.741 | -0.103 [-0.207, 0.000] | 0.107 | 0.107 |
| lang-2hop-mixed-checked-test-20261221-055422 | rag | 37 | 0.811 | 0.622 | -0.189 [-0.297, -0.081] | 0.003 | 0.014 |
| lang-2hop-mixed-checked-test-20261221-055422 | hyperrag | 37 | 0.811 | 0.541 | -0.270 [-0.392, -0.149] | 0.000 | 0.002 |
| lang-2hop-mixed-checked-test-20261221-055422 | hybrid | 37 | 0.811 | 0.581 | -0.230 [-0.338, -0.122] | 0.000 | 0.002 |

**all_gold@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| lang-2hop-en-checked-test-20261221-055400 | rag | 29 | 0.655 | 0.379 | -0.276 [-0.483, -0.069] | 0.038 | 0.115 |
| lang-2hop-en-checked-test-20261221-055400 | hyperrag | 29 | 0.690 | 0.483 | -0.207 [-0.414, 0.000] | 0.143 | 0.287 |
| lang-2hop-en-checked-test-20261221-055400 | hybrid | 29 | 0.690 | 0.517 | -0.172 [-0.379, 0.034] | 0.178 | 0.287 |
| lang-2hop-mixed-checked-test-20261221-055422 | rag | 37 | 0.622 | 0.378 | -0.243 [-0.405, -0.081] | 0.013 | 0.060 |
| lang-2hop-mixed-checked-test-20261221-055422 | hyperrag | 37 | 0.649 | 0.378 | -0.270 [-0.432, -0.108] | 0.007 | 0.040 |
| lang-2hop-mixed-checked-test-20261221-055422 | hybrid | 37 | 0.622 | 0.378 | -0.243 [-0.405, -0.081] | 0.012 | 0.060 |

**mrr**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| lang-2hop-en-checked-test-20261221-055400 | rag | 29 | 0.948 | 0.772 | -0.176 [-0.297, -0.074] | 0.007 | 0.009 |
| lang-2hop-en-checked-test-20261221-055400 | hyperrag | 29 | 0.983 | 0.714 | -0.269 [-0.424, -0.121] | 0.003 | 0.009 |
| lang-2hop-en-checked-test-20261221-055400 | hybrid | 29 | 0.983 | 0.774 | -0.209 [-0.332, -0.097] | 0.003 | 0.009 |
| lang-2hop-mixed-checked-test-20261221-055422 | rag | 37 | 0.959 | 0.636 | -0.323 [-0.460, -0.193] | 0.000 | 0.001 |
| lang-2hop-mixed-checked-test-20261221-055422 | hyperrag | 37 | 0.973 | 0.676 | -0.297 [-0.446, -0.162] | 0.000 | 0.001 |
| lang-2hop-mixed-checked-test-20261221-055422 | hybrid | 37 | 0.965 | 0.713 | -0.252 [-0.395, -0.122] | 0.001 | 0.004 |

**Graph seeding: questions in which the gazetteer found at least one query entity (the base run restricted to the same questions)**

| Run | n | share | base share | mean entities | base mean |
|---|---|---|---|---|---|
| lang-2hop-en-checked-test-20261221-055400 | 29 | 0.10 | 0.90 | 0.10 | 2.41 |
| lang-2hop-mixed-checked-test-20261221-055422 | 37 | 0.62 | 0.89 | 1.03 | 2.35 |


### Hard 3-doc test
Base: `lang-hard75-ne-test-20261221-050420`

**recall@3**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| lang-hard75-en-checked-test-20261221-055411 | rag | 44 | 0.500 | 0.318 | -0.182 [-0.265, -0.098] | 0.000 | 0.001 |
| lang-hard75-en-checked-test-20261221-055411 | hyperrag | 44 | 0.538 | 0.295 | -0.242 [-0.341, -0.152] | 0.000 | 0.001 |
| lang-hard75-en-checked-test-20261221-055411 | hybrid | 44 | 0.561 | 0.311 | -0.250 [-0.341, -0.159] | 0.000 | 0.001 |
| lang-hard75-mixed-checked-test-20261221-055431 | rag | 55 | 0.473 | 0.370 | -0.103 [-0.170, -0.036] | 0.006 | 0.012 |
| lang-hard75-mixed-checked-test-20261221-055431 | hyperrag | 55 | 0.503 | 0.370 | -0.133 [-0.224, -0.042] | 0.010 | 0.012 |
| lang-hard75-mixed-checked-test-20261221-055431 | hybrid | 55 | 0.539 | 0.382 | -0.158 [-0.224, -0.091] | 0.000 | 0.001 |

**recall@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| lang-hard75-en-checked-test-20261221-055411 | rag | 44 | 0.629 | 0.424 | -0.205 [-0.303, -0.114] | 0.001 | 0.001 |
| lang-hard75-en-checked-test-20261221-055411 | hyperrag | 44 | 0.629 | 0.341 | -0.288 [-0.402, -0.182] | 0.000 | 0.001 |
| lang-hard75-en-checked-test-20261221-055411 | hybrid | 44 | 0.697 | 0.394 | -0.303 [-0.409, -0.197] | 0.000 | 0.001 |
| lang-hard75-mixed-checked-test-20261221-055431 | rag | 55 | 0.612 | 0.436 | -0.176 [-0.248, -0.103] | 0.000 | 0.001 |
| lang-hard75-mixed-checked-test-20261221-055431 | hyperrag | 55 | 0.582 | 0.442 | -0.139 [-0.230, -0.048] | 0.005 | 0.005 |
| lang-hard75-mixed-checked-test-20261221-055431 | hybrid | 55 | 0.661 | 0.473 | -0.188 [-0.273, -0.103] | 0.000 | 0.001 |

**all_gold@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| lang-hard75-en-checked-test-20261221-055411 | rag | 44 | 0.295 | 0.091 | -0.205 [-0.341, -0.091] | 0.004 | 0.017 |
| lang-hard75-en-checked-test-20261221-055411 | hyperrag | 44 | 0.295 | 0.068 | -0.227 [-0.364, -0.114] | 0.002 | 0.011 |
| lang-hard75-en-checked-test-20261221-055411 | hybrid | 44 | 0.341 | 0.091 | -0.250 [-0.409, -0.114] | 0.004 | 0.017 |
| lang-hard75-mixed-checked-test-20261221-055431 | rag | 55 | 0.291 | 0.109 | -0.182 [-0.291, -0.091] | 0.002 | 0.011 |
| lang-hard75-mixed-checked-test-20261221-055431 | hyperrag | 55 | 0.200 | 0.091 | -0.109 [-0.218, 0.000] | 0.107 | 0.107 |
| lang-hard75-mixed-checked-test-20261221-055431 | hybrid | 55 | 0.291 | 0.109 | -0.182 [-0.309, -0.055] | 0.014 | 0.028 |

**mrr**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| lang-hard75-en-checked-test-20261221-055411 | rag | 44 | 0.812 | 0.589 | -0.223 [-0.345, -0.105] | 0.000 | 0.001 |
| lang-hard75-en-checked-test-20261221-055411 | hyperrag | 44 | 0.898 | 0.491 | -0.407 [-0.534, -0.282] | 0.000 | 0.001 |
| lang-hard75-en-checked-test-20261221-055411 | hybrid | 44 | 0.867 | 0.567 | -0.300 [-0.418, -0.188] | 0.000 | 0.001 |
| lang-hard75-mixed-checked-test-20261221-055431 | rag | 55 | 0.829 | 0.704 | -0.125 [-0.235, -0.021] | 0.030 | 0.030 |
| lang-hard75-mixed-checked-test-20261221-055431 | hyperrag | 55 | 0.877 | 0.626 | -0.252 [-0.362, -0.147] | 0.000 | 0.001 |
| lang-hard75-mixed-checked-test-20261221-055431 | hybrid | 55 | 0.839 | 0.675 | -0.165 [-0.265, -0.072] | 0.002 | 0.003 |

**Graph seeding: questions in which the gazetteer found at least one query entity (the base run restricted to the same questions)**

| Run | n | share | base share | mean entities | base mean |
|---|---|---|---|---|---|
| lang-hard75-en-checked-test-20261221-055411 | 44 | 0.18 | 0.98 | 0.18 | 3.20 |
| lang-hard75-mixed-checked-test-20261221-055431 | 55 | 0.82 | 1.00 | 1.44 | 3.07 |

---

# Refusal rule for the LLM judge (re-scoring, no new LLM calls)

- Problem: the llama3.1 judge marked 14 refusals ("मलाई थाहा छैन") to answerable questions as correct.
- Rule (now in `evaluation.judge`, used for every system): a refusal to an answerable question is scored
  judge_correct = 0; the judge's own score is kept as `judge_correct_raw`. The automatic `answer_correct`
  already treated refusals as wrong, so it is unchanged.
- Applied to a copy of the judged run: `gen-ver75-ent-judged-llama3.1-refusalrule` (the original folder is
  unchanged). Re-scored as wrong: RAG 4, HyperRAG 7, Hybrid 3 answers.

| System | judge_correct before | judge_correct with refusal rule | automatic answer_correct |
|---|---|---|---|
| RAG (rerank) | 0.453 | 0.400 | 0.253 |
| HyperRAG | 0.453 | 0.360 | 0.227 |
| Hybrid | 0.440 | 0.400 | 0.253 |

- Agreement of judge_correct with answer_correct rises from 77.8% to 84.0%.
- Still no difference vs RAG (paired sign-flip permutation, Holm over two comparisons: p_Holm = 1.00 for both).
- The judge remains lenient on wrong answers that are not refusals (see above), so the range for true accuracy
  becomes about 0.23-0.40; a human check of about 30 answers is still needed before quoting judge numbers.

---

# Power analysis: how many questions the comparisons would need (no new runs)

- Tool: `python -m evaluation.power_analysis RUN ...` (normal approximation for a paired two-sided test at
  alpha 0.05 / 2 comparisons, 80% power; the observed difference is used as the effect size). It reads the saved
  runs only. "detectable diff now" is the smallest difference the current sample would detect with 80% power.
- Sanity check: single-hop test HyperRAG vs RAG MRR (-0.040, reported as significant) has power 0.91 here.
- Reading: on the 75 hard questions the observed differences (0.01-0.05) are far below what 75 questions can
  detect (about 0.10-0.17). Detecting the observed Hybrid vs RAG recall@5 gain (+0.049) would need about 295
  questions, and the HyperRAG vs RAG MRR gain (+0.050) about 356. So "no significant difference" on the hard set
  means "no large difference (>= ~0.1)", not "no difference". State this in the limitations.

Run `hardv2ver75-ent-test-test-20261219-230714`

| Metric | Comparison | n | diff | SD of diff | power now | n for target power | detectable diff now |
|---|---|---|---|---|---|---|---|
| recall@5 | hyperrag vs rag | 75 | -0.013 | 0.322 | 0.03 | 5530 | 0.114 |
| recall@5 | hybrid vs rag | 75 | +0.049 | 0.272 | 0.25 | 295 | 0.097 |
| all_gold@5 | hyperrag vs rag | 75 | -0.040 | 0.478 | 0.07 | 1356 | 0.170 |
| all_gold@5 | hybrid vs rag | 75 | +0.027 | 0.402 | 0.05 | 2158 | 0.143 |
| mrr | hyperrag vs rag | 75 | +0.050 | 0.306 | 0.20 | 356 | 0.109 |
| mrr | hybrid vs rag | 75 | +0.023 | 0.333 | 0.05 | 1939 | 0.119 |

Run `tuned-bge-m3-mh-test-test-20261218-235551`

| Metric | Comparison | n | diff | SD of diff | power now | n for target power | detectable diff now |
|---|---|---|---|---|---|---|---|
| recall@5 | hyperrag vs rag | 47 | -0.011 | 0.285 | 0.03 | 6838 | 0.128 |
| recall@5 | hybrid vs rag | 47 | +0.000 | 0.209 | 0.02 | never (diff = 0) | 0.094 |
| all_gold@5 | hyperrag vs rag | 47 | +0.000 | 0.552 | 0.02 | never (diff = 0) | 0.248 |
| all_gold@5 | hybrid vs rag | 47 | +0.000 | 0.417 | 0.02 | never (diff = 0) | 0.188 |
| mrr | hyperrag vs rag | 47 | +0.011 | 0.221 | 0.03 | 4099 | 0.099 |
| mrr | hybrid vs rag | 47 | +0.004 | 0.189 | 0.03 | 18705 | 0.085 |

Run `tuned-bge-m3-sh-test-test-20261218-235603`

| Metric | Comparison | n | diff | SD of diff | power now | n for target power | detectable diff now |
|---|---|---|---|---|---|---|---|
| recall@5 | hyperrag vs rag | 200 | +0.000 | 0.100 | 0.02 | never (diff = 0) | 0.022 |
| recall@5 | hybrid vs rag | 200 | +0.000 | 0.000 | 0.00 | never (diff = 0) | 0.000 |
| all_gold@5 | hyperrag vs rag | 200 | +0.000 | 0.100 | 0.02 | never (diff = 0) | 0.022 |
| all_gold@5 | hybrid vs rag | 200 | +0.000 | 0.000 | 0.00 | never (diff = 0) | 0.000 |
| mrr | hyperrag vs rag | 200 | -0.040 | 0.157 | 0.91 | 151 | 0.034 |
| mrr | hybrid vs rag | 200 | -0.024 | 0.123 | 0.68 | 257 | 0.027 |


---

# Lexical reranker for the graph systems (chosen on dev, tested once)

- Why: RAG's dev-tuned setting already used the lexical reranker (cosine mixed with the share of query words
  found, weight 0.3), but HyperRAG and Hybrid had no reranker option, so the comparison favoured RAG.
- Option (`rerank` in a system config; default "none", so old runs are unchanged): the graph system retrieves
  twice its pool (HyperRAG: 2x seeds, 2x expansions, 2x passages; Hybrid: fuses 2k passages), reranks with the
  same word-overlap share and weight, and keeps its budget of 5. Two ways to turn the graph/fusion scores into the
  0..1 prior: `lexical` (min-max of the retriever's scores) and `lexical-pos` (position in the retriever's list).
- Dev choice (frozen settings otherwise; same objective as tune_dev: mean of two-hop and single-hop dev recall@3;
  `rerank-dev-bge-m3-all/systems.json`, runs `rerankdev-all-mh-dev-20261229-021304`, `rerankdev-all-sh-dev-20261229-021346`):

| System | none | lexical | lexical-pos | chosen |
|---|---|---|---|---|
| HyperRAG | 0.897 | 0.687 | 0.896 | none |
| Hybrid | 0.902 | 0.914 | 0.905 | lexical |

  (HyperRAG with min-max scores collapses: its expansion edges carry higher raw scores than its seeds, so the
  min-max prior undoes the seed-first order. Exploratory dev folders `rerankdev-mh/sh-*`, `rerankdev2-*` were the
  first tries of the same two variants; the numbers are identical to the table.)
- The frozen systems reproduce the earlier dev numbers exactly (RAG / HyperRAG / Hybrid two-hop dev R@3 0.824),
  so the code change does not alter the old configurations.
- Test, once (`rerank-final-bge-m3/systems.json`: RAG and HyperRAG unchanged, Hybrid + lexical reranker):

| Set (n) | Hybrid before -> with reranker: R@3 / R@5 / all-gold@5 / MRR |
|---|---|
| Single-hop test (200) | 0.980 / 0.990 / 0.990 / 0.957 -> 0.985 / 0.995 / 0.995 / 0.984 |
| Two-hop test (47) | 0.819 / 0.840 / 0.681 / 0.962 -> 0.851 / 0.883 / 0.766 / 0.930 |
| Hard 3-doc test (75) | 0.529 / 0.653 / 0.280 / 0.853 -> 0.551 / 0.653 / 0.240 / 0.870 |

- Paired with the old Hybrid (compare_runs, Holm per metric): only single-hop MRR changes significantly
  (+0.027, p_Holm 0.004). Two-hop gains (+0.03 R@3, +0.04 R@5, +0.09 all-gold@5) and the hard-set changes are
  not significant.
- Hybrid vs RAG with the reranker: the earlier single-hop MRR deficit disappears (0.984 vs 0.981, p_Holm 0.56);
  two-hop and hard differences vs RAG remain not significant (smallest p_Holm 0.07, hard R@3 +0.062). Runs
  `rerankfinal-sh-test-20261229-021537`, `rerankfinal-mh-test-20261229-021659`, `rerankfinal-hard75-test-20261229-021725`.
- Reading: giving the graph systems the same reranking option as RAG removes Hybrid's single-hop ranking weakness;
  it does not make any system significantly better than RAG on multi-hop questions. HyperRAG does not gain from it.

---

# Cross-lingual entity linking for English and code-mixed questions (chosen on dev, tested once)

- Why: the graph is seeded by a Nepali gazetteer, so an English question ("...Rabi Lamichhane...") found almost no
  query entities and HyperRAG/Hybrid lost their graph signal; RAG was unaffected because bge-m3 is multilingual.
- Option (`xling` in a system config; default off, so old runs are unchanged):
  - `alias`: English document titles (`title_en` in the corpus) become aliases of their Nepali graph node (2,308 on
    the bge-m3 graph); Latin-script spans of the question are matched greedily, longest first (up to 5 tokens,
    first token capitalised; Nepali case endings such as "Chinaको" are split off).
  - `alias+embed`: leftover capitalised spans are also embedded and linked to the nearest node label when the
    cosine is at least a threshold.
- Entity check (`evaluation/xling_check.py`): reference = entities the normal matcher finds in the original Nepali
  question; scored on the translated question. Dev (54 two-hop dev questions, machine-translated with gemma3:12b,
  unverified, used only for choosing):

| Dev set | Linking | seeded | precision | recall | F1 |
|---|---|---|---|---|---|
| English | off | 0.19 | 0.10 | 0.01 | 0.01 |
| English | alias | 0.76 | 0.66 | 0.27 | 0.39 |
| English | alias+embed 0.85 | 0.78 | 0.66 | 0.28 | 0.39 |
| Mixed | off | 0.56 | 0.91 | 0.36 | 0.51 |
| Mixed | alias | 0.70 | 0.89 | 0.54 | 0.67 |
| Mixed | alias+embed 0.85 | 0.70 | 0.89 | 0.55 | 0.68 |

  (thresholds 0.6-0.85 tried; lower thresholds raise seeding but lower precision, F1 flat; 0.85 taken forward.)
- Retrieval on the same dev translations (`xling-dev-bge-m3/systems.json`; runs `xlingdev-en-*`, `xlingdev-mixed-*`):
  alias and alias+embed 0.85 gave identical results, so the simpler `alias` was chosen. Dev R@3 English:
  HyperRAG 0.537 -> 0.583, Hybrid 0.593 -> 0.639; mixed: HyperRAG 0.491 -> 0.565, Hybrid 0.574 -> 0.630 (RAG 0.556 / 0.602).
- Test, once (`xling-final-bge-m3/systems.json`: frozen settings + `xling: alias` on HyperRAG and Hybrid; RAG
  unchanged), on the checked translations used before; base = the earlier `lang-*-checked` runs:

| Set (n) | RAG R@5 / AG@5 / MRR | HyperRAG before -> after | Hybrid before -> after |
|---|---|---|---|
| Two-hop English (29) | 0.672 / 0.379 / 0.772 | 0.655 / 0.483 / 0.714 -> 0.707 / 0.517 / 0.845 | 0.741 / 0.517 / 0.774 -> 0.776 / 0.586 / 0.803 |
| Two-hop mixed (37) | 0.622 / 0.378 / 0.636 | 0.540 / 0.378 / 0.676 -> 0.622 / 0.486 / 0.716 | 0.581 / 0.378 / 0.713 -> 0.622 / 0.460 / 0.752 |
| Hard English (44) | 0.424 / 0.091 / 0.589 | 0.341 / 0.068 / 0.490 -> 0.462 / 0.159 / 0.608 | 0.394 / 0.091 / 0.567 -> 0.470 / 0.136 / 0.611 |
| Hard mixed (55) | 0.436 / 0.109 / 0.704 | 0.442 / 0.091 / 0.626 -> 0.473 / 0.145 / 0.673 | 0.473 / 0.109 / 0.675 -> 0.521 / 0.145 / 0.698 |

- Entity check on the test translations (all 47 / 75 questions, including unchecked ones): English seeded 0.13 ->
  0.57 (two-hop) and 0.19 -> 0.85 (hard); mixed 0.57 -> 0.79 and 0.76 -> 0.93; precision 0.65-0.92.
- Paired against the old runs (compare_runs, Holm per metric): every change is upward, but only two are
  significant: hard English HyperRAG R@5 +0.121 (p_Holm 0.010) and hard English Hybrid R@3 +0.083 (p_Holm 0.028).
- Against RAG after the change, no difference is significant on any of the four sets (smallest p_Holm 0.08,
  two-hop mixed Hybrid MRR +0.116).
- Reading: the earlier English/mixed weakness of the graph systems was mostly a linking failure, not a property of
  the graph. With English titles as aliases the graph systems recover and sit at or above RAG, but the sets are
  small (29-55 questions), so this is evidence of a fix, not of an advantage over RAG. Recall of entities stays
  low (about 0.3 for English) because only document titles are aliased; relation words and non-title entities
  are still Nepali-only. Runs `xlingfinal-{2hop,hard75}-{en,mixed}-test-20261229-0221*/0222*`.

---

# Reproducibility: everything rerun from scratch

- `python -m evaluation.reproduce --run` rebuilt both indexes in a new store (`data/eval_store_repro`; the original
  `data/eval_store` is never touched) and reran 22 retrieval experiments with the frozen system files (main
  Nepali tests for both indexes, English/mixed checked sets, ablation, budget 10, reranker and cross-lingual
  tests) plus the power analysis. All 25 steps exited 0; time about 30 minutes on the PC (log
  `repro-20261229-022605.log`). `python -m evaluation.repro_check` compares each repro run with the original folder.
- The rebuilt entity index has the same index_version (4c19be7031ee) and the same 2,445 chunks. The LLM fact
  index reuses the saved extraction cache (2,445 entries), so no LLM call is repeated.
- 20 of 22 runs match the original numbers exactly (every metric, every system). Two differ by one question:
  - ablation two-hop dev, RAG: R@5 0.880 -> 0.870 (question mh-draft-042, the 5th passage changes; its cosine
    was 0.3352 vs 0.3309 for the replacement);
  - cross-lingual two-hop English test, Hybrid: R@3 0.655 -> 0.638 (mh-draft-066, two passages with RRF scores
    0.0161 vs 0.0304 swap places at ranks 3/4).
- Cause: re-embedding the corpus does not give bit-identical vectors. No vector of the 2,445 is bit-identical,
  but all agree to cosine >= 0.99986 (max absolute difference 0.0019). Ollama has been updated since the first
  build (now 0.40.26) and GPU embedding is not bit-exact; I cannot separate the two. Near-ties at the edge of
  the top-k then flip in about one question per 50-100.
- Consequence for the thesis: the published numbers are reproduced exactly from the saved store and to within
  one question from a full rebuild; no conclusion changes (none of the changed metrics was part of a
  significant result). The saved store should be archived with the thesis for exact reproduction.

---

# Final improved systems: reranker + cross-lingual linking together (dev check, tested once)

- Dev check (`combo-dev-bge-m3/systems.json`, runs `combodev-{mh,sh,en,mixed}-dev-*`): Hybrid with both options was
  equal to the best single option on Nepali dev (two-hop R@3 0.852, single-hop 0.975, the same as reranker only)
  and best on the English/mixed dev translations (mixed R@3 0.639 vs 0.630 linking only, 0.583 reranker only).
  So the final configuration is `combo-final-bge-m3/systems.json`: RAG frozen; HyperRAG + linking; Hybrid +
  linking + lexical reranker.
- Test, once (R@3 / R@5 / all-gold@5 / MRR):

| Set (n) | RAG | HyperRAG | Hybrid |
|---|---|---|---|
| Single-hop (200) | 0.985 / 0.990 / 0.990 / 0.981 | 0.980 / 0.990 / 0.990 / 0.941 | 0.985 / 0.995 / 0.995 / 0.984 |
| Two-hop (47) | 0.808 / 0.840 / 0.681 / 0.957 | 0.755 / 0.830 / 0.681 / 0.968 | 0.851 / 0.883 / 0.766 / 0.930 |
| Hard 3-doc (75) | 0.489 / 0.604 / 0.253 / 0.830 | 0.502 / 0.591 / 0.213 / 0.880 | 0.551 / 0.653 / 0.240 / 0.870 |
| Two-hop English (29) | 0.552 / 0.672 / 0.379 / 0.772 | 0.638 / 0.707 / 0.517 / 0.845 | 0.655 / 0.776 / 0.586 / 0.803 |
| Two-hop mixed (37) | 0.446 / 0.622 / 0.378 / 0.636 | 0.554 / 0.622 / 0.486 / 0.716 | 0.581 / 0.622 / 0.486 / 0.689 |
| Hard English (44) | 0.318 / 0.424 / 0.091 / 0.589 | 0.371 / 0.462 / 0.159 / 0.608 | 0.394 / 0.462 / 0.136 / 0.611 |
| Hard mixed (55) | 0.370 / 0.436 / 0.109 / 0.704 | 0.412 / 0.473 / 0.145 / 0.673 | 0.418 / 0.515 / 0.145 / 0.702 |

- Within-run tests against RAG (paired, Holm over the two comparisons per metric):
  - Hybrid beats RAG on two-hop mixed: R@3 +0.135 (p_Holm 0.023), all-gold@3 +0.189 (p_Holm 0.044).
  - HyperRAG stays below RAG on single-hop MRR (-0.040, p_Holm 0.001), as before.
  - Nothing else is significant.
- Caution: Holm here corrects within one run only, not across the 7 test sets. With a further Bonferroni factor
  of 7 the two-hop mixed result would not survive (0.023 x 7 = 0.16). Report it as a consistent direction,
  not as a confirmed win.
- Hybrid is at or above RAG on R@3 and R@5 on all 7 sets, and HyperRAG is at or above RAG on 5 of 7.
- Reading: the final improved Hybrid is the best or joint-best retriever on every set, with no single-hop cost.
  Its advantage over RAG is consistent but mostly within what the small test sets can resolve.
- Chatbot: the chat modes (`CHAT_MODES` in `backend/services/hybrid_retrieval.py`) now use this final
  configuration (HyperRAG + linking; Hybrid + linking + reranker; RAG unchanged). The English title aliases are
  read from the chatbot store's own chunk metadata (2,308 aliases). Experiment defaults are unchanged.
  Smoke check with a throwaway database (not a measurement): "What is the capital of Gandaki Province?"
  HyperRAG and Hybrid retrieved the Gandaki Province article and answered Pokhara; RAG did not retrieve it.

## Retrying failed LLM extraction (fact index), a null result

- Problem: in the LLM fact index (`bge-m3-llm-norm-cooc`), 220 of 2,445 chunks gave no usable fact, so they kept
  co-occurrence edges only. Of these, 191 had no entity that matched the gazetteer, 20 returned invalid JSON, 7 returned
  no facts, and 2 had evidence that was not found in the chunk.
- Change: `--llm-retry-fallback` (prompt `retry-v1`) asks the same model (gemma3:12b) a second time, only for those
  chunks, with a stricter prompt: copy names exactly as written in the evidence, in Devanagari, no English and no
  pronouns. The retry has its own cache key, so the first-pass cache and every older index are unchanged.
- Index `bge-m3-llm-norm-cooc-retry` (version f732c376f07c), built in `data/eval_store_repro` next to the rebuilt
  base fact index (453b005dea53), so both use the same embeddings.
  - Retry calls 213, recovered 175. Fallback chunks fell from 220 to 45.
  - Fact edges rose from 9,448 to 10,083 (+635), and hyperedges from 19,197 to 19,832. Nodes stayed at 2,386.
  - The retries took about 6.7 h on the CPU (gemma3:12b had no GPU memory on this PC).
- Systems: the frozen fact-index systems (`tune-bge-m3-llm-norm-cooc-20261218-235520`), unchanged; only the index
  differs (`retry-bge-m3-llm-norm-cooc/systems.json`).
- Dev (two-hop 54, single-hop 200): every metric for all three systems is identical to the base index. The retrieved
  passages changed for 4 two-hop and 11–13 single-hop questions, but none of the scores changed.
- Test, once, against the rebuilt base runs `repro-bge-m3-llm-norm-cooc-*-test` (paired bootstrap and permutation, Holm):
  - Single-hop and two-hop: identical, except HyperRAG single-hop MRR 0.942 → 0.945 (n.s.).
  - Hard 3-doc: HyperRAG R@5 0.618 → 0.613 and MRR 0.876 → 0.872 (both n.s.); RAG and Hybrid identical.
  - Nothing is significant (all p_Holm = 1.000). Full tables: `retry-bge-m3-llm-norm-cooc/compare_test.md`.
- Reading: recovering facts for the failed chunks makes the graph denser but does not change retrieval. Those chunks
  were already reachable through co-occurrence edges and the vector side, so extraction failures are not what limits
  HyperRAG here. The base fact index stays the reported one; this is a recorded null result.

## Fine-tuning bge-m3 on public data, a negative result (stopped at dev)

- Goal: check whether fine-tuning the embedding model on public Nepali data helps all three systems. The thesis corpus
  and the evaluation questions were not used for training.
- Data (`finetune/results/pairs_stats.json`): 6,991 QA pairs (Aya Nepali 3,855, Apache-2.0; iwasbinod Nepali QA 3,136,
  MIT) and 11,496 OPUS-100 en–ne parallel pairs (licence not stated on its card). 297 pairs were removed because they
  overlapped an evaluation question or the corpus (2,891 evaluation questions protected). Split: 17,563 train / 924 val.
- Training (`finetune/results/training_info.json`): MultipleNegativesRankingLoss, 1 epoch, lr 1e-5, batch 16,
  max_seq 256, fp16, 8-bit AdamW, gradient checkpointing, seed 42. One RTX 2080 Ti, 474 s, peak 6.3 GB.
- On the held-out training pairs the model improved: MRR@10 0.871 → 0.930, accuracy@1 0.818 → 0.890.
- Dev check on this project's data, both models through the same sentence-transformers path, same chunks, gazetteer graph
  and frozen systems (`tune-bge-m3-20261218-235238`); paired tests with Holm (`finetune/results/dev_compare.md`):

| Dev set | System | R@3 base → FT | MRR base → FT |
|---|---|---|---|
| Two-hop (54) | RAG | 0.824 → 0.741 (p_Holm 0.044) | 0.991 → 0.937 (n.s.) |
| Two-hop (54) | HyperRAG | 0.824 → 0.750 (n.s.) | 0.991 → 0.948 (n.s.) |
| Two-hop (54) | Hybrid | 0.824 → 0.713 (p_Holm 0.001) | 0.972 → 0.923 (n.s.) |
| Single-hop (200) | RAG | 0.990 → 0.865 (p_Holm < 0.001) | 0.976 → 0.816 (p_Holm < 0.001) |
| Single-hop (200) | HyperRAG | 0.970 → 0.785 (p_Holm < 0.001) | 0.924 → 0.699 (p_Holm < 0.001) |
| Single-hop (200) | Hybrid | 0.980 → 0.795 (p_Holm < 0.001) | 0.926 → 0.646 (p_Holm < 0.001) |

- Every system got worse on every dev metric. Because the model failed on dev, it was not run on the test sets: the test
  sets stay untouched, and the original bge-m3 remains the embedding model for all reported results.
- Reading: the model learned the public pairs (short QA answers and translated sentences) but lost some of the general
  retrieval ability that the corpus' longer encyclopedia passages need. Possible causes, not tested here: the domain
  and length mismatch (training passages capped at 256 tokens), and the 60% share of translation pairs, which reward
  matching a sentence to its translation rather than a question to its passage. In-domain pairs would likely be needed,
  but building them from the corpus would risk overlap with the evaluation set.

### Second, gentler attempt: QA pairs only, lower learning rate (also negative)

- Same leakage-filtered data without the OPUS translation pairs: 6,633 train / 358 val QA pairs (Aya + iwasbinod).
  lr 5e-6 (half), 1 epoch, all other settings unchanged (`finetune/run_qa.sh`, `finetune/results/training_info_qa.json`).
  One RTX 2080 Ti, 214 s.
- Held-out QA pairs: MRR@10 0.922 → 0.940.
- Dev, same frozen systems and pipeline (`finetune/results/dev_compare_qa.md`):

| Dev set | System | R@3 base → FT-QA | MRR base → FT-QA |
|---|---|---|---|
| Two-hop (54) | RAG | 0.824 → 0.796 (n.s.) | 0.991 → 0.963 (n.s.) |
| Two-hop (54) | HyperRAG | 0.824 → 0.778 (n.s.) | 0.991 → 0.981 (n.s.) |
| Two-hop (54) | Hybrid | 0.824 → 0.796 (n.s.) | 0.972 → 0.944 (n.s.) |
| Single-hop (200) | RAG | 0.990 → 0.965 (n.s.) | 0.976 → 0.926 (p_Holm < 0.001) |
| Single-hop (200) | HyperRAG | 0.970 → 0.890 (p_Holm < 0.001) | 0.924 → 0.809 (p_Holm < 0.001) |
| Single-hop (200) | Hybrid | 0.980 → 0.890 (p_Holm < 0.001) | 0.926 → 0.774 (p_Holm < 0.001) |

- The harm is about half that of the first attempt, and the two-hop drops are no longer significant, but no system
  improved on any dev metric. Because it is still below the original model on dev, it was not run on the test sets.
- Conclusion for fine-tuning: with public Nepali data, both attempts made the embedding model worse for this
  corpus. Removing the translation pairs and lowering the learning rate reduced the harm but did not remove it.
  The original bge-m3 stays the reported model. These two runs are the only fine-tuning configurations tried.

## Answer quality of the final systems (hard 3-doc test, 75 questions, school GPU)

- Question: does the better retrieval of the final systems (`combo-final-bge-m3`: HyperRAG + English linking,
  Hybrid + linking + lexical reranker, RAG unchanged) also give better answers? Both the OLD frozen systems
  (`tune-bge-m3-20261218-235238`) and the FINAL systems were run once, in one identical setup, so old → final is a
  clean before/after. Run folders, logs and scripts: `evaluation/results/gpugen/`.
- Setup (`gpugen/run_gen.sh`, `gpugen/run.log`): one RTX 2080 Ti (GPU 0) on the school server. Generator gemma3:12b,
  temperature 0, seed 42, prompt answer-ne-v1. Judge llama3.1:latest, then the refusal rule. Model files are
  byte-identical to the PC's (manifest sha256: gemma3:12b f4031aab637d…, llama3.1 46e0c10c039e…, bge-m3 same weights).
- Two departures from the PC setup, both forced by the server:
  - Ollama 0.17.5 instead of 0.40.26: 0.40.26 needs NVIDIA driver 550 or newer for CUDA, and the server has 535.
    It fell back to Vulkan and the first embedding call hung (two attempts, `run-attempt*` logs on the server).
  - Embeddings on the CPU: bge-m3 on this GPU returned NaN for some inputs, so the index and the query embeddings
    used an alias of the same weights with `num_gpu 0` (`gpugen/Modelfile.bge-m3-cpu`). The rebuilt index has
    version 110bf60b63b8 (PC 4c19be7031ee); its retrieval scores on this test are identical to the PC runs.
- Old → final, same system, paired bootstrap and permutation, Holm over the three systems (`gpugen/answer_compare_old_final.md`):

| System | answer_correct | token_f1 | judge_correct | judge_faithful | judge_relevant |
|---|---|---|---|---|---|
| RAG (unchanged) | 0.253 → 0.253 | 0.338 → 0.338 | 0.373 → 0.373 | 0.573 → 0.573 | 0.920 → 0.920 |
| HyperRAG | 0.213 → 0.213 | 0.287 → 0.283 | 0.360 → 0.360 | 0.627 → 0.627 | 0.880 → 0.880 |
| Hybrid | 0.240 → 0.280 | 0.299 → 0.346 | 0.440 → 0.427 | 0.693 → 0.653 | 0.893 → 0.947 |

  - No old → final difference is significant (all p_Holm ≥ 0.58).
  - RAG gave identical answers in both runs, a useful check that generation is deterministic in this setup.
  - Final HyperRAG retrieves the same passages as before on these Nepali questions (the English linking matters only
    for English/mixed questions), so its answers barely change.
  - Final Hybrid: R@3 0.529 → 0.551. Automatic answer metrics rose (answer_correct +0.040, token_f1 +0.047, refusals
    22 → 18), but the judge's correctness and faithfulness moved slightly the other way. The answer-level effect is
    within noise.
- Inside the final run, against RAG (Holm over the two comparisons): Hybrid answer_correct 0.280 vs 0.253, judge_correct
  0.427 vs 0.373, judge_faithful 0.653 vs 0.573; HyperRAG answer_correct 0.213, judge_correct 0.360. Nothing is
  significant (all p_Holm ≥ 0.53).
- Same old systems, PC (CPU, Ollama 0.40.26) vs GPU (Ollama 0.17.5) (`gpugen/answer_compare_pc_vs_gpu_old.md`): no
  significant difference (all p_Holm ≥ 0.19). judge_correct 0.400/0.360/0.400 on the PC and 0.373/0.360/0.440 here,
  so the setup change moves single systems by up to about 0.04–0.07. Differences of that size between systems should
  not be read as real.
- Reading: on the hard 3-doc questions, about a quarter of answers contain the gold answer whatever the system, and the
  retrieval gains of the final Hybrid do not carry over to a measurable gain in answers with 75 questions. The
  bottleneck is the generator's ability to combine three documents, not only retrieval. Consistent with the power
  analysis (detectable difference about 0.10–0.17 at n = 75), this test cannot separate the systems on answer quality.

### Answer quality of the final systems on the single-hop and two-hop tests

- Same school-GPU setup as above (`gpugen/run_gen2.sh`, `gpugen/run2.log`): final systems only, single-hop test
  (200, `--limit 200`) and two-hop test (47), answers, llama3.1 judge, refusal rule. Run once.
- Means (`summary_overall.csv` of the `-refusalrule` folders):

| Set (n) | System | R@3 | answer_correct | token_f1 | judge_correct | judge_faithful |
|---|---|---|---|---|---|---|
| Single-hop (200) | RAG | 0.985 | 0.815 | 0.866 | 0.900 | 0.975 |
| Single-hop (200) | HyperRAG | 0.980 | 0.830 | 0.878 | 0.900 | 0.965 |
| Single-hop (200) | Hybrid | 0.985 | 0.835 | 0.878 | 0.915 | 0.960 |
| Two-hop (47) | RAG | 0.808 | 0.362 | 0.450 | 0.596 | 0.851 |
| Two-hop (47) | HyperRAG | 0.755 | 0.340 | 0.447 | 0.638 | 0.915 |
| Two-hop (47) | Hybrid | 0.851 | 0.404 | 0.505 | 0.638 | 0.936 |
| Hard 3-doc (75) | RAG | 0.489 | 0.253 | 0.338 | 0.373 | 0.573 |
| Hard 3-doc (75) | HyperRAG | 0.502 | 0.213 | 0.283 | 0.360 | 0.627 |
| Hard 3-doc (75) | Hybrid | 0.551 | 0.280 | 0.346 | 0.427 | 0.653 |

- Against RAG within each run (paired, Holm over the two comparisons; `gpugen/answer_vs_rag_final_{sh,mh}.md`):
  nothing is significant on either set (all p_Holm ≥ 0.24). Hybrid is at or above RAG on answer_correct,
  token_f1 and judge_correct on all three sets.
- Reading: answer quality falls steeply with the number of documents a question needs: judge_correct about 0.90
  (single-hop), 0.60–0.64 (two-hop), 0.36–0.43 (hard 3-doc). On single-hop, retrieval is near perfect and about 9 in
  10 answers are judged correct. The strict automatic check (gold answer contained in the answer) is lower than the
  judge on two-hop (0.34–0.40 vs 0.60–0.64): many two-hop answers are right in meaning but worded differently.

### Hand-check of the judge (50 answers, the author)

- The author marked 50 randomly sampled answers (seed 42, over the three systems) of the final hard 3-doc run blind
  (system and judge score hidden), judging whether each answer matches the gold answer in meaning
  (`evaluation.handcheck`; marks in `gpugen/handcheck_hard75_marks.csv`, question text left out).
- Author vs llama3.1 judge_correct: 50/50 agree (Cohen's kappa 1.00). Author vs the automatic answer_correct: 47/50
  (kappa 0.86). In all 3 differences the automatic check was too strict on a correct answer: a space ("आदिकवि" vs
  "आदि कवि"), a missing unit ("२०२७" vs "२०२७ साल"), and a comma instead of "र".
- Author's correct rate on the sample: 0.36 (RAG 0.30 of 20, HyperRAG 0.44 of 18, Hybrid 0.33 of 12).
- Reading: on these short, mostly name-or-date answers, the judge's correctness decision matches a human reader, and
  the automatic check slightly underestimates accuracy. Limits: 50 answers from one test set; only the correctness
  decision was checked, not faithfulness or relevance.
