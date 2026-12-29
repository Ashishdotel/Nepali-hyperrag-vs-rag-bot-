Base: `repro-bge-m3-llm-norm-cooc-sh-test-test-20261229-024806`

**recall@3**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| retryfinal-sh-test-20261229-101540 | rag | 200 | 0.985 | 0.985 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-sh-test-20261229-101540 | hyperrag | 200 | 0.985 | 0.985 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-sh-test-20261229-101540 | hybrid | 200 | 0.985 | 0.985 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |

**recall@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| retryfinal-sh-test-20261229-101540 | rag | 200 | 0.990 | 0.990 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-sh-test-20261229-101540 | hyperrag | 200 | 0.990 | 0.990 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-sh-test-20261229-101540 | hybrid | 200 | 0.990 | 0.990 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |

**all_gold@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| retryfinal-sh-test-20261229-101540 | rag | 200 | 0.990 | 0.990 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-sh-test-20261229-101540 | hyperrag | 200 | 0.990 | 0.990 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-sh-test-20261229-101540 | hybrid | 200 | 0.990 | 0.990 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |

**mrr**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| retryfinal-sh-test-20261229-101540 | rag | 200 | 0.981 | 0.981 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-sh-test-20261229-101540 | hyperrag | 200 | 0.942 | 0.945 | 0.003 [0.000, 0.007] | 1.000 | 1.000 |
| retryfinal-sh-test-20261229-101540 | hybrid | 200 | 0.955 | 0.955 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |

**Graph seeding: questions in which the gazetteer found at least one query entity (the base run restricted to the same questions)**

| Run | n | share | base share | mean entities | base mean |
|---|---|---|---|---|---|
| retryfinal-sh-test-20261229-101540 | 200 | 0.95 | 0.95 | 3.29 | 3.29 |
Base: `repro-bge-m3-llm-norm-cooc-mh-test-test-20261229-024902`

**recall@3**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| retryfinal-mh-test-20261229-101635 | rag | 47 | 0.809 | 0.809 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-mh-test-20261229-101635 | hyperrag | 47 | 0.766 | 0.766 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-mh-test-20261229-101635 | hybrid | 47 | 0.819 | 0.819 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |

**recall@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| retryfinal-mh-test-20261229-101635 | rag | 47 | 0.840 | 0.840 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-mh-test-20261229-101635 | hyperrag | 47 | 0.819 | 0.819 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-mh-test-20261229-101635 | hybrid | 47 | 0.851 | 0.851 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |

**all_gold@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| retryfinal-mh-test-20261229-101635 | rag | 47 | 0.681 | 0.681 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-mh-test-20261229-101635 | hyperrag | 47 | 0.660 | 0.660 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-mh-test-20261229-101635 | hybrid | 47 | 0.702 | 0.702 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |

**mrr**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| retryfinal-mh-test-20261229-101635 | rag | 47 | 0.957 | 0.957 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-mh-test-20261229-101635 | hyperrag | 47 | 0.968 | 0.968 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-mh-test-20261229-101635 | hybrid | 47 | 0.951 | 0.951 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |

**Graph seeding: questions in which the gazetteer found at least one query entity (the base run restricted to the same questions)**

| Run | n | share | base share | mean entities | base mean |
|---|---|---|---|---|---|
| retryfinal-mh-test-20261229-101635 | 47 | 0.91 | 0.91 | 2.49 | 2.49 |
Base: `repro-bge-m3-llm-norm-cooc-hard75-test-test-20261229-024916`

**recall@3**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| retryfinal-hard75-test-20261229-101649 | rag | 75 | 0.489 | 0.489 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-hard75-test-20261229-101649 | hyperrag | 75 | 0.498 | 0.498 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-hard75-test-20261229-101649 | hybrid | 75 | 0.502 | 0.502 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |

**recall@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| retryfinal-hard75-test-20261229-101649 | rag | 75 | 0.604 | 0.604 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-hard75-test-20261229-101649 | hyperrag | 75 | 0.618 | 0.613 | -0.004 [-0.013, 0.000] | 1.000 | 1.000 |
| retryfinal-hard75-test-20261229-101649 | hybrid | 75 | 0.640 | 0.640 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |

**all_gold@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| retryfinal-hard75-test-20261229-101649 | rag | 75 | 0.253 | 0.253 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-hard75-test-20261229-101649 | hyperrag | 75 | 0.267 | 0.267 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-hard75-test-20261229-101649 | hybrid | 75 | 0.253 | 0.253 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |

**mrr**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| retryfinal-hard75-test-20261229-101649 | rag | 75 | 0.830 | 0.830 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| retryfinal-hard75-test-20261229-101649 | hyperrag | 75 | 0.876 | 0.872 | -0.005 [-0.012, 0.000] | 0.510 | 1.000 |
| retryfinal-hard75-test-20261229-101649 | hybrid | 75 | 0.828 | 0.828 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |

**Graph seeding: questions in which the gazetteer found at least one query entity (the base run restricted to the same questions)**

| Run | n | share | base share | mean entities | base mean |
|---|---|---|---|---|---|
| retryfinal-hard75-test-20261229-101649 | 75 | 0.99 | 0.99 | 3.03 | 3.03 |
