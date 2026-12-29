Base: `gpugen-old-hard75-judged-llama3.1-refusalrule`

**recall@3**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| gpugen-final-hard75-judged-llama3.1-refusalrule | rag | 75 | 0.489 | 0.489 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| gpugen-final-hard75-judged-llama3.1-refusalrule | hyperrag | 75 | 0.502 | 0.502 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| gpugen-final-hard75-judged-llama3.1-refusalrule | hybrid | 75 | 0.529 | 0.551 | 0.022 [0.000, 0.044] | 0.126 | 0.379 |

**recall@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| gpugen-final-hard75-judged-llama3.1-refusalrule | rag | 75 | 0.604 | 0.604 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| gpugen-final-hard75-judged-llama3.1-refusalrule | hyperrag | 75 | 0.591 | 0.591 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| gpugen-final-hard75-judged-llama3.1-refusalrule | hybrid | 75 | 0.653 | 0.653 | 0.000 [-0.031, 0.031] | 1.000 | 1.000 |

**all_gold@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| gpugen-final-hard75-judged-llama3.1-refusalrule | rag | 75 | 0.253 | 0.253 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| gpugen-final-hard75-judged-llama3.1-refusalrule | hyperrag | 75 | 0.213 | 0.213 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| gpugen-final-hard75-judged-llama3.1-refusalrule | hybrid | 75 | 0.280 | 0.240 | -0.040 [-0.107, 0.027] | 0.457 | 1.000 |

**mrr**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| gpugen-final-hard75-judged-llama3.1-refusalrule | rag | 75 | 0.830 | 0.830 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| gpugen-final-hard75-judged-llama3.1-refusalrule | hyperrag | 75 | 0.887 | 0.887 | 0.000 [0.000, 0.000] | 1.000 | 1.000 |
| gpugen-final-hard75-judged-llama3.1-refusalrule | hybrid | 75 | 0.860 | 0.870 | 0.010 [-0.030, 0.050] | 0.754 | 1.000 |

**Graph seeding: questions in which the gazetteer found at least one query entity (the base run restricted to the same questions)**

| Run | n | share | base share | mean entities | base mean |
|---|---|---|---|---|---|
| gpugen-final-hard75-judged-llama3.1-refusalrule | 75 | 0.99 | 0.99 | 3.03 | 3.03 |
