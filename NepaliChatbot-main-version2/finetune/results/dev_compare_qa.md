== mh dev
Base: `ftdev-mh-st-bge-m3-dev-20261229-020626`

**recall@3**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| ftdev-mh-st-bge-m3-ftqa-dev-20261229-170310 | rag | 54 | 0.824 | 0.796 | -0.028 [-0.074, 0.019] | 0.453 | 0.905 |
| ftdev-mh-st-bge-m3-ftqa-dev-20261229-170310 | hyperrag | 54 | 0.824 | 0.778 | -0.046 [-0.102, 0.009] | 0.186 | 0.559 |
| ftdev-mh-st-bge-m3-ftqa-dev-20261229-170310 | hybrid | 54 | 0.824 | 0.796 | -0.028 [-0.074, 0.019] | 0.454 | 0.905 |

**recall@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| ftdev-mh-st-bge-m3-ftqa-dev-20261229-170310 | rag | 54 | 0.880 | 0.852 | -0.028 [-0.074, 0.019] | 0.452 | 1.000 |
| ftdev-mh-st-bge-m3-ftqa-dev-20261229-170310 | hyperrag | 54 | 0.870 | 0.852 | -0.019 [-0.065, 0.028] | 0.692 | 1.000 |
| ftdev-mh-st-bge-m3-ftqa-dev-20261229-170310 | hybrid | 54 | 0.870 | 0.870 | 0.000 [-0.037, 0.037] | 1.000 | 1.000 |

**all_gold@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| ftdev-mh-st-bge-m3-ftqa-dev-20261229-170310 | rag | 54 | 0.759 | 0.704 | -0.056 [-0.148, 0.037] | 0.452 | 1.000 |
| ftdev-mh-st-bge-m3-ftqa-dev-20261229-170310 | hyperrag | 54 | 0.741 | 0.704 | -0.037 [-0.130, 0.056] | 0.692 | 1.000 |
| ftdev-mh-st-bge-m3-ftqa-dev-20261229-170310 | hybrid | 54 | 0.741 | 0.741 | 0.000 [-0.074, 0.074] | 1.000 | 1.000 |

**mrr**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| ftdev-mh-st-bge-m3-ftqa-dev-20261229-170310 | rag | 54 | 0.991 | 0.963 | -0.028 [-0.065, 0.000] | 0.256 | 0.767 |
| ftdev-mh-st-bge-m3-ftqa-dev-20261229-170310 | hyperrag | 54 | 0.991 | 0.981 | -0.009 [-0.028, 0.000] | 1.000 | 1.000 |
| ftdev-mh-st-bge-m3-ftqa-dev-20261229-170310 | hybrid | 54 | 0.972 | 0.944 | -0.028 [-0.065, 0.000] | 0.258 | 0.767 |

**Graph seeding: questions in which the gazetteer found at least one query entity (the base run restricted to the same questions)**

| Run | n | share | base share | mean entities | base mean |
|---|---|---|---|---|---|
| ftdev-mh-st-bge-m3-ftqa-dev-20261229-170310 | 54 | 0.96 | 0.96 | 2.50 | 2.50 |
== sh dev
Base: `ftdev-sh-st-bge-m3-dev-20261229-020708`

**recall@3**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| ftdev-sh-st-bge-m3-ftqa-dev-20261229-170341 | rag | 200 | 0.990 | 0.965 | -0.025 [-0.050, 0.000] | 0.123 | 0.123 |
| ftdev-sh-st-bge-m3-ftqa-dev-20261229-170341 | hyperrag | 200 | 0.970 | 0.890 | -0.080 [-0.120, -0.045] | 0.000 | 0.000 |
| ftdev-sh-st-bge-m3-ftqa-dev-20261229-170341 | hybrid | 200 | 0.980 | 0.890 | -0.090 [-0.130, -0.055] | 0.000 | 0.000 |

**recall@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| ftdev-sh-st-bge-m3-ftqa-dev-20261229-170341 | rag | 200 | 0.990 | 0.970 | -0.020 [-0.045, 0.005] | 0.219 | 0.219 |
| ftdev-sh-st-bge-m3-ftqa-dev-20261229-170341 | hyperrag | 200 | 0.970 | 0.900 | -0.070 [-0.110, -0.035] | 0.001 | 0.004 |
| ftdev-sh-st-bge-m3-ftqa-dev-20261229-170341 | hybrid | 200 | 0.990 | 0.940 | -0.050 [-0.085, -0.020] | 0.006 | 0.012 |

**all_gold@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| ftdev-sh-st-bge-m3-ftqa-dev-20261229-170341 | rag | 200 | 0.990 | 0.970 | -0.020 [-0.045, 0.005] | 0.219 | 0.219 |
| ftdev-sh-st-bge-m3-ftqa-dev-20261229-170341 | hyperrag | 200 | 0.970 | 0.900 | -0.070 [-0.110, -0.035] | 0.001 | 0.004 |
| ftdev-sh-st-bge-m3-ftqa-dev-20261229-170341 | hybrid | 200 | 0.990 | 0.940 | -0.050 [-0.085, -0.020] | 0.006 | 0.012 |

**mrr**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| ftdev-sh-st-bge-m3-ftqa-dev-20261229-170341 | rag | 200 | 0.976 | 0.926 | -0.050 [-0.079, -0.023] | 0.000 | 0.000 |
| ftdev-sh-st-bge-m3-ftqa-dev-20261229-170341 | hyperrag | 200 | 0.924 | 0.809 | -0.115 [-0.158, -0.077] | 0.000 | 0.000 |
| ftdev-sh-st-bge-m3-ftqa-dev-20261229-170341 | hybrid | 200 | 0.926 | 0.774 | -0.153 [-0.193, -0.116] | 0.000 | 0.000 |

**Graph seeding: questions in which the gazetteer found at least one query entity (the base run restricted to the same questions)**

| Run | n | share | base share | mean entities | base mean |
|---|---|---|---|---|---|
| ftdev-sh-st-bge-m3-ftqa-dev-20261229-170341 | 200 | 0.94 | 0.94 | 3.29 | 3.29 |
