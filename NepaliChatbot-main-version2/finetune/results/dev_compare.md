== mh dev
/home/dotel/miniconda3/lib/python3.11/site-packages/pypdf/_crypt_providers/_cryptography.py:32: CryptographyDeprecationWarning: ARC4 has been moved to cryptography.hazmat.decrepit.ciphers.algorithms.ARC4 and will be removed from this module in 48.0.0.
  from cryptography.hazmat.primitives.ciphers.algorithms import AES, ARC4
Base: `ftdev-mh-st-bge-m3-dev-20261229-020626`

**recall@3**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| ftdev-mh-st-bge-m3-ft-dev-20261229-153853 | rag | 54 | 0.824 | 0.741 | -0.083 [-0.148, -0.028] | 0.022 | 0.044 |
| ftdev-mh-st-bge-m3-ft-dev-20261229-153853 | hyperrag | 54 | 0.824 | 0.750 | -0.074 [-0.139, -0.009] | 0.059 | 0.059 |
| ftdev-mh-st-bge-m3-ft-dev-20261229-153853 | hybrid | 54 | 0.824 | 0.713 | -0.111 [-0.167, -0.056] | 0.000 | 0.001 |

**recall@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| ftdev-mh-st-bge-m3-ft-dev-20261229-153853 | rag | 54 | 0.880 | 0.769 | -0.111 [-0.176, -0.046] | 0.004 | 0.012 |
| ftdev-mh-st-bge-m3-ft-dev-20261229-153853 | hyperrag | 54 | 0.870 | 0.824 | -0.046 [-0.111, 0.009] | 0.231 | 0.231 |
| ftdev-mh-st-bge-m3-ft-dev-20261229-153853 | hybrid | 54 | 0.870 | 0.796 | -0.074 [-0.120, -0.028] | 0.007 | 0.015 |

**all_gold@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| ftdev-mh-st-bge-m3-ft-dev-20261229-153853 | rag | 54 | 0.759 | 0.537 | -0.222 [-0.352, -0.093] | 0.004 | 0.012 |
| ftdev-mh-st-bge-m3-ft-dev-20261229-153853 | hyperrag | 54 | 0.741 | 0.648 | -0.093 [-0.222, 0.019] | 0.231 | 0.231 |
| ftdev-mh-st-bge-m3-ft-dev-20261229-153853 | hybrid | 54 | 0.741 | 0.593 | -0.148 [-0.241, -0.056] | 0.007 | 0.015 |

**mrr**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| ftdev-mh-st-bge-m3-ft-dev-20261229-153853 | rag | 54 | 0.991 | 0.937 | -0.054 [-0.103, -0.012] | 0.064 | 0.186 |
| ftdev-mh-st-bge-m3-ft-dev-20261229-153853 | hyperrag | 54 | 0.991 | 0.948 | -0.043 [-0.089, -0.009] | 0.125 | 0.186 |
| ftdev-mh-st-bge-m3-ft-dev-20261229-153853 | hybrid | 54 | 0.972 | 0.923 | -0.049 [-0.096, -0.009] | 0.062 | 0.186 |

**Graph seeding: questions in which the gazetteer found at least one query entity (the base run restricted to the same questions)**

| Run | n | share | base share | mean entities | base mean |
|---|---|---|---|---|---|
| ftdev-mh-st-bge-m3-ft-dev-20261229-153853 | 54 | 0.96 | 0.96 | 2.50 | 2.50 |
== sh dev
/home/dotel/miniconda3/lib/python3.11/site-packages/pypdf/_crypt_providers/_cryptography.py:32: CryptographyDeprecationWarning: ARC4 has been moved to cryptography.hazmat.decrepit.ciphers.algorithms.ARC4 and will be removed from this module in 48.0.0.
  from cryptography.hazmat.primitives.ciphers.algorithms import AES, ARC4
Base: `ftdev-sh-st-bge-m3-dev-20261229-020708`

**recall@3**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| ftdev-sh-st-bge-m3-ft-dev-20261229-153925 | rag | 200 | 0.990 | 0.865 | -0.125 [-0.175, -0.080] | 0.000 | 0.000 |
| ftdev-sh-st-bge-m3-ft-dev-20261229-153925 | hyperrag | 200 | 0.970 | 0.785 | -0.185 [-0.240, -0.135] | 0.000 | 0.000 |
| ftdev-sh-st-bge-m3-ft-dev-20261229-153925 | hybrid | 200 | 0.980 | 0.795 | -0.185 [-0.240, -0.135] | 0.000 | 0.000 |

**recall@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| ftdev-sh-st-bge-m3-ft-dev-20261229-153925 | rag | 200 | 0.990 | 0.875 | -0.115 [-0.160, -0.070] | 0.000 | 0.000 |
| ftdev-sh-st-bge-m3-ft-dev-20261229-153925 | hyperrag | 200 | 0.970 | 0.820 | -0.150 [-0.200, -0.100] | 0.000 | 0.000 |
| ftdev-sh-st-bge-m3-ft-dev-20261229-153925 | hybrid | 200 | 0.990 | 0.835 | -0.155 [-0.205, -0.105] | 0.000 | 0.000 |

**all_gold@5**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| ftdev-sh-st-bge-m3-ft-dev-20261229-153925 | rag | 200 | 0.990 | 0.875 | -0.115 [-0.160, -0.070] | 0.000 | 0.000 |
| ftdev-sh-st-bge-m3-ft-dev-20261229-153925 | hyperrag | 200 | 0.970 | 0.820 | -0.150 [-0.200, -0.100] | 0.000 | 0.000 |
| ftdev-sh-st-bge-m3-ft-dev-20261229-153925 | hybrid | 200 | 0.990 | 0.835 | -0.155 [-0.205, -0.105] | 0.000 | 0.000 |

**mrr**

| Run | System | n | base | other | diff [95% CI] | p | p_Holm |
|---|---|---|---|---|---|---|---|
| ftdev-sh-st-bge-m3-ft-dev-20261229-153925 | rag | 200 | 0.976 | 0.816 | -0.160 [-0.209, -0.115] | 0.000 | 0.000 |
| ftdev-sh-st-bge-m3-ft-dev-20261229-153925 | hyperrag | 200 | 0.924 | 0.699 | -0.225 [-0.275, -0.177] | 0.000 | 0.000 |
| ftdev-sh-st-bge-m3-ft-dev-20261229-153925 | hybrid | 200 | 0.926 | 0.646 | -0.280 [-0.331, -0.230] | 0.000 | 0.000 |

**Graph seeding: questions in which the gazetteer found at least one query entity (the base run restricted to the same questions)**

| Run | n | share | base share | mean entities | base mean |
|---|---|---|---|---|---|
| ftdev-sh-st-bge-m3-ft-dev-20261229-153925 | 200 | 0.94 | 0.94 | 3.29 | 3.29 |
EVAL_DEV_DONE
