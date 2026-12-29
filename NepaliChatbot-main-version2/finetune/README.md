# Fine-tuning bge-m3 on public Nepali data (negative result, two attempts)

Scripts used to fine-tune `BAAI/bge-m3` on public Hugging Face data only (none of the thesis corpus or
evaluation questions), and to check it on the dev split with the frozen systems.

| File | What it does |
|---|---|
| `build_pairs.py` | Builds query–passage pairs from Aya (Nepali, Apache-2.0), iwasbinod Nepali QA (MIT) and OPUS-100 en–ne (licence not stated on its card). Removes any pair that overlaps an evaluation question or the corpus. |
| `train_bge.py` | MultipleNegativesRankingLoss, in-batch negatives, NO_DUPLICATES batches; 1 epoch, lr 1e-5, batch 16, max_seq 256, fp16, 8-bit AdamW, gradient checkpointing. |
| `setup_server.sh`, `check_gpu.sh`, `wait_and_train.sh` | GPU server setup; wait for a free GPU, smoke run, full run. |
| `run_qa.sh` | Second, gentler attempt: QA pairs only, lr 5e-6, then the same dev check. |
| `eval_dev.sh` | Builds a sentence-transformers index for the original and the fine-tuned model and runs the dev sets with the frozen systems of `tune-bge-m3-20261218-235238`. |

Results are in `results/` (`pairs_stats.json`, `training_info.json`, `dev_compare.md`, logs). The model weights and the
pairs are not committed. See the section "Fine-tuning bge-m3 on public data" in
`evaluation/results/SUMMARY_hard_multihop.md` for the write-up.
