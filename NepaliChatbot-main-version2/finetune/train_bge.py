"""Fine-tune BAAI/bge-m3 (dense) on public (anchor, positive) pairs.

MultipleNegativesRankingLoss with in-batch negatives; NO_DUPLICATES batches.
Usage: python train_bge.py --train pairs/train.jsonl --val pairs/val.jsonl --out models/bge-m3-ne-ft
       [--limit 200] [--epochs 1] [--lr 1e-5] [--batch 16] [--max-seq 256]
"""
import argparse, json, os, random, time
import numpy as np, torch
from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments, losses)
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from sentence_transformers.training_args import BatchSamplers

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True); ap.add_argument("--val", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--base", default="BAAI/bge-m3")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--epochs", type=float, default=1)
ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--max-seq", type=int, default=256); ap.add_argument("--seed", type=int, default=42)
# 11 GB cards: full AdamW states for 568M parameters do not fit, so 8-bit AdamW + checkpointing
ap.add_argument("--optim", default="adamw_bnb_8bit"); ap.add_argument("--grad-checkpointing", type=int, default=1)
a = ap.parse_args()

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
read = lambda p: [json.loads(l) for l in open(p, encoding="utf8")]
train, val = read(a.train), read(a.val)
if a.limit:
    train, val = train[:a.limit], val[:max(20, a.limit // 10)]

model = SentenceTransformer(a.base)
model.max_seq_length = a.max_seq

# Retrieval check on the held-out pairs: each anchor must find its own positive.
queries = {f"q{i}": r["anchor"] for i, r in enumerate(val)}
corpus = {f"d{i}": r["positive"] for i, r in enumerate(val)}
relevant = {f"q{i}": {f"d{i}"} for i in range(len(val))}
ev = InformationRetrievalEvaluator(queries, corpus, relevant, name="val",
                                   mrr_at_k=[10], ndcg_at_k=[10], accuracy_at_k=[1, 5],
                                   precision_recall_at_k=[5], map_at_k=[10], show_progress_bar=False)
before = ev(model)

ds = Dataset.from_list([{"anchor": r["anchor"], "positive": r["positive"]} for r in train])
args = SentenceTransformerTrainingArguments(
    output_dir=a.out + "-ckpt", num_train_epochs=a.epochs, per_device_train_batch_size=a.batch,
    learning_rate=a.lr, warmup_ratio=0.1, fp16=torch.cuda.is_available(), seed=a.seed,
    batch_sampler=BatchSamplers.NO_DUPLICATES, logging_steps=20, save_strategy="no",
    report_to="none", dataloader_drop_last=True, optim=a.optim,
    gradient_checkpointing=bool(a.grad_checkpointing))
t0 = time.time()
SentenceTransformerTrainer(model=model, args=args, train_dataset=ds,
                           loss=losses.MultipleNegativesRankingLoss(model)).train()
secs = time.time() - t0
after = ev(model)
model.save(a.out)

info = {"base": a.base, "train_pairs": len(train), "val_pairs": len(val), "epochs": a.epochs,
        "lr": a.lr, "batch": a.batch, "max_seq_length": a.max_seq, "seed": a.seed,
        "loss": "MultipleNegativesRankingLoss", "batch_sampler": "NO_DUPLICATES",
        "fp16": torch.cuda.is_available(), "optim": a.optim, "grad_checkpointing": bool(a.grad_checkpointing),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_seconds": round(secs, 1),
        "val_before": {k: round(v, 4) for k, v in before.items()},
        "val_after": {k: round(v, 4) for k, v in after.items()}}
json.dump(info, open(os.path.join(a.out, "training_info.json"), "w"), indent=2)
print(json.dumps(info, indent=2))
