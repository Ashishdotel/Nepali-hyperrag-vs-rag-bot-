#!/bin/bash
# Gentler variant: QA pairs only (no OPUS translation pairs), lr 5e-6, 1 epoch; same leakage-filtered data.
cd ~/hnr_ft
export HF_HUB_OFFLINE=1
PY=~/miniconda3/bin/python
G=${1:-0}
BASE=/home/dotel/.cache/huggingface/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181
FT=/home/dotel/hnr_ft/models/bge-m3-ne-ftqa
log(){ echo "[$(date "+%F %T")] $*" | tee -a ~/hnr_ft/wait.log; }
log "QA-only run on GPU $G"
CUDA_VISIBLE_DEVICES=$G $PY train_bge.py --train pairs/train_qa.jsonl --val pairs/val_qa.jsonl \
  --out $FT --epochs 1 --lr 5e-6 --batch 16 --max-seq 256 > train_qa.log 2>&1 || { log "QA training FAILED"; exit 1; }
log "QA TRAINING DONE"
$PY - <<PY
import json; p="$FT/sentence_bert_config.json"; c=json.load(open(p)); b=json.load(open("$BASE/sentence_bert_config.json"))
c["max_seq_length"]=b["max_seq_length"]; json.dump(c,open(p,"w")); print("max_seq_length", c["max_seq_length"])
PY
CUDA_VISIBLE_DEVICES=$G bash ~/hnr_ft/eval_dev.sh "st-bge-m3-ftqa:$FT" > eval_dev_qa.log 2>&1 || { log "QA dev eval FAILED"; exit 1; }
cd repo
for s in mh sh; do
  b=$(ls -d evaluation/results/ftdev-$s-st-bge-m3-dev-* | tail -1); f=$(ls -d evaluation/results/ftdev-$s-st-bge-m3-ftqa-dev-* | tail -1)
  echo "== $s dev"; $PY -m evaluation.compare_runs "$b" "$f"
done > ~/hnr_ft/dev_compare_qa.md 2>/dev/null
log "QA DEV EVAL DONE"
