#!/bin/bash
# Wait until one GPU has >= 9 GB free and < 30% load on two checks in a row (5 min apart),
# then run the 200-pair smoke run and, if it succeeds, the full training on that GPU only.
cd ~/hnr_ft
export HF_HUB_OFFLINE=1
PY=~/miniconda3/bin/python
log(){ echo "[$(date '+%F %T')] $*" | tee -a ~/hnr_ft/wait.log; }
pick(){ nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits |
  awk -F', ' '($3-$2)>=9216 && $4<30 {print $1; exit}'; }
prev=""
while true; do
  g=$(pick)
  if [ -n "$g" ] && [ "$g" = "$prev" ]; then break; fi
  prev=$g; log "waiting (candidate: ${g:-none})"; sleep 300
done
log "GPU $g free; smoke run"
CUDA_VISIBLE_DEVICES=$g $PY train_bge.py --train pairs/train.jsonl --val pairs/val.jsonl \
  --out models/smoke --limit 200 > smoke.log 2>&1 || { log "smoke run FAILED (see smoke.log)"; exit 1; }
log "smoke ok; full training on GPU $g"
CUDA_VISIBLE_DEVICES=$g $PY train_bge.py --train pairs/train.jsonl --val pairs/val.jsonl \
  --out models/bge-m3-ne-ft --epochs 1 --lr 1e-5 --batch 16 --max-seq 256 > train.log 2>&1 \
  && log "TRAINING DONE" || { log "training FAILED (see train.log)"; exit 1; }
log "dev evaluation"
CUDA_VISIBLE_DEVICES=$g bash ~/hnr_ft/eval_dev.sh "st-bge-m3-ft:/home/dotel/hnr_ft/models/bge-m3-ne-ft" > ~/hnr_ft/eval_dev.log 2>&1 && log "DEV EVAL DONE" || log "dev eval FAILED (see eval_dev.log)"
