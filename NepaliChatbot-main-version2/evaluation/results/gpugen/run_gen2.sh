#!/bin/bash
# Answer quality of the FINAL systems on the single-hop (200) and two-hop (47) test sets.
# Same setup as run_gen.sh: Ollama 0.17.5 on GPU $1 (127.0.0.1:11500), embeddings through bge-m3-cpu, same index.
set -e
G=${1:?gpu}
OBIN=$HOME/ollama/bin/ollama
cd ~/hnr_gen/code/NepaliChatbot-main-version2
export HF_HUB_OFFLINE=1 OLLAMA_BASE_URL=http://127.0.0.1:11500 EVAL_STORE_DIR=$HOME/hnr_gen/eval_store
PY=~/miniconda3/bin/python
R=evaluation/results
D=evaluation/datasets
log(){ echo "[$(date '+%F %T')] $*" | tee -a ~/hnr_gen/run2.log; }
CUDA_VISIBLE_DEVICES=$G OLLAMA_HOST=127.0.0.1:11500 OLLAMA_MAX_LOADED_MODELS=2 OLLAMA_NUM_PARALLEL=1 \
  $OBIN serve > ~/hnr_gen/ollama2.log 2>&1 &
OPID=$!
trap 'kill $OPID 2>/dev/null; log "ollama stopped"' EXIT
sleep 8
log "GPU $G; $(curl -s $OLLAMA_BASE_URL/api/version)"
SC=$R/gpugen-final/systems.json
for job in "sh:$D/nepali_qa.json:--limit 200 --allow-unverified" "mh:$D/multihop_drafts.json:"; do
  IFS=: read -r n q extra <<< "$job"
  log "generation final $n"
  $PY -m evaluation.run_eval --index bge-m3 --questions $q --split test --systems-config $SC $extra \
    --name gpugen-final-$n > ~/hnr_gen/gen-final-$n.log 2>&1
  d=$(ls -d $R/gpugen-final-$n-test-* | tail -1)
  cp -r $d $R/gpugen-final-$n-judged-llama3.1
  log "judge final $n"
  $PY -m evaluation.judge $R/gpugen-final-$n-judged-llama3.1 --judge-model llama3.1:latest > ~/hnr_gen/judge-final-$n.log 2>&1
  $PY -m evaluation.judge $R/gpugen-final-$n-judged-llama3.1 --refusal-rule-copy $R/gpugen-final-$n-judged-llama3.1-refusalrule >> ~/hnr_gen/judge-final-$n.log 2>&1
done
log "RUN2 DONE"
