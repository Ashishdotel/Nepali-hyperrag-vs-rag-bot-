#!/bin/bash
# Answer-quality run on one GPU: the OLD (frozen) and FINAL systems on the hard 75 test set, same LLM setup.
# Ollama bound to 127.0.0.1:11500 on GPU $1 only; stopped at the end.
set -e
G=${1:?gpu}
# Ollama 0.40.26 (the PC version) needs NVIDIA driver >= 550 for CUDA; this server has 535, so it fell back
# to Vulkan and hung on the first embed call. Use the server's Ollama 0.17.5 (CUDA) for both systems.
OBIN=${OBIN:-$HOME/ollama/bin/ollama}
cd ~/hnr_gen/code/NepaliChatbot-main-version2
export HF_HUB_OFFLINE=1 OLLAMA_BASE_URL=http://127.0.0.1:11500 EVAL_STORE_DIR=$HOME/hnr_gen/eval_store
PY=~/miniconda3/bin/python
R=evaluation/results
log(){ echo "[$(date '+%F %T')] $*" | tee -a ~/hnr_gen/run.log; }
CUDA_VISIBLE_DEVICES=$G OLLAMA_HOST=127.0.0.1:11500 OLLAMA_MAX_LOADED_MODELS=2 OLLAMA_NUM_PARALLEL=1 \
  $OBIN serve > ~/hnr_gen/ollama.log 2>&1 &
OPID=$!
trap 'kill $OPID 2>/dev/null; log "ollama stopped"' EXIT
sleep 8
log "GPU $G; $(curl -s $OLLAMA_BASE_URL/api/version)"
OLLAMA_HOST=127.0.0.1:11500 $OBIN list | tee -a ~/hnr_gen/run.log
[ -f $EVAL_STORE_DIR/bge-m3/index_stats.json ] || $PY -m evaluation.build_eval_index --name bge-m3 --embedding-model bge-m3-cpu --extractor gazetteer > ~/hnr_gen/build.log 2>&1
V=$($PY -c "import json;print(json.load(open('$EVAL_STORE_DIR/bge-m3/index_stats.json'))['index_version'])")
log "index bge-m3 version $V (PC: 4c19be7031ee)"
for pair in old:tune-bge-m3-20261218-235238 final:combo-final-bge-m3; do
  n=${pair%%:*}; src=${pair#*:}; mkdir -p $R/gpugen-$n
  $PY - <<PY
import json; s=json.load(open("$R/$src/systems.json")); s["index_version"]="$V"
s["note"]="systems of $src unchanged; index rebuilt on the GPU server (version $V)"
json.dump(s,open("$R/gpugen-$n/systems.json","w"),ensure_ascii=False,indent=2)
PY
  log "generation $n"
  $PY -m evaluation.run_eval --index bge-m3 --questions evaluation/datasets/multihop_hard_v2_checked.json --split test \
    --systems-config $R/gpugen-$n/systems.json --name gpugen-$n-hard75 > ~/hnr_gen/gen-$n.log 2>&1
  d=$(ls -d $R/gpugen-$n-hard75-test-* | tail -1)
  cp -r $d $R/gpugen-$n-hard75-judged-llama3.1
  log "judge $n"
  $PY -m evaluation.judge $R/gpugen-$n-hard75-judged-llama3.1 --judge-model llama3.1:latest > ~/hnr_gen/judge-$n.log 2>&1
  $PY -m evaluation.judge $R/gpugen-$n-hard75-judged-llama3.1 --refusal-rule-copy $R/gpugen-$n-hard75-judged-llama3.1-refusalrule >> ~/hnr_gen/judge-$n.log 2>&1
done
$PY -m evaluation.compare_runs $R/gpugen-old-hard75-judged-llama3.1-refusalrule $R/gpugen-final-hard75-judged-llama3.1-refusalrule > ~/hnr_gen/compare_old_final.md 2>/dev/null
log "RUN DONE"
