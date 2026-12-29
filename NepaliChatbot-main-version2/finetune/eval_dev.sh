#!/bin/bash
# Dev evaluation: original bge-m3 vs fine-tuned, both through sentence-transformers,
# same chunks / gazetteer graph / frozen dev-tuned systems (systems.json from tune-bge-m3-20261218-235238).
set -e
cd ~/hnr_ft/repo
export HF_HUB_OFFLINE=1
PY=~/miniconda3/bin/python
BASE=/home/dotel/.cache/huggingface/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181
FT=/home/dotel/hnr_ft/models/bge-m3-ne-ft
[ -d "$FT" ] && {
# inference uses the base model's max length for both models (training used 256)
$PY - <<PY
import json; p="$FT/sentence_bert_config.json"; c=json.load(open(p)); b=json.load(open("$BASE/sentence_bert_config.json"))
c["max_seq_length"]=b["max_seq_length"]; json.dump(c,open(p,"w")); print("max_seq_length", c["max_seq_length"])
PY
}
for pair in "$@"; do
  name=${pair%%:*}; model=${pair#*:}
  [ -f data/eval_store/$name/index_stats.json ] || $PY -m evaluation.build_eval_index --name $name --embedding-model "st:$model"
  ver=$($PY -c "import json;print(json.load(open('data/eval_store/$name/index_stats.json'))['index_version'])")
  mkdir -p evaluation/results/frozen-$name
  $PY - <<PY
import json; s=json.load(open("evaluation/results/tune-bge-m3-20261218-235238/systems.json"))
s["index"]="$name"; s["index_version"]="$ver"; s["note"]="frozen settings copied from tune-bge-m3-20261218-235238; only index name/version changed"
json.dump(s,open("evaluation/results/frozen-$name/systems.json","w"),ensure_ascii=False,indent=2)
PY
  SC=evaluation/results/frozen-$name/systems.json
  $PY -m evaluation.run_eval --index $name --questions evaluation/datasets/multihop_drafts.json --split dev --systems-config $SC --no-generate --name ftdev-mh-$name
  $PY -m evaluation.run_eval --index $name --questions evaluation/datasets/nepali_qa.json --split dev --limit 200 --allow-unverified --systems-config $SC --no-generate --name ftdev-sh-$name
done
for s in mh sh; do
  b=$(ls -d evaluation/results/ftdev-$s-st-bge-m3-dev-* 2>/dev/null | tail -1)
  f=$(ls -d evaluation/results/ftdev-$s-st-bge-m3-ft-dev-* 2>/dev/null | tail -1)
  [ -n "$b" ] && [ -n "$f" ] && { echo "== $s dev"; $PY -m evaluation.compare_runs "$b" "$f"; }
done
echo EVAL_DEV_DONE
