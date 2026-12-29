#!/bin/bash
# Set up ~/hnr_ft: Miniconda (py3.11), torch, sentence-transformers, bge-m3. No GPU use.
set -e
cd ~
mkdir -p ~/hnr_ft && cd ~/hnr_ft
if [ ! -x ~/miniconda3/bin/python ]; then
  curl -sSL -o mc.sh https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-py311_24.11.1-0-Linux-x86_64.sh
  bash mc.sh -b -p ~/miniconda3 && rm mc.sh
fi
PY=~/miniconda3/bin/python
IDX="-i https://pypi.tuna.tsinghua.edu.cn/simple"
$PY -m pip install -q $IDX --upgrade pip
$PY -m pip install -q $IDX "torch==2.5.1"
$PY -m pip install -q $IDX "sentence-transformers==3.3.1" "transformers==4.46.3" datasets accelerate pandas
export HF_ENDPOINT=https://hf-mirror.com
$PY -c "from huggingface_hub import snapshot_download as s; p=s('BAAI/bge-m3', allow_patterns=['*.json','*.txt','*.model','pytorch_model.bin','1_Pooling/*','sentencepiece*','tokenizer*']); print('MODEL', p)"
$PY - <<'PY'
import torch, sentence_transformers as st
print('torch', torch.__version__, 'cuda build', torch.version.cuda, 'cuda available', torch.cuda.is_available(), 'devices', torch.cuda.device_count())
m = st.SentenceTransformer('BAAI/bge-m3', device='cpu')
e = m.encode(['नेपालको राजधानी काठमाडौं हो।', 'Kathmandu is the capital of Nepal.'], normalize_embeddings=True)
print('dim', e.shape, 'cos', float(e[0] @ e[1]))
PY
echo SETUP_DONE
