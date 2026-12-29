#!/bin/bash
# Server setup for the answer-quality run: Ollama 0.40.26 (same version as the PC) in its own folder,
# llama3.1:latest with the PC's exact manifest, and the project code at the pushed branch.
set -e
mkdir -p ~/hnr_gen && cd ~/hnr_gen
O=~/ollama-0.40.26
if [ ! -x $O/bin/ollama ]; then
  mkdir -p $O
  curl -fL --retry 5 -C - -o ollama-0.40.26.tar.zst https://github.com/ollama/ollama/releases/download/v0.40.26/ollama-linux-amd64.tar.zst
  ~/miniconda3/bin/python -c "import zstandard,sys; zstandard.ZstdDecompressor().copy_stream(open(sys.argv[1],'rb'), open(sys.argv[2],'wb'))" ollama-0.40.26.tar.zst ollama-0.40.26.tar
  tar -xf ollama-0.40.26.tar -C $O && rm ollama-0.40.26.tar
fi
$O/bin/ollama --version || true
M=$HOME/.ollama/models
mkdir -p "$M/blobs" "$M/manifests/registry.ollama.ai/library/llama3.1"
for d in 455f34728c9b5dd3376378bfb809ee166c145b0b4c1f1a6feca069055066ef9a 667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29 948af2743fc78a328dcb3b0f5a31b3d75f415840fdb699e8b1235978392ecf85 0ba8f0e314b4264dfd19df045cde9d4c394a52474bf92ed6a3de22a4ca31a177 56bb8bd477a519ffa694fc449c2413c6f0e1d3b1c88fa7e3c9d88d3ae49d4dcb; do
  f="$M/blobs/sha256-$d"
  if [ -f "$f" ] && echo "$d  $f" | sha256sum -c --quiet 2>/dev/null; then echo "have $d"; continue; fi
  echo "downloading $d"
  curl -fL --retry 5 -C - -o "$f" "https://registry.ollama.ai/v2/library/llama3.1/blobs/sha256:$d"
  echo "$d  $f" | sha256sum -c
done
printf '%s' '{"schemaVersion":2,"mediaType":"application/vnd.docker.distribution.manifest.v2+json","config":{"mediaType":"application/vnd.docker.container.image.v1+json","digest":"sha256:455f34728c9b5dd3376378bfb809ee166c145b0b4c1f1a6feca069055066ef9a","size":487},"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29","size":4920738944},{"mediaType":"application/vnd.ollama.image.template","digest":"sha256:948af2743fc78a328dcb3b0f5a31b3d75f415840fdb699e8b1235978392ecf85","size":1481},{"mediaType":"application/vnd.ollama.image.license","digest":"sha256:0ba8f0e314b4264dfd19df045cde9d4c394a52474bf92ed6a3de22a4ca31a177","size":12320},{"mediaType":"application/vnd.ollama.image.params","digest":"sha256:56bb8bd477a519ffa694fc449c2413c6f0e1d3b1c88fa7e3c9d88d3ae49d4dcb","size":96}]}' > "$M/manifests/registry.ollama.ai/library/llama3.1/latest"
sha256sum "$M/manifests/registry.ollama.ai/library/llama3.1/latest"
echo "expected 46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e"
# project code at the pushed branch (no data in it); datasets come from the copy already on the server
if [ ! -d code ]; then
  curl -fL --retry 5 -o code.tar.gz https://codeload.github.com/Ashishdotel/Nepali-hyperrag-vs-rag-bot-/tar.gz/refs/heads/hypernepalirag-research
  mkdir code && tar -xzf code.tar.gz -C code --strip-components=1 && rm code.tar.gz
fi
W=code/NepaliChatbot-main-version2
[ -e $W/evaluation/datasets ] || ln -s ~/hnr_ft/repo/evaluation/datasets $W/evaluation/datasets
ls $W | head; ls $W/evaluation/results | head -3
echo SETUP_DONE
