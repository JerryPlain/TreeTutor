#!/usr/bin/env bash
# Serve a model with vLLM's OpenAI-compatible API.
#   bash scripts/serve_model.sh MODEL PORT [GPUS] [more options of `vllm serve`]
# A model brings its own sampling settings along, such as a penalty for repeated words, and vLLM adds them to every
# request without a word. With "1 --generation-config vllm" at the end only the settings of the request count.
set -euo pipefail
if [ $# -lt 2 ]; then
  sed -n '2,5p' "$0"
  exit 1
fi
model=$1 port=$2 gpus=${3:-1}
shift "$(( $# < 3 ? $# : 3 ))"
exec vllm serve "$model" --port "$port" --tensor-parallel-size "$gpus" --max-model-len 16384 "$@"
