#!/usr/bin/env bash
# Starts the llama-server that comes with Ollama (Linux, NVIDIA GPU with 4 GB or more) with the MedGemma 1.5 files from
# `ollama pull medgemma1.5:4b`. The brain MRI scores need it, because Ollama's own API does not give the word probabilities.
#
#   ./scripts/start_llama_server.sh                    # three slices, one per question
#   LLAMA_CTX=2816 ./scripts/start_llama_server.sh     # nine slices in one question
#
# --swa-full keeps the image tokens, so several questions about one image follow the same path every time. If you change a
# setting here, delete cache/dementia/answers/ first: only the model, the program version and the context size are in the cache key.
set -euo pipefail
MODELS="${OLLAMA_MODELS:-$HOME/.ollama/models}"
MANIFEST="$MODELS/manifests/registry.ollama.ai/library/medgemma1.5/4b"
PORT="${LLAMA_SERVER_PORT:-11435}"
LIB="${OLLAMA_LIB:-/usr/local/lib/ollama}"
CUDA_DIR="${OLLAMA_CUDA_DIR:-$LIB/cuda_v13}"
[ -f "$MANIFEST" ] || { echo "model not found at $MANIFEST - run: ollama pull medgemma1.5:4b" >&2; exit 1; }
if curl -s -o /dev/null "http://127.0.0.1:$PORT/health"; then echo "port $PORT is already in use" >&2; exit 1; fi
BLOB="$MODELS/blobs/$(python3 -c 'import json, sys; print(next(l["digest"] for l in json.load(open(sys.argv[1]))["layers"] if "model" in l["mediaType"]).replace(":", "-"))' "$MANIFEST")"
# Separate exploratory nine-slice screen. Keep the earlier study defaults intact.
layers=99
extra=()
if [[ "${MRI_SCREEN:-0}" == 1 ]]; then
  LLAMA_CTX=8192
  layers=22
  extra=(--jinja --chat-template-file "$(dirname "$0")/medgemma_nine.jinja" --log-verbosity 3)
fi
exec env GGML_CUDA_DISABLE_GRAPHS=1 GGML_BACKEND_PATH="$CUDA_DIR/libggml-cuda.so" LD_LIBRARY_PATH="$CUDA_DIR:$LIB" \
  "$LIB/llama-server" --model "$BLOB" --mmproj "$BLOB" --port "$PORT" --host 127.0.0.1 --no-webui --offline \
    -c "${LLAMA_CTX:-640}" -np 1 -ngl "$layers" --fit off --cache-ram 0 --swa-full \
    --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on -b 512 -ub 512 "${extra[@]}"
