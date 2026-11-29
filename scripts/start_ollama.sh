#!/usr/bin/env bash
set -euo pipefail

if [[ -x /kaggle/working/ollama-local/bin/ollama ]]; then
    export PATH="/kaggle/working/ollama-local/bin:$PATH"
    export LD_LIBRARY_PATH="/kaggle/working/ollama-local/lib/ollama:${LD_LIBRARY_PATH:-}"
fi
artifact_root="${1:-artifacts}"
mkdir -p "$artifact_root"
artifact_root="$(realpath "$artifact_root")"
export OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11434}"
server_url="http://$OLLAMA_HOST"
export OLLAMA_MODELS="${OLLAMA_MODELS:-/kaggle/working/financebench-models}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_MAX_LOADED_MODELS=2
export OLLAMA_CONTEXT_LENGTH=16384
export OLLAMA_NO_CLOUD=1
export LANGSMITH_TRACING=false
export LANGCHAIN_TRACING_V2=false
mkdir -p "$OLLAMA_MODELS"

if curl -fsS "$server_url/api/version" >/dev/null 2>&1; then
    if [[ ! -f "$artifact_root/ollama.pid" ]] || ! kill -0 "$(cat "$artifact_root/ollama.pid")" 2>/dev/null; then
        echo 'An existing Ollama server is running without this project PID file. Stop it, then rerun this script.' >&2
        exit 1
    fi
else
    nohup ollama serve >"$artifact_root/ollama.log" 2>&1 &
    echo "$!" >"$artifact_root/ollama.pid"
    ready=false
    for attempt in {1..60}; do
        if curl -fsS "$server_url/api/version" >/dev/null 2>&1; then
            ready=true
            break
        fi
        if ! kill -0 "$(cat "$artifact_root/ollama.pid")" 2>/dev/null; then
            cat "$artifact_root/ollama.log" >&2
            exit 1
        fi
        sleep 1
    done
    if [[ "$ready" != true ]]; then
        echo "Ollama did not become ready. Inspect $artifact_root/ollama.log" >&2
        exit 1
    fi
fi

ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:4b
ollama list
