#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
command -v uv >/dev/null || { echo 'Install uv before running this script.' >&2; exit 1; }

# Keep the judge dependencies separate from the local inference environment.
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/financebench-ragas-uv}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
output="artifacts/ragas-dense-$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p artifacts
echo "Results: $output"
uv run --no-project --python 3.12 \
  --with 'ragas==0.4.4' --with 'openai>=1,<3' --with 'python-dotenv>=1,<2' \
  python -m financebench_rag.cli ragas \
  --run-dir deploy/hybrid-v2-review/financebench-local-rag/artifacts/hybrid_study/evaluation \
  --variant words500_corpus_bgeon_dense \
  --output "$output" --key-index 2 --rpm 15 "$@"
