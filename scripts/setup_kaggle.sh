#!/usr/bin/env bash
set -euo pipefail
export PIP_NO_CACHE_DIR=1

cd "$(dirname "$0")/.."
project_root="$PWD"
ollama_version=0.32.14
ollama_root=/kaggle/working/ollama-local
venv_root=/kaggle/working/financebench-venv

if [[ ! -d /kaggle/working ]]; then
    echo 'Run this bootstrap inside a Kaggle notebook with Internet ON and GPU T4 selected.' >&2
    exit 1
fi
python - <<'PY'
import sys
if not (3, 11, 8) <= sys.version_info[:3] < (3, 14, 0):
    raise SystemExit('Use a Kaggle Python 3.11.8 through 3.13 runtime.')
PY
nvidia-smi
mkdir -p "$ollama_root" artifacts
python -m venv --without-pip "$venv_root"
python -m pip --python "$venv_root/bin/python" install --disable-pip-version-check pip==25.3 setuptools==80.9.0 wheel==0.45.1
if [[ -f artifacts/environment.freeze.txt ]]; then
    "$venv_root/bin/python" -m pip install --disable-pip-version-check -r artifacts/environment.freeze.txt
else
    "$venv_root/bin/python" -m pip install --disable-pip-version-check -r requirements.txt
fi
if [[ ! -x "$ollama_root/bin/ollama" ]]; then
    archive_path=/kaggle/working/ollama-linux-amd64.tar.zst
    curl --fail --location --retry 3 \
        "https://github.com/ollama/ollama/releases/download/v${ollama_version}/ollama-linux-amd64.tar.zst" \
        --output "$archive_path"
    "$venv_root/bin/python" - "$archive_path" "$ollama_root" <<'PY'
import sys
import tarfile
import zstandard
with open(sys.argv[1], 'rb') as source:
    with zstandard.ZstdDecompressor().stream_reader(source) as decoded:
        with tarfile.open(fileobj=decoded, mode='r|') as archive:
            archive.extractall(sys.argv[2], filter='data')
PY
    rm "$archive_path"
fi
export PATH="$ollama_root/bin:$PATH"
export LD_LIBRARY_PATH="$ollama_root/lib/ollama:${LD_LIBRARY_PATH:-}"
ollama --version
case "$(ollama --version 2>&1)" in
    *"$ollama_version"*) ;;
    *) echo "Expected Ollama $ollama_version; inspect $ollama_root before changing it." >&2; exit 1 ;;
esac
"$venv_root/bin/python" -m pip install --no-deps --no-build-isolation -e "$project_root"
"$venv_root/bin/python" -m pip check
"$venv_root/bin/python" -m pip freeze --all >artifacts/environment.freeze.txt
sha256sum "$ollama_root/bin/ollama" >artifacts/ollama.sha256
"$venv_root/bin/python" -m unittest discover -s tests -v
if [[ "${FINANCEBENCH_WORKERS:-1}" == 1 ]]; then
    bash scripts/start_ollama.sh artifacts
    "$venv_root/bin/python" -m financebench_rag.cli preflight
fi
