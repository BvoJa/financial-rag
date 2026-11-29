"""Stage a fresh full evaluation using the two published index datasets."""

import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "scripts/package.py")], check=True)
    source = (root / "dist/financebench-local-rag.zip").read_bytes()
    payload = base64.b64encode(source).decode()
    digest = hashlib.sha256(source).hexdigest()
    notebook = json.loads((root / "notebooks/financebench_kaggle.ipynb").read_text())
    bootstrap = f'''from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from io import BytesIO
import base64, hashlib, json, os, subprocess, sys

source = base64.b64decode({payload!r})
assert hashlib.sha256(source).hexdigest() == {digest!r}
Path('/kaggle/working/financebench-local-rag.zip').write_bytes(source)
with ZipFile(BytesIO(source)) as archive:
    archive.extractall('/kaggle/working')
project = Path('/kaggle/working/financebench-local-rag')
os.chdir(project)
corpus = list(Path('/kaggle/input').rglob('financebench-data.zip'))
assert len(corpus) == 1, 'Attach the complete FinanceBench corpus assets'
with ZipFile(corpus[0]) as archive:
    archive.extractall(project)
sys.path.insert(0, str(project / 'src'))
from financebench_rag.common import restore_index_bundle
bundles = list(Path('/kaggle/input').rglob('index-bundle.json'))
assert len(bundles) == 2, 'Both published index datasets are required; do not rebuild embeddings'
seen = set()
for path in bundles:
    bundle = json.loads(path.read_text())
    words = bundle['manifest']['specification']['chunk_words']
    assert words not in seen, 'Duplicate index dataset'
    seen.add(words)
    destination = restore_index_bundle(path.parent, project / 'artifacts' / 'indices')
    print('Restored verified index', words, bundle['manifest']['chunk_count'], destination, flush=True)
assert seen == {{250, 500}}
'''
    notebook["cells"][1]["source"] = bootstrap.splitlines(keepends=True)
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"restart cell {index}", "exec")
    destination = root / "deploy" / "restart"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "financebench.ipynb").write_text(json.dumps(notebook, indent=2) + "\n")
    metadata = {"id": "lhgbao/financebench-local-rag-reuse", "title": "FinanceBench Local RAG Reuse",
                "code_file": "financebench.ipynb", "language": "python", "kernel_type": "notebook",
                "is_private": True, "enable_gpu": True, "enable_internet": True,
                "machine_shape": "NvidiaTeslaT4",
                "dataset_sources": ["lhgbao/financebench-qwen3-index-250-words",
                                    "lhgbao/financebench-qwen3-index-500-words"],
                "competition_sources": [], "kernel_sources": ["lhgbao/financebench-local-rag-assets"]}
    (destination / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("Prepared two-GPU BGE evaluation using both existing index datasets", digest)


if __name__ == "__main__":
    main()
