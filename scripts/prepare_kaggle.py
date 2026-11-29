"""Stage a private data-preparation notebook and its dependent T4 benchmark."""

import argparse
import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def notebook(cells):
    return {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {},
                       "outputs": [], "source": code.splitlines(keepends=True), "id": f"stage-{i}"}
                      for i, code in enumerate(cells)],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--owner", required=True)
    parser.add_argument("--directory", type=Path, default=Path("deploy"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "scripts/package.py")], check=True)
    source = (root / "dist/financebench-local-rag.zip").read_bytes()
    payload = base64.b64encode(source).decode()
    digest = hashlib.sha256(source).hexdigest()
    bootstrap = f'''from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import base64, hashlib, json, os, subprocess, sys, traceback

source = base64.b64decode({payload!r})
assert hashlib.sha256(source).hexdigest() == {digest!r}
source_archive = Path('/kaggle/working/financebench-local-rag.zip')
source_archive.write_bytes(source)
with ZipFile(source_archive) as archive:
    archive.extractall('/kaggle/working')
project = Path('/kaggle/working/financebench-local-rag')
os.chdir(project)
status = {{'state': 'running', 'source_sha256': {digest!r}, 'stage': 'dependencies'}}
try:
    environment = '/tmp/financebench-assets-venv'
    subprocess.run([sys.executable, '-m', 'venv', '--without-pip', environment], check=True)
    python = environment + '/bin/python'
    subprocess.run([sys.executable, '-m', 'pip', '--python', python, 'install',
                    'pip==25.3', 'setuptools==80.9.0', 'wheel==0.45.1'], check=True)
    subprocess.run([python, '-m', 'pip', 'install', '-r', 'requirements.txt'], check=True)
    subprocess.run([python, '-m', 'pip', 'install', '--no-deps', '--no-build-isolation', '-e', '.'], check=True)
    subprocess.run([python, '-m', 'pip', 'check'], check=True)
    with open('/kaggle/working/assets-environment.freeze.txt', 'w') as stream:
        subprocess.run([python, '-m', 'pip', 'freeze', '--all'], stdout=stream, check=True)
    status['stage'] = 'tests'
    subprocess.run([python, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], check=True)
    status['stage'] = 'corpus'
    subprocess.run([python, '-m', 'financebench_rag.cli', 'prepare'], check=True)
    manifest = json.loads(Path('data/manifest.json').read_text())
    status.update(state='complete', stage='complete', documents=len(manifest['documents']),
                  questions=sum(bool(line.strip()) for line in Path('data/questions.jsonl').read_text().splitlines()))
except Exception as exc:
    status.update(state='error', error=str(exc), traceback=traceback.format_exc())
    raise
finally:
    with ZipFile('/kaggle/working/financebench-data.zip', 'w', compression=ZIP_DEFLATED) as archive:
        for path in Path('data').rglob('*'):
            if path.is_file():
                archive.write(path, path)
    Path('/kaggle/working/assets-status.json').write_text(json.dumps(status, indent=2))
    print(json.dumps(status, indent=2))
'''
    assets = args.directory / "assets"
    gpu = args.directory / "gpu"
    for folder in (assets, gpu):
        folder.mkdir(parents=True, exist_ok=True)
    (assets / "prepare.ipynb").write_text(json.dumps(notebook([bootstrap]), indent=2) + "\n")
    (gpu / "financebench.ipynb").write_bytes((root / "notebooks/financebench_kaggle.ipynb").read_bytes())
    asset_id = f"{args.owner}/financebench-local-rag-assets"
    for folder, identifier, title, filename, use_gpu, sources in (
        (assets, asset_id, "FinanceBench Local RAG Assets", "prepare.ipynb", False, []),
        (gpu, f"{args.owner}/financebench-local-rag", "FinanceBench Local RAG", "financebench.ipynb", True, [asset_id]),
    ):
        metadata = {"id": identifier, "title": title, "code_file": filename, "language": "python",
                    "kernel_type": "notebook", "is_private": True, "enable_gpu": use_gpu,
                    "enable_internet": True, "dataset_sources": [], "competition_sources": [],
                    "kernel_sources": sources}
        if use_gpu:
            metadata["machine_shape"] = "NvidiaTeslaT4"
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Prepared private asset notebook: {asset_id}")
    print(f"Prepared private GPU notebook: {args.owner}/financebench-local-rag")


if __name__ == "__main__":
    main()
