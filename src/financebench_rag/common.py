"""Artifact IO and deterministic fingerprints; no model dependencies."""

import hashlib
import json
import shutil
import tempfile
from contextlib import nullcontext
from pathlib import Path
from zipfile import ZipFile


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def restore_index_bundle(bundle_dir, destination):
    """Restore a published Chroma archive after checking its complete file manifest."""
    bundle_dir, destination = Path(bundle_dir), Path(destination)
    bundle = read_json(bundle_dir / "index-bundle.json")
    key, manifest = bundle["fingerprint"], bundle["manifest"]
    if fingerprint(manifest["specification"]) != key:
        raise ValueError("Index specification fingerprint mismatch")
    size = manifest["specification"]["chunk_words"]
    archive_path = bundle_dir / f"financebench-index-{size}.zip"
    expanded = bundle_dir / f"financebench-index-{size}"
    has_archive = archive_path.is_file()
    if has_archive and file_hash(archive_path) != bundle["archive_sha256"]:
        raise ValueError("Index archive checksum mismatch")
    if not has_archive and not expanded.is_dir():
        raise ValueError("Index archive or Kaggle-expanded directory is missing")
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / key
    if target.exists():
        if read_json(target / "complete.json") != manifest:
            raise ValueError("Existing index has a different manifest")
        return target
    with tempfile.TemporaryDirectory(dir=destination, prefix="restore-") as temporary:
        temporary = Path(temporary)
        with (ZipFile(archive_path) if has_archive else nullcontext()) as archive:
            names = archive.namelist() if archive else [str(p.relative_to(expanded)) for p in expanded.rglob("*") if p.is_file()]
            if set(names) != set(bundle["file_sha256"]) or len(names) != len(set(names)):
                raise ValueError("Index archive file list mismatch")
            for name in names:
                path = Path(name)
                if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != key:
                    raise ValueError("Unsafe index archive path")
            if archive:
                archive.extractall(temporary)
            else:
                # Kaggle expands dataset zip files while retaining their original contents.
                shutil.copytree(expanded / key, temporary / key)
        for name, expected in bundle["file_sha256"].items():
            if file_hash(temporary / name) != expected:
                raise ValueError(f"Index file checksum mismatch: {name}")
        if read_json(temporary / key / "complete.json") != manifest:
            raise ValueError("Index completion manifest mismatch")
        (temporary / key).replace(target)
    return target


def canonical_model_show(info):
    """Normalize unordered Ollama parameter listings without dropping values or template text."""
    info = dict(info)
    info.pop("modified_at", None)
    if isinstance(info.get("parameters"), str):
        info["parameters"] = "\n".join(sorted(info["parameters"].splitlines()))
    if isinstance(info.get("modelfile"), str):
        lines = info["modelfile"].splitlines(keepends=True)
        parameters = iter(sorted(line for line in lines if line.startswith("PARAMETER ")))
        info["modelfile"] = "".join(next(parameters) if line.startswith("PARAMETER ") else line for line in lines)
    return info


def prepare_worker_indices(source, cache, target):
    """Reuse one private writable index copy per worker across smoke and full runs."""
    source, cache, target = Path(source), Path(cache), Path(target)
    manifests = {p.parent.name: read_json(p) for p in source.glob('*/complete.json')}
    if not manifests:
        raise ValueError('No complete source indices')
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='index-copy-', dir=cache.parent) as temporary:
            staged = Path(temporary) / 'indices'
            shutil.copytree(source, staged)
            staged.rename(cache)
    if {p.parent.name: read_json(p) for p in cache.glob('*/complete.json')} != manifests:
        raise ValueError('Worker index cache differs from source manifests')
    if target.is_symlink():
        if target.resolve() != cache.resolve():
            raise ValueError('Worker index link points to a different cache')
    elif target.exists():
        raise ValueError('Worker indices already exist outside the private cache; use fresh artifacts')
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(cache.resolve(), target_is_directory=True)
    return cache
