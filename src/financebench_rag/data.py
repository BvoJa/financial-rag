"""Download only dataset records and PDF assets, never upstream implementation code."""

import json
import re
import shutil
import time
import urllib.request
from pathlib import Path

from .common import file_hash, read_json, read_jsonl, write_json

DATASET_REVISION = "e04404e3a97f69f79c14d42f24981a1c9c3bcd18"
DATASET_URL = f"https://huggingface.co/datasets/PatronusAI/financebench/resolve/{DATASET_REVISION}/financebench_merged.jsonl"


def download(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "financebench-local-rag/0.1"})
            with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
            temporary.replace(destination)
            return
        except (OSError, TimeoutError):
            temporary.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def validate_questions(rows):
    if len(rows) != 150 or len({r["financebench_id"] for r in rows}) != 150:
        raise ValueError("Expected exactly 150 unique public FinanceBench questions")
    for row in rows:
        if not re.fullmatch(r"financebench_id_\d{5}", row["financebench_id"]):
            raise ValueError(f"Invalid FinanceBench ID: {row['financebench_id']!r}")
        for key in ("question", "answer", "doc_name", "doc_link", "evidence"):
            if not row.get(key):
                raise ValueError(f"Missing {key}: {row['financebench_id']}")
        for name in [row["doc_name"], *(e["doc_name"] for e in row["evidence"])]:
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in {".", ".."}:
                raise ValueError(f"Unsafe document ID: {name!r}")
        for evidence in row["evidence"]:
            page = evidence["evidence_page_num"]
            if type(page) is not int or page < 0 or not evidence.get("evidence_text"):
                raise ValueError(f"Invalid evidence: {row['financebench_id']}")
    return rows


def verify_data(root):
    root = Path(root)
    manifest = read_json(root / "manifest.json")
    if file_hash(root / "questions.jsonl") != manifest["questions_sha256"]:
        raise ValueError("Questions checksum changed; use a new data directory")
    rows = validate_questions(read_jsonl(root / "questions.jsonl"))
    expected = {r["doc_name"] for r in rows} | {e["doc_name"] for r in rows for e in r["evidence"]}
    if expected != set(manifest["documents"]):
        raise ValueError("Document manifest does not cover the evaluation corpus")
    for name, item in manifest["documents"].items():
        if file_hash(root / "pdfs" / f"{name}.pdf") != item["sha256"]:
            raise ValueError(f"PDF checksum mismatch: {name}")
    return rows, manifest


def prepare(root, pdf_dir=None, pdf_revision=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists():
        return verify_data(root)
    questions_path = root / "questions.jsonl"
    if not questions_path.exists():
        download(DATASET_URL, questions_path)
    rows = validate_questions(read_jsonl(questions_path))
    names = sorted({r["doc_name"] for r in rows} | {e["doc_name"] for r in rows for e in r["evidence"]})
    # The dataset card points to this official mirror for the original PDF bytes.
    revision_path = root / "pdf_revision.json"
    if pdf_dir is None:
        if revision_path.exists():
            saved = read_json(revision_path)["revision"]
            if pdf_revision and pdf_revision != saved:
                raise ValueError("PDF revision changed; use a new data directory")
            pdf_revision = saved
        elif pdf_revision is None:
            request = urllib.request.Request(
                "https://api.github.com/repos/patronus-ai/financebench/commits/main",
                headers={"User-Agent": "financebench-local-rag/0.1"},
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                pdf_revision = json.load(response)["sha"]
        if not re.fullmatch(r"[0-9a-f]{40}", pdf_revision):
            raise ValueError("PDF revision must be an immutable 40-character commit SHA")
        write_json(revision_path, {"revision": pdf_revision})
    documents = {}
    links = {r["doc_name"]: r["doc_link"] for r in rows}
    metadata = {r["doc_name"]: {k: r[k] for k in ("company", "doc_period", "doc_type") if k in r}
                for r in rows}
    for index, name in enumerate(names, 1):
        destination = root / "pdfs" / f"{name}.pdf"
        destination.parent.mkdir(exist_ok=True)
        url = f"https://raw.githubusercontent.com/patronus-ai/financebench/{pdf_revision}/pdfs/{name}.pdf"
        if not destination.exists():
            if pdf_dir is not None:
                shutil.copyfile(Path(pdf_dir) / destination.name, destination)
            else:
                download(url, destination)
        with destination.open("rb") as stream:
            if b"%PDF-" not in stream.read(1024):
                raise ValueError(f"Not a PDF: {destination}")
        documents[name] = {"sha256": file_hash(destination), "source": links.get(name, url),
                           "download_url": url if pdf_dir is None else None, **metadata.get(name, {})}
        print(f"PDF {index}/{len(names)}: {name}", flush=True)
    write_json(root / "manifest.json", {
        "dataset_url": DATASET_URL, "dataset_revision": DATASET_REVISION,
        "questions_sha256": file_hash(questions_path), "pdf_revision": pdf_revision,
        "corpus": "all unique PDFs referenced by the 150 public questions and evidence",
        "documents": documents,
    })
    return verify_data(root)
