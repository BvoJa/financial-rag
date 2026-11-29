"""PyMuPDF extraction into LangChain Documents; preserve physical PDF indices."""

import json
from pathlib import Path

import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import TextSplitter

from .common import file_hash, read_json, read_jsonl, write_json
from .data import verify_data
from .text import audit_alignment, words_with_spans


class WordTextSplitter(TextSplitter):
    def split_text(self, text):
        return [part["text"] for part in words_with_spans(text, self._chunk_size, self._chunk_overlap)]

    def split_documents(self, documents):
        chunks = []
        for document in documents:
            for part in words_with_spans(document.page_content, self._chunk_size, self._chunk_overlap):
                text = part.pop("text")
                metadata = {**document.metadata, **part}
                metadata["chunk_id"] = f"{metadata['doc_id']}:{metadata['page_index']}:{part['word_start']}:{self._chunk_size}"
                chunks.append(Document(page_content=text, metadata=metadata))
        return chunks


def parse(root, waivers_path=None):
    root = Path(root)
    questions, manifest = verify_data(root)
    pages_path = root / "pages.jsonl"
    provenance = {"manifest_sha256": file_hash(root / "manifest.json"),
                  "pymupdf_version": pymupdf.VersionBind, "sort": False, "schema": 1}
    stamp = root / "pages_manifest.json"
    if stamp.exists():
        saved = read_json(stamp)
        if saved["provenance"] != provenance or saved["sha256"] != file_hash(pages_path):
            raise ValueError("Parsed corpus changed; use a new data directory")
    else:
        temporary = pages_path.with_suffix(".tmp")
        with temporary.open("w") as stream:
            for name, item in manifest["documents"].items():
                path = root / "pdfs" / f"{name}.pdf"
                with pymupdf.open(path) as pdf:
                    if pdf.needs_pass:
                        raise ValueError(f"Encrypted PDF: {name}")
                    for index, page in enumerate(pdf):
                        # Keep the PDF's extraction order for financial tables and the alignment audit.
                        record = {"text": page.get_text("text", sort=False), "metadata": {
                            "doc_id": name, "page_index": index, "page_number": index + 1,
                            "page_label": page.get_label() or "", "source": item["source"],
                            "pdf_path": str(path.resolve()), "pdf_sha256": item["sha256"],
                            **{key: item[key] for key in ("company", "doc_period", "doc_type") if item.get(key) is not None},
                        }}
                        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        temporary.replace(pages_path)
        write_json(stamp, {"provenance": provenance, "sha256": file_hash(pages_path)})
    pages = read_jsonl(pages_path)
    audit = audit_alignment(questions, pages, waivers=read_json(waivers_path) if waivers_path else None)
    write_json(root / "alignment.json", {"threshold": 0.7, "records": audit,
                                        "passed": all(r["passed"] for r in audit)})
    if not all(r["passed"] for r in audit):
        raise ValueError("Evidence alignment failed. Inspect data/alignment.json; never guess a page offset.")
    print(f"Parsed {len(pages)} physical pages; audited {len(audit)} evidence records", flush=True)
    return [Document(page_content=p["text"], metadata=p["metadata"]) for p in pages]
