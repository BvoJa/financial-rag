"""Persistent Chroma indices, isolated by corpus, model and chunking fingerprint."""

from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma

from .common import file_hash, fingerprint, read_json, write_json
from .parsing import WordTextSplitter
from .runtime import EMBED_MODEL, QUERY_INSTRUCTION, embeddings


def open_index(data_root, artifact_root, size, pages, identity, require_existing=False):
    specification = {"pages_sha256": file_hash(Path(data_root) / "pages.jsonl"),
                     "embedding_model": EMBED_MODEL,
                     "embedding_digest": identity["models"][EMBED_MODEL]["digest"],
                     "chunk_words": size, "overlap_words": 50,
                     "query_instruction": QUERY_INSTRUCTION, "distance": "cosine", "schema": 1}
    key = fingerprint(specification)
    directory = Path(artifact_root) / "indices" / key
    if require_existing and not (directory / "complete.json").is_file():
        raise ValueError(f"No compatible saved {size}-word index; refusing to rebuild document embeddings")
    directory.mkdir(parents=True, exist_ok=True)
    store = Chroma(collection_name="financial_reports", embedding_function=embeddings(),
                   client=chromadb.PersistentClient(path=str(directory), settings=Settings(anonymized_telemetry=False)),
                   collection_metadata={"hnsw:space": "cosine"})
    chunks = WordTextSplitter(chunk_size=size, chunk_overlap=50).split_documents(pages)
    stamp = directory / "complete.json"
    if stamp.exists():
        saved = read_json(stamp)
        if saved["specification"] != specification or store._collection.count() != len(chunks):
            raise ValueError("Index manifest/count mismatch; inspect the index before rebuilding")
        print(f"Reused {size}-word index: {len(chunks)} chunks; no document embedding calls", flush=True)
    else:
        for start in range(0, len(chunks), 16):
            batch = chunks[start:start + 16]
            store.add_documents(batch, ids=[d.metadata["chunk_id"] for d in batch])
            if start % 512 == 0:
                print(f"Index {size} words: {start + len(batch)}/{len(chunks)} chunks", flush=True)
        if store._collection.count() != len(chunks):
            raise ValueError("Index build incomplete")
        write_json(stamp, {"specification": specification, "chunk_count": len(chunks)})
    return store, {"fingerprint": key, "chunks": len(chunks), "specification": specification}
