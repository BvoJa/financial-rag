# Financial Document Question Answering with RAG

Ask a financial report a question, get a short answer and the PDF page it came from. Local RAG over
the 84 PDFs referenced by FinanceBench — retrieval, reranking and generation all run on the machine,
with no external LLM API.

## Pipeline

```mermaid
flowchart LR
  A[84 FinanceBench PDFs] --> B[PyMuPDF: text per page]
  B --> C[Page-local chunks: 250/500 words, 50 overlap]
  C --> D[qwen3-embedding:0.6b via Ollama]
  D --> E[(Chroma, cosine)]
  Q[Question] --> F[Dense top 30]
  E --> F
  F --> G[BM25 top 30 + RRF - hybrid branch]
  G --> H[BAAI/bge-reranker-v2-m3, FP16 CUDA]
  H --> I[Up to 6 chunks, 16k token budget]
  I --> J[qwen3.5:4b, JSON answer]
  J --> K[[S1] resolved to doc, page, URL]
```

Offline: parse each physical page, audit page alignment, chunk without crossing page boundaries,
embed once, persist the index with a fingerprint (corpus hash, model, chunk size, overlap, metric).
Online: embed the question with a retrieval instruction, retrieve, rerank, build a bounded context,
generate, resolve citations. Every chunk carries `doc_id` and `page_index`, which is what makes
page-level sources and evidence-page scoring possible.

## Stack

| Layer | Choice |
|---|---|
| Embeddings | `qwen3-embedding:0.6b` via Ollama, instruction prepended to queries |
| Vector store | ChromaDB, `hnsw:space = cosine`, persistent |
| Keyword + fusion | Okapi BM25 (`k1=1.5`, `b=0.75`), RRF `sum(1/(60+rank))`, 30 candidates kept |
| Reranker | `BAAI/bge-reranker-v2-m3`, FP16, token-safe 512-token windows with max pooling |
| Generator | `qwen3.5:4b` via Ollama, temperature 0, seed 42, JSON-schema output |

A 500-word chunk can exceed the reranker's 512-token limit, so windows are scored instead of the
chunk being truncated.

## Results

150 questions, same corpus, generator and context budget. Latency is warm-query end-to-end,
excluding indexing, warmup and grading.

| Metric | Dense 500/corpus/BGE | Dense + BM25 + RRF |
|---|---:|---:|
| Predictions generated | 149/150 | 149/150 |
| Hit@6 after rerank | 63.33% | 65.33% |
| Evidence-page Hit@10 | 72.00% | 70.00% |
| MRR@10 | 0.4361 | 0.4120 |
| Mean end-to-end latency | 8.13 s | 8.20 s |
| Answer correctness | 39.3% (59/150) | 38.7% (58/150) |

* **Hit@10 = 72%** means 108/150 questions had a gold page in the top ten chunks — not that 72% of
  answers are right.
* **Correctness = 39.3%** is one Codex review pass with saved criteria, not a human panel or an
  official FinanceBench score. The one-question gap is not significant (McNemar p = 1.0).
* Hybrid buys two points of Hit@6 and loses Hit@10, Recall and MRR here: fusion reshuffles the
  candidate set rather than only adding evidence.

The larger matrix is 2 chunk sizes × 2 scopes × rerank on/off over the same questions, with
document-aware retrieval labelled as an oracle condition (it filters by gold `doc_id`).

## Layout

```
src/financebench_rag/   parsing, chunking, index, runtime, pipeline, hybrid, metrics,
                        evaluate (8-variant matrix, sharding), report, ragas_eval, cli
docs/EVALUATION.md      population, latency boundaries, ablation protocol, hybrid study
notebooks/  scripts/    Kaggle run on two T4s, setup and packaging
tests/                  chunking, page mapping, metrics, hybrid, failure accounting
```

## Quick start

Python 3.11.8–3.13, [Ollama](https://ollama.com) on `127.0.0.1:11434` (override with `OLLAMA_URL`),
a CUDA GPU for the FP16 reranker.

```bash
ollama pull qwen3-embedding:0.6b && ollama pull qwen3.5:4b
pip install -e . && pytest -q

financebench-rag prepare          # 150 questions + referenced PDFs, then page audit
financebench-rag preflight        # GPU check, model identity, warmup
financebench-rag ask "What was 3M's FY2022 capital expenditure?"

financebench-rag run --chunk-size 500 --scope corpus --rerank on
financebench-rag report
```

`--shard-index/--shard-count` splits questions across workers; `--limit` makes a labelled smoke run
that is never reported as a benchmark. A run only counts as complete when questions, provenance and
alignment checks all match — failures stay in the denominator.

## Limitations

* Text extraction only: no OCR or table-structure recovery, so scanned or multi-column pages can lose
  the row/column relation a question depends on.
* The corpus is the 84 PDFs these questions reference, not an arbitrary financial corpus.
* Citations are validated for existence, not for entailment — a real `[S1]` can support a wrong claim.
* PDF text is untrusted input; a prompt line is not a sandbox for real users.

Protocol details: [`docs/EVALUATION.md`](docs/EVALUATION.md).
