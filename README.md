# Financial Document Question Answering with RAG

Ask a financial report a question and get back a short answer plus the PDF page it came from.
Local Retrieval-Augmented Generation over the 84 PDFs referenced by FinanceBench — embeddings,
reranking and generation all run on the machine, with no external LLM API in the loop.

```
Question  →  retrieve passages  →  rerank  →  generate with [S1] cites  →  page-level source links
```

## The problem

The answer to "what did capital expenditure come to in FY2022?" lives on one page of one filing,
surrounded by hundreds of pages of tables. Pasting the whole corpus into a prompt is expensive and
makes the model lose the exact figure, and fine-tuning bakes stale numbers into the weights. RAG
keeps the documents outside the model: it retrieves the few relevant passages first, then generates
an answer that is grounded in them and traceable to a page.

Answering well is stricter than retrieving well — the right company, fiscal period, unit, the exact
number, the right arithmetic, and the page that supports it. The evaluation below keeps those two
questions separate, which is why retrieval hit rate and answer correctness differ by a lot.

## Pipeline

```mermaid
flowchart TD
  A[84 FinanceBench PDFs] --> B[PyMuPDF: text per physical page]
  B --> C[Page-local chunks: 250 or 500 words, 50 overlap]
  C --> D[qwen3-embedding:0.6b via Ollama]
  D --> E[Chroma persistent index, cosine]
  Q[Question] --> F[Query embedding with retrieval instruction]
  F --> E
  E --> G[Dense top 30]
  Q --> H[BM25 top 30 - hybrid branch only]
  G --> I[Dense list or RRF fusion]
  H --> I
  I --> J[BAAI/bge-reranker-v2-m3, FP16 CUDA]
  J --> K[Up to 6 chunks inside a 16,384-token budget]
  K --> L[qwen3.5:4b, temperature 0, JSON schema]
  L --> M[answer + abstained flag]
  M --> N[S1..S6 resolved to doc, page number and PDF URL]
```

* **Offline:** download questions and PDFs, parse each physical page, audit page alignment, chunk,
  embed the chunks once, persist the index with a fingerprint (corpus hash, embedding model, chunk
  size, overlap, instruction, distance metric) so a stale index is never reused silently.
* **Online:** embed the question, retrieve, rerank, build a bounded context, generate a JSON answer,
  resolve the citations the model wrote.

Chunks never cross a page boundary, so every retrieved passage already carries `doc_id`,
`page_index` and a display page number. That is what makes page-level citations possible and what
makes evidence-page scoring unambiguous.

## Stack

| Layer | Choice |
|---|---|
| Orchestration | LangChain (`langchain-core`, `langchain-ollama`, `langchain-chroma`) |
| Embeddings | `qwen3-embedding:0.6b` served by Ollama, retrieval instruction prepended to queries |
| Vector store | ChromaDB, `hnsw:space = cosine`, persistent |
| Keyword retrieval | Okapi BM25 (`k1=1.5`, `b=0.75`) over the same chunks, NFKC + casefold preprocessing |
| Fusion | Reciprocal Rank Fusion, `sum(1/(60+rank))`, deduplicated, 30 candidates kept |
| Reranker | `BAAI/bge-reranker-v2-m3`, FP16 on CUDA, token-safe 512-token windows, max pooling |
| Generator | `qwen3.5:4b` via Ollama, temperature 0, seed 42, JSON-schema structured output |
| Parsing | PyMuPDF |
| Evaluation | Custom retrieval metrics + Ragas judge (optional extra) |

A 500-word chunk is not necessarily under the reranker's 512-token limit. The reranker therefore
scores overlapping token windows and keeps the highest window score per chunk, instead of
truncating the chunk and losing the tail.

## Results

150 FinanceBench questions, same corpus, same generator, same context budget. Latency is warm-query
end-to-end and excludes indexing, warmup and grading.

| Metric (150 questions) | Dense 500/corpus/BGE | Dense + BM25 + RRF, 500/corpus/BGE |
|---|---:|---:|
| Predictions generated | 149/150 | 149/150 |
| Candidate Hit@30 | 78.67% | 76.00% |
| Hit@6 after rerank | 63.33% | 65.33% |
| Evidence-page Hit@10 | 72.00% | 70.00% |
| Evidence-page Recall@10 | 68.56% | 67.00% |
| MRR@10 | 0.4361 | 0.4120 |
| Mean end-to-end latency | 8.13 s | 8.20 s |
| Answer correctness | 39.3% (59/150) | 38.7% (58/150) |

Reading these honestly:

* **Hit@10 = 72%** means 108 of 150 questions had at least one gold page inside the top ten
  chunks. It is not a claim that 72% of answers are right.
* **Correctness = 39.3%** is one Codex review pass over exported question/answer/gold/evidence with
  saved criteria — not a human panel and not an official FinanceBench score. The four-question
  difference between the two columns is not significant (McNemar p = 1.0).
* Hybrid search buys two points of Hit@6 and loses Hit@10, Recall and MRR in this run. Adding a
  retriever is not free: RRF reshuffles the candidate set rather than only adding evidence.

The full matrix is 2 chunk sizes × 2 scopes × rerank on/off = 8 variants over the same question set,
with document-aware retrieval explicitly labelled as an oracle condition (it filters by the gold
`doc_id`, so it measures "find the passage given the right report", not end-to-end search).

## Repository layout

```
src/financebench_rag/
  data.py            download questions + PDFs, verify the corpus
  parsing.py         page extraction, alignment audit, chunk metadata
  text.py            word-window chunking with overlap and offsets
  index.py           index specification, fingerprinting, reuse checks
  runtime.py         Ollama models, token budget, structured generation
  pipeline.py        retrieval, BGE reranking windows, context, citation resolution
  hybrid.py          BM25, RRF, financial tokenization
  metrics.py         Hit@k, Recall@k, MRR, text-evidence coverage
  evaluate.py        eight-variant matrix, sharding, resource sampling
  report.py          aggregation and Markdown/JSON reports
  ragas_eval.py      optional Ragas + Gemini judging of saved predictions
  cli.py             prepare / preflight / run / report / ragas / ask
docs/EVALUATION.md   population, latency boundaries, ablation protocol, hybrid study
notebooks/           Kaggle run of the matrix on two T4s
scripts/             Kaggle setup, Ollama startup, packaging
tests/               chunking, page mapping, metrics, hybrid, failure accounting
```

## Quick start

Prerequisites: Python 3.11.8–3.13, [Ollama](https://ollama.com) reachable at
`http://127.0.0.1:11434` (override with `OLLAMA_URL`), a CUDA GPU for the FP16 reranker, and
internet access for the first model and tokenizer download.

```bash
ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:4b

pip install -e .                 # dependencies come from requirements.txt
pytest -q

financebench-rag prepare         # 150 questions + referenced PDFs, then page audit
financebench-rag preflight       # GPU check, model identity, warm both models
financebench-rag ask "What was the FY2022 capital expenditure of 3M?"
```

Run the benchmark matrix (or a single cell of it):

```bash
financebench-rag run --chunk-size 500 --scope corpus --rerank on
financebench-rag report --run-dir artifacts/evaluation
```

Each `run` saves predictions, per-stage timings, resource samples and a manifest; the report refuses
to label a run complete when questions, provenance or alignment checks are missing. `--shard-index`
/ `--shard-count` split the question set across independent workers. `--limit` produces a labelled
smoke run that is never reported as a benchmark.

## Design notes worth knowing

* **Latency is defined, not implied.** It covers query embedding, retrieval, reranking, context
  selection, generation and citation resolution. Index build, warmup, grading and dataset prep sit
  outside it.
* **Failures stay in the denominator.** A failed generation is an error, not a missing row; the
  predictions-generated count always travels with the aggregate.
* **Citations are checked for validity, not support.** Resolving `[S1]` to a real page proves the
  reference exists; it does not prove the sentence is entailed by that page.
* **PDF text is untrusted data.** The prompt says so, but a prompt line is not a sandbox — this
  would need document-level access control and injection testing before serving real users.

## Limitations

* Text extraction only: no OCR, no table structure recovery, no layout model. Scanned PDFs and
  multi-column tables can lose the row/column relationship that the question depends on.
* The corpus is the 84 PDFs referenced by the 150 questions, so results do not describe search over
  an arbitrary financial corpus.
* Answer correctness comes from a single LLM-judge pass; independent human review would be needed
  before quoting it as a benchmark score.
* Two T4 workers raise throughput across the workload; they do not make a single query faster.

See [`docs/EVALUATION.md`](docs/EVALUATION.md) for the full protocol, timing boundaries and the
paired dense-vs-hybrid study.
