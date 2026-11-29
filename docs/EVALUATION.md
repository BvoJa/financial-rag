# Evaluation protocol

## Population and isolation

The population is exactly the 150 unique IDs in the pinned public FinanceBench JSONL. `train` is the dataset's published split name; this project does not train or tune on it. No question is dropped because its evidence is difficult to retrieve. The corpus contains every page from every unique referenced PDF. The manifest reports the actual number of documents rather than hard-coding an assumed count.

Document-aware retrieval filters Chroma to `question.doc_name`. This is an oracle document-selection condition and is reported separately. Corpus-wide retrieval applies no document, company, year, or gold-evidence filter. Neither condition embeds gold answers, evidence strings, question-answer pairs, or document labels derived from gold pages.

The answer generator sees the question and retrieved PDF text only. Gold answers and evidence enter a separate evaluation path after the timed prediction. Prompt instructions treat PDF text as untrusted data. All models are local: Ollama serves embeddings and generation, and BGE Reranker v2 M3 runs in FP16 on the assigned GPU.

## Extraction, chunking, and alignment

PyMuPDF `get_text("text", sort=False)` extracts each physical page. No OCR, layout reconstruction, table parser, or synthetic table text is introduced. This retains the requested scope but means scanned pages and unusual table reading orders can reduce performance. Blank pages retain their physical indices and produce no chunks.

Chunks contain exactly 250 or 500 whitespace-separated words except the last chunk of each page. Adjacent chunks overlap by 50 words. Chunks do not cross pages or documents. They preserve original substrings and exact character and word offsets. Metadata includes document ID, zero-based physical page, one-based display page, PDF page label, original source URL, file path, PDF hash, and available company/period/document type.

All evidence records are checked against their zero-based annotated page. The audit uses NFKC-normalized, case-folded alphanumeric token multiset containment, removing thousands separators. An identical ordered alphanumeric sequence also scores 1 when extraction has removed spaces inside table labels. This requires full sequence equality, not a matching substring or a weaker threshold. A 0.70 threshold accommodates other extraction punctuation differences. Nearby offsets from -2 to +2 are diagnostic only. No offset correction is performed. A reviewed waiver records a textual explanation and does not change the gold page. A missing physical page cannot be waived.

## Retrieval metrics

Let a retrieved chunk's page key be `(doc_id, page_index)`. Let `G` be the set of distinct gold page keys for one question. A matching page number in a different document is never relevant. The top-K list contains ranked chunks, without page deduplication; duplicate chunks on the same page can consume ranks but cannot inflate page recall.

- **Hit@K:** 1 when at least one of the first K chunks has a key in `G`, otherwise 0.
- **Evidence Recall@K:** the number of distinct gold page keys among the first K chunks divided by `|G|`.
- **MRR@10:** reciprocal of the first relevant chunk's one-based rank if the rank is at most 10, otherwise 0.
- **Text Evidence Recall@K:** fraction of annotated evidence records for which retrieved text on the exact gold page covers at least 80% of the snippet's normalized token multiset, including the identical-sequence normalization above. Character offsets merge overlapping chunks before containment is computed. This measures supplied snippet coverage, not semantic entailment.

Hit and both recall metrics are computed at K = 1, 5, 10. Scores are macro-averaged across questions. The primary evidence recall is page-level and is explicitly distinct from snippet coverage. Text containment is insensitive to word order and can miss equivalent text or match repeated vocabulary; it is a diagnostic rather than a substitute for page recall.

Each result stores dense top-30 metrics, final reranked top-30 metrics, and generation-context metrics. Reranking OFF retains dense order. Reranking ON scores all 30 candidates. The configured 512-token inference window is enforced using the actual reranker tokenizer. A long chunk is scored through overlapping subwindows and assigned its maximum window score; it retains its original chunk ID, metadata and complete text. Ties retain dense order. This avoids silently ignoring the tail of a 500-word chunk. Max pooling can favor chunks with more windows, a fixed property of this reranking method across the ablation.

Generation uses at most six final chunks, preserving ranking. The official Qwen3.5 tokenizer counts prompt content with a conservative 256-token chat-template reserve and 1,024 output-token reserve inside a 16,384-token context. Whole chunks are dropped from the tail if necessary. A query fails if no chunk fits. Rubric and grade calls reserve 4,096 output tokens inside the same context limit. All structured prompts include their response schemas. Gold rubric extraction sees the question and gold answer only; the correctness judge also sees supporting evidence. Grade prompts exceeding the context budget fail explicitly rather than silently dropping evidence. Generation truncation or invalid structured JSON also produces an error row.

## Answer correctness

The local judge receives the question, gold answer, supporting evidence snippets, and the generated answer. It labels the answer `correct`, `incorrect`, or `ungradable`, with a saved reason. Correctness requires all requested parts and no material contradiction or unsupported claim. The reported automatic correctness is `correct / all questions`; abstentions and ungradable cases contribute zero. Ungradable and error counts are reported separately.

This uses the same 4B model as generation. Shared model biases, evaluation prompt sensitivity, and limited numerical reasoning can affect its labels. The result is named `answer_correctness_local_judge`; it is not presented as an official FinanceBench score. `review.csv` and the individual JSON evidence support human auditing. The generated CSV is an export; make a copy before recording human judgments.

Normalized exact match and token F1 are additional lexical diagnostics. They are not answer correctness. They include the generated answer text, so citations and explanatory calculations can reduce lexical scores.

## Numerical accuracy

One gold-only rubric is extracted and cached per question. It lists each required numerical conclusion with a target ID, label, literal value, unit, and exact gold-answer excerpt. The schema excludes fiscal years, source page numbers, incidental statistics, and intermediate operands. Qualitative answers can have an empty rubric. Gold targets must be literal numeric values found in their copied excerpts; unsupported extraction is a grading error. Numbers expressed only as words require manual rubric review and are not automatically converted.

A separate candidate-only extraction call receives target labels and units, with gold values hidden. Qualitative questions skip this call. The extractor preserves each candidate value and unit. One validation-guided retry is allowed for an invalid extraction; unresolved failures remain error rows. Python validates that every non-null value occurs literally in an excerpt copied from the candidate answer. An omitted target fails. Unknown or duplicate target IDs are errors. Semantic alignment and inferred units still depend on the local model; the saved rubric and excerpts must be reviewed.

Decimal arithmetic normalizes these units:

| Dimension | Accepted units | Base scale |
|---|---|---|
| USD | usd, usd_thousand, usd_million, usd_billion | 1, 1e3, 1e6, 1e9 |
| Ratio | fraction, percent | 1, 0.01 |
| Ratio change | percentage_points, basis_points | 0.01, 0.0001 |
| Time | days or years | Kept separate |
| Count | count | 1 |
| Multiple | multiple | 1 |

Dimensions must agree. Signs are preserved, including accounting parentheses. A percent level cannot match a percentage-point change. No arbitrary factor of 100 or 1,000 is accepted without an explicitly compatible unit. A match requires:

```text
abs(predicted_base - gold_base) <= max(abs(gold_base) * 0.01, 0.000001)
```

**Numerical Accuracy** is 1 only when every required numeric target matches; it is averaged over numerically eligible, graded questions. **Numeric Target Recall** is the fraction of required targets matched, macro-averaged over those questions. Eligible count is reported. With no numeric rubric the metric is null, not an automatic pass. Any incomplete run's numerical aggregate is provisional because unknown rubrics cannot be counted as non-numerical. Material extra or contradictory numerical claims remain the correctness judge's responsibility.

## Efficiency and paired ablations

The full matrix uses chunk sizes 250/500 words, BGE reranking OFF/ON, and document/corpus scope. All eight variants see the same question IDs. Questions are shuffled with seed 42; variant order is deterministically shuffled per question to reduce systematic ordering effects. Temperature is zero and model seed is 42. GPU kernels, Chroma's approximate search, backend versions, and caches can still affect reproducibility.

Warmup loads and exercises both Ollama models and the reranker before predictions. The model cache retains two models, preventing intentional per-query model swaps. Warmup measurements are saved separately. Each worker runs warm-model sequential inference on its own T4; two workers run concurrently on disjoint question shards; Ollama prompt/KV caching is not disabled, so cache reuse can affect timing. Index opening/building is outside query latency and has its own timing/resource artifact.

- **Dense retrieval:** query instruction formatting, local embedding, Chroma similarity query, and rank annotation.
- **Reranking:** token-window construction, BGE FP16 inference and chunk aggregation.
- **Retrieval:** dense retrieval plus reranking.
- **Generation:** local structured LLM call and response parsing.
- **End to end:** retrieval orchestration, prompt/context selection, generation and citation resolution.

Dataset preparation, indexing, gold-rubric extraction, correctness judging, grading IO and resource-monitor initialization/finalization are excluded from end-to-end latency. Each latency has mean, p50 and p95 in seconds; quantiles use linear interpolation. Failed prediction calls do not provide successful-query timings and remain counted as errors. Prediction counts accompany aggregates. Successful predictions retained after a judge failure keep their original timings on resume.

RAM is the sum of RSS across Python and Ollama process trees, deduplicated by PID. Shared pages may still be counted twice. VRAM is each GPU's device-wide `memory.used`, including other device users, sampled through `nvidia-smi`. Sampling every 0.5 seconds, with boundary samples, estimates peaks and can miss shorter transients. This monitoring adds some overhead. It is not an allocator-level exact maximum or incremental memory above baseline. GPU readings include already-resident model weights. Run on an otherwise idle Kaggle GPU and retain hardware/driver records.

Reports expose each variant's query peak, as well as per-index and warmup peaks. Missing monitoring, failed calls, changed provenance, missing questions, and alignment failures prevent a run from being labeled complete. Partial and smoke results are visibly labeled. Benchmark numbers are generated only from actual saved prediction records.

## Two-GPU execution

The notebook uses two independent Ollama servers, ports 11434 and 11435, with one CUDA-visible T4 per worker. Each worker loads its own local generator, embedder, FP16 BGE model, and private Chroma copies. Model files may share disk cache, but GPU inference and mutable Chroma state do not share processes.

Questions are shuffled with seed 42 before modulo-two partitioning. Each worker handles 75 questions, preserving all eight variants per question. Variant order uses the original global question index, so sharding does not change it. Merge rejects mismatched code/model/data/settings, duplicate shards, overlapping question IDs, and results assigned to the wrong worker. Missing rows and grading failures remain visible in merged reports. Only all 150 questions across all eight variants can satisfy the notebook's full-benchmark assertions.

Historical FlashRank checkpoints remain unchanged and must not be merged with BGE outputs. Both existing embedding indices are reused without changing their specifications. BGE scores token-safe overlapping 512-token windows in batches of four, using max pooling and stable dense-order tie breaking. The model revision and actual downloaded file hashes are recorded.

Query timing measures latency under concurrent load, not speedup. `parallel-execution.json` records wall time including server startup, warmup and grading. Compare that with the same workload on one worker before claiming throughput improvement. Per-query RAM covers its own worker and Ollama process tree; it is not total two-worker RAM. Device-wide VRAM readings include both GPUs, so do not sum repeated device peaks across rows or workers.

## Paired hybrid study (500 words, BGE, corpus only)

The dedicated hybrid notebook compares a fresh dense control with dense+BM25+RRF on all 150 questions. Each branch retrieves 30 chunks. Equal-weight RRF uses `sum(1/(60+rank))`, deduplicates by chunk ID, and keeps 30 fused candidates. BGE reranks all 30, then generation uses up to six. Dense control directly reranks dense top 30. Query text alone drives both retrieval branches. BM25 uses the same 18,501 page-local chunks, metadata and corpus as the saved dense index, with Okapi `k1=1.5`, `b=0.75`. Shared preprocessing applies NFKC, case folding, word/decimal tokenization and thousands-comma removal; it does not stem or remove stopwords. BM25 index construction is offline and reported separately from retrieval latency.

Two T4 workers partition questions, with both methods run on each question in deterministic randomized order. Retrieval stages, pre-BGE candidate Hit@30, post-BGE Hit@6, full retrieval metrics, generation, query E2E timings, resource samples and per-stage output lists are saved. Latency excludes offline construction, scoring/evaluation bookkeeping and checkpoint writes. Generation failures preserve already retrieved candidates and metrics. No failing local numerical judge gates this study: answer quality is pending direct Codex review of exported question, answer, gold and evidence, using the same review criteria for both methods. Historic version-5 metrics and its 40% Codex correctness remain a separately labeled reference, not a substitute for the paired control.
