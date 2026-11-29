# Financial Document Question Answering with RAG

Local Retrieval-Augmented Generation (RAG) pipeline for answering questions over 84 financial PDFs (FinanceBench) with page-level citations.

## Key Features
- **Local Stack**: LangChain + Ollama (`Qwen3` embeddings, `Qwen3.5-4B` generation) + ChromaDB + PyTorch `BGE` cross-encoder reranking.
- **Controlled Ablation**: Evaluates chunk sizes (250 vs. 500 words), document-aware (oracle) vs. corpus-wide retrieval, and BGE reranking.
- **Page-Level Citations**: Maps generated source IDs back to PDF document and page metadata.

## Results (150 FinanceBench Questions, Corpus-Wide + BGE, 500-word chunks)
- **Evidence-page Hit@10**: `72.0%`
- **Answer Correctness**: `39.3%`
- **Mean End-to-End Latency**: `8.13s`

## Quick Start
```bash
pip install -r requirements.txt
pytest -q
```
