"""Run the complete paired ablation matrix with per-question checkpoints."""

import importlib.metadata
import itertools
import random
import subprocess
import sys
import time
from pathlib import Path

import psutil
from ollama import Client

from .common import file_hash, fingerprint, read_json, write_json
from .data import verify_data
from .grading import get_rubric, grade_answer
from .index import open_index
from .metrics import lexical_scores, retrieval_metrics
from .parsing import parse
from .pipeline import (Answer, CANDIDATES, CONTEXT_K, BGEReranker, RERANK_MODEL,
                       build_answer_prompt, resolve_citations, retrieve)
from .report import report
from .resources import ResourceMonitor, gpu_memory
from .runtime import (EMBED_MODEL, EVAL_NUM_PREDICT, GEN_MODEL, NUM_CTX, NUM_PREDICT, OLLAMA_URL,
                      QUERY_INSTRUCTION, StructuredModel, embeddings, model_identity)


def ollama_pid(artifact_root):
    path = Path(artifact_root) / "ollama.pid"
    if not path.exists():
        raise ValueError(f"Missing {path}; start Ollama with scripts/start_ollama.sh")
    pid = int(path.read_text().strip())
    process = psutil.Process(pid)
    command = process.cmdline()
    if not command or "ollama" not in Path(command[0]).name or "serve" not in command:
        raise ValueError("PID file does not identify an Ollama server")
    return pid


def preflight(artifact_root):
    identity = model_identity()
    pid = ollama_pid(artifact_root)
    hardware = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
                               "--format=csv,noheader"], check=True, capture_output=True, text=True).stdout
    if "T4" not in hardware:
        raise ValueError("This benchmark targets a Kaggle NVIDIA T4; no T4 detected")
    gpu_memory()
    model = StructuredModel(Path(artifact_root) / "models")
    ranker = BGEReranker(Path(artifact_root) / "models" / "bge")
    with ResourceMonitor(pid) as monitor:
        embeddings().embed_query("What was annual revenue?")
        model.llm.invoke("Reply with one word: ready")
        ranker.score_pairs([["annual revenue", "Annual revenue was 12 million dollars."]])
    loaded = Client(host=OLLAMA_URL).ps().model_dump(mode="json")
    for name in (EMBED_MODEL, GEN_MODEL):
        matches = [m for m in loaded["models"] if (m.get("name") or m.get("model")) == name]
        if not matches or matches[0].get("size_vram", 0) <= 0:
            raise ValueError(f"{name} is not resident on the GPU; inspect artifacts/ollama.log")
    result = {"identity": identity, "hardware": hardware, "loaded_models": loaded,
              "warmup_resources": monitor.result(), "reranker": ranker.identity, "tokenizer_sha256": model.tokenizer_sha256}
    write_json(Path(artifact_root) / "preflight.json", result)
    return model, ranker, pid, result


def serialize_docs(documents):
    return [{"text": d.page_content, "metadata": d.metadata} for d in documents]


def predict(model, store, question, scope, ranker, pid):
    with ResourceMonitor(pid) as monitor:
        start = time.perf_counter()
        dense, ranked, timings = retrieve(store, question, scope, ranker)
        prompt, context = build_answer_prompt(model, question["question"], ranked)
        generation_start = time.perf_counter()
        answer, response_metadata = model.invoke(prompt, Answer)
        timings["generation_s"] = time.perf_counter() - generation_start
        citations = resolve_citations(answer.answer, context)
        timings["end_to_end_s"] = time.perf_counter() - start
    return {"answer": answer.model_dump(), "citations": citations, "timings": timings,
            "resources": monitor.result(), "response_metadata": response_metadata,
            "prompt_estimated_tokens": model.token_count(prompt), "prompt": prompt.to_string(),
            "dense": serialize_docs(dense), "ranked": serialize_docs(ranked), "context": serialize_docs(context)}


def code_fingerprint():
    root = Path(__file__).parent
    return fingerprint({p.name: file_hash(p) for p in sorted(root.glob("*.py"))})


def evaluate(data_root, artifact_root, sizes=(250, 500), scopes=("document", "corpus"),
             rerank_values=(False, True), limit=None, waivers_path=None, require_existing=False, shard_index=0, shard_count=1):
    data_root, artifact_root = Path(data_root), Path(artifact_root)
    questions, corpus = verify_data(data_root)
    questions = sorted(questions, key=lambda q: q["financebench_id"])
    random.Random(42).shuffle(questions)
    if limit:
        questions = questions[:limit]
    from .sharding import partition_questions
    indexed_questions = partition_questions(questions, shard_index, shard_count)
    questions = [question for _, question in indexed_questions]
    pages = parse(data_root, waivers_path)
    model, ranker, pid, preflight_result = preflight(artifact_root)
    identity = preflight_result["identity"]
    assets = {str(p.relative_to(artifact_root / "models")): file_hash(p)
              for p in sorted((artifact_root / "models").rglob("*")) if p.is_file()}
    manifest = {
        "code_sha256": code_fingerprint(), "dataset_manifest_sha256": file_hash(data_root / "manifest.json"),
        "pages_sha256": file_hash(data_root / "pages.jsonl"), "alignment_sha256": file_hash(data_root / "alignment.json"),
        "model_identity": identity, "model_assets": assets,
        "packages": dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions()
                                if d.metadata["Name"])),
        "settings": {"sizes": list(sizes), "overlap_words": 50, "scopes": list(scopes),
                     "rerank": list(rerank_values), "candidate_k": CANDIDATES, "context_k": CONTEXT_K,
                     "reranker_model": RERANK_MODEL, "reranker_identity": preflight_result["reranker"], "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT,
                     "evaluation_num_predict": EVAL_NUM_PREDICT,
                     "require_existing_indices": require_existing,
                     "temperature": 0, "seed": 42, "query_instruction": QUERY_INSTRUCTION,
                     "relative_numeric_tolerance": 0.01, "limit": limit},
        "question_count": len(questions),
        "shard": {"index": shard_index, "count": shard_count},
        "question_ids": [q["financebench_id"] for q in questions],
        "corpus_document_count": len(corpus["documents"]), "corpus_description": corpus["corpus"],
        "grading": "local Qwen3.5-4B semantic judge plus candidate-only literal numeric extraction and Decimal comparison",
        "hardware": preflight_result["hardware"],
        "python": sys.version,
    }
    run_dir = artifact_root / ("smoke" if limit else "evaluation")
    run_path = run_dir / "manifest.json"
    if run_path.exists() and read_json(run_path) != manifest:
        raise ValueError(f"Run provenance changed; choose a new --artifacts directory: {run_path}")
    write_json(run_path, manifest)
    stores = {}
    for size in sizes:
        start = time.perf_counter()
        with ResourceMonitor(pid) as monitor:
            stores[size], index_manifest = open_index(data_root, artifact_root, size, pages, identity,
                                                     require_existing=require_existing)
        index_record = run_dir / f"index_{size}.json"
        if not index_record.exists():
            write_json(index_record, {**index_manifest,
                       "open_or_build_s": time.perf_counter() - start, "resources": monitor.result()})
    variants = list(itertools.product(sizes, scopes, rerank_values))
    errors = 0
    for local_index, (question_index, question) in enumerate(indexed_questions, 1):
        rubric_path = run_dir / "rubrics" / f"{question['financebench_id']}.json"
        targets, rubric = None, None
        rubric_error = None
        try:
            targets, rubric = get_rubric(model, question, rubric_path, identity)
        except Exception as exc:
            rubric_error = f"{type(exc).__name__}: {exc}"
        order = variants.copy()
        random.Random(42 + question_index).shuffle(order)
        for size, scope, use_rerank in order:
            variant = f"words{size}_{scope}_bge{'on' if use_rerank else 'off'}"
            path = run_dir / "rows" / variant / f"{question['financebench_id']}.json"
            record = read_json(path) if path.exists() else {
                "question_id": question["financebench_id"], "question": question["question"],
                "gold_answer": question["answer"], "evidence": question["evidence"],
                "question_type": question.get("question_type", "unknown"), "variant": variant,
            }
            if record.get("status") == "complete":
                continue
            try:
                if "prediction" not in record:
                    record["prediction"] = predict(model, stores[size], question, scope, ranker if use_rerank else None, pid)
                    record["status"] = "generated"
                    write_json(path, record)
                prediction = record["prediction"]
                record["retrieval"] = retrieval_metrics(question["evidence"], prediction["ranked"])
                record["dense_retrieval"] = retrieval_metrics(question["evidence"], prediction["dense"])
                record["context_retrieval"] = retrieval_metrics(question["evidence"], prediction["context"])
                record["lexical"] = lexical_scores(question["answer"], prediction["answer"]["answer"])
                if rubric_error:
                    raise ValueError(f"Gold rubric failed: {rubric_error}")
                judge_start = time.perf_counter()
                record["grade"] = grade_answer(model, question, prediction["answer"]["answer"], targets)
                record["judge_s"] = time.perf_counter() - judge_start
                record["rubric"] = rubric
                record["status"] = "complete"
                record.pop("error", None)
            except Exception as exc:
                errors += 1
                record.update(status="error", error=f"{type(exc).__name__}: {exc}")
            write_json(path, record)
            print(f"{local_index}/{len(questions)} {variant}: {record['status']}"
                  + (f" ({record['error']})" if record.get("error") else ""), flush=True)
    summary = report(run_dir)
    if errors or not summary["complete"]:
        raise RuntimeError(f"Evaluation incomplete. Inspect {run_dir}/report.md and rerun to retry errors.")
    return summary
