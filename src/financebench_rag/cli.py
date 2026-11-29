"""Small CLI for Kaggle notebooks and local reproduction."""

import argparse
import json
from pathlib import Path

from .ragas_eval import DEFAULT_JUDGE


def main():
    parser = argparse.ArgumentParser(description="FinanceBench: local LangChain + Ollama RAG")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare", help="Download the 150 questions and all referenced PDFs; audit pages")
    prepare_parser.add_argument("--pdf-dir", type=Path)
    prepare_parser.add_argument("--pdf-revision", help="Immutable SHA for the official dataset PDF mirror")
    prepare_parser.add_argument("--alignment-waivers", type=Path)
    commands.add_parser("preflight", help="Validate T4, local model identity, GPU residence, and warm the models")
    run = commands.add_parser("run", help="Run all 150 questions through the full eight-variant matrix")
    run.add_argument("--shard-index", type=int, default=0)
    run.add_argument("--shard-count", type=int, default=1)
    run.add_argument("--chunk-size", type=int, choices=(250, 500))
    run.add_argument("--scope", choices=("document", "corpus"))
    run.add_argument("--rerank", choices=("on", "off"))
    run.add_argument("--limit", type=int, help="Smoke run, saved separately; never a full benchmark")
    run.add_argument("--alignment-waivers", type=Path)
    run.add_argument("--require-existing-indices", action="store_true", help="Fail instead of rebuilding document embeddings")
    report_parser = commands.add_parser("report")
    report_parser.add_argument("--run-dir", type=Path)
    ragas = commands.add_parser("ragas", help="Score saved predictions using Ragas and Gemini")
    ragas.add_argument("--run-dir", type=Path, required=True, help="Evaluation directory containing manifest.json and rows/")
    ragas.add_argument("--output", type=Path, required=True, help="New directory for scores and summary")
    ragas.add_argument("--variant", action="append", help="Repeat to select multiple variants; defaults to all")
    ragas.add_argument("--limit", type=int, help="Use the same first N sorted question IDs per variant")
    ragas.add_argument("--judge", default=DEFAULT_JUDGE, help="Gemini evaluator model ID")
    ragas.add_argument("--key-index", type=int, choices=(1, 2), help="Use only this numbered Gemini key")
    ragas.add_argument("--rpm", type=int, default=15, help="Maximum HTTP requests per minute, including retries")
    ragas.add_argument("--resume", action="store_true", help="Resume an existing output directory, retrying only missing or errored metrics")
    ask = commands.add_parser("ask", help="Ask a question against the entire prepared corpus")
    ask.add_argument("question")
    ask.add_argument("--doc-id", help="Optional user-supplied document restriction")
    ask.add_argument("--chunk-size", type=int, choices=(250, 500), default=500)
    ask.add_argument("--alignment-waivers", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            from .data import prepare
            from .parsing import parse
            prepare(args.data, args.pdf_dir, args.pdf_revision)
            parse(args.data, args.alignment_waivers)
        elif args.command == "preflight":
            from .evaluate import preflight
            preflight(args.artifacts)
            print(f"T4 and local models ready. Details: {args.artifacts / 'preflight.json'}")
        elif args.command == "run":
            from .evaluate import evaluate
            if args.limit is not None and not 1 <= args.limit <= 150:
                parser.error("--limit must be in [1, 150]")
            result = evaluate(args.data, args.artifacts,
                              sizes=(args.chunk_size,) if args.chunk_size else (250, 500),
                              scopes=(args.scope,) if args.scope else ("document", "corpus"),
                              rerank_values=(args.rerank == "on",) if args.rerank else (False, True),
                              limit=args.limit, waivers_path=args.alignment_waivers,
                              require_existing=args.require_existing_indices,
                              shard_index=args.shard_index, shard_count=args.shard_count)
            print(json.dumps({"complete": result["complete"], "artifacts": str(args.artifacts)}))
        elif args.command == "report":
            from .report import report
            report(args.run_dir or args.artifacts / "evaluation")
        elif args.command == "ragas":
            from .ragas_eval import run_ragas
            summary = run_ragas(args)
            print(json.dumps({"judge": summary["judge"], "variants": summary["variants"],
                              "paired_metrics": summary["paired_metrics"],
                              "output": str(args.output)}))
            if any("judge_error" in result["status_counts"] for result in summary["variants"].values()):
                parser.exit(1, "Ragas completed with judge errors. See scores.jsonl.\n")
        else:
            from .data import verify_data
            from .evaluate import predict, preflight
            from .index import open_index
            from .parsing import parse
            _, corpus = verify_data(args.data)
            if args.doc_id and args.doc_id not in corpus["documents"]:
                parser.error("--doc-id is absent from the prepared corpus")
            pages = parse(args.data, args.alignment_waivers)
            model, ranker, pid, metadata = preflight(args.artifacts)
            store, _ = open_index(args.data, args.artifacts, args.chunk_size, pages, metadata["identity"])
            result = predict(model, store, {"question": args.question, "doc_name": args.doc_id},
                             "document" if args.doc_id else "corpus", ranker, pid)
            print(result["answer"]["answer"])
            print(json.dumps(result["citations"], indent=2))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
