"""Aggregate real checkpoints only; retain the full denominator and error counts."""

import csv
import itertools
import statistics
from pathlib import Path

from .common import read_json, write_json


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (index - lower)


def summarize(rows, expected):
    complete = [r for r in rows if r.get("status") == "complete"]
    predicted = [r for r in rows if "prediction" in r]
    result = {"expected": expected, "complete": len(complete), "errors": sum(r.get("status") == "error" for r in rows),
              "missing": expected - len(rows), "predicted": len(predicted),
              "answer_correctness_local_judge": sum(r["grade"]["correctness"] == "correct" for r in complete) / expected,
              "ungradable": sum(r["grade"]["correctness"] == "ungradable" for r in complete)}
    numeric = [r for r in complete if r["grade"]["numerical_accuracy"] is not None]
    result["numerical_eligible_graded"] = len(numeric)
    result["numerical_accuracy_assisted"] = statistics.mean(r["grade"]["numerical_accuracy"] for r in numeric) if numeric else None
    result["numeric_target_recall_assisted"] = statistics.mean(r["grade"]["numeric_target_recall"] for r in numeric) if numeric else None
    # Missing/error rows score zero in retrieval aggregates; successful-only latency is labeled separately.
    for group in ("retrieval", "dense_retrieval", "context_retrieval", "lexical"):
        keys = set().union(*(r.get(group, {}).keys() for r in rows))
        for key in sorted(keys):
            result[f"{group}/{key}"] = sum(r.get(group, {}).get(key, 0) for r in rows) / expected
    for metric in ("dense_retrieval_s", "rerank_s", "retrieval_s", "generation_s", "end_to_end_s"):
        values = [r["prediction"]["timings"][metric] for r in predicted]
        result[f"latency/{metric}/mean"] = statistics.mean(values) if values else None
        result[f"latency/{metric}/p50"] = percentile(values, 0.5)
        result[f"latency/{metric}/p95"] = percentile(values, 0.95)
    resources = [r["prediction"]["resources"] for r in predicted]
    result["peak_process_tree_rss_bytes"] = max((r["peak_process_tree_rss_bytes"] for r in resources), default=None)
    devices = set().union(*(r["peak_device_vram_bytes"].keys() for r in resources))
    result["peak_device_vram_bytes"] = {d: max(r["peak_device_vram_bytes"].get(d, 0) for r in resources) for d in devices}
    result["resource_measurement_errors"] = sum(bool(r["gpu_error"] or r["rss_error"] or not r["ollama_included"]) for r in resources)
    result["abstentions"] = sum(r["prediction"]["answer"]["abstained"] for r in predicted)
    result["valid_citation_rate"] = sum(r["prediction"]["citations"]["has_valid_citations"] for r in predicted) / expected
    return result


def report(run_dir):
    run_dir = Path(run_dir)
    manifest = read_json(run_dir / "manifest.json")
    settings = manifest["settings"]
    expected = manifest["question_count"]
    summaries, records = {}, []
    prefix = "bge" if settings.get("reranker_model") == "BAAI/bge-reranker-v2-m3" else "flashrank"
    for size, scope, rerank in itertools.product(settings["sizes"], settings["scopes"], settings["rerank"]):
        variant = f"words{size}_{scope}_{prefix}{'on' if rerank else 'off'}"
        rows = [read_json(p) for p in sorted((run_dir / "rows" / variant).glob("*.json"))]
        ids = [r["question_id"] for r in rows]
        if len(ids) != len(set(ids)) or len(rows) > expected or set(ids) - set(manifest["question_ids"]):
            raise ValueError(f"Duplicate/excess result rows: {variant}")
        summaries[variant] = summarize(rows, expected)
        records.extend(rows)
    complete = all(s["complete"] == expected and not s["resource_measurement_errors"] for s in summaries.values())
    result = {"complete": complete, "full_150_question_run": expected == 150 and settings.get("limit") is None,
              "full_eight_variant_matrix": len(summaries) == 8, "variants": summaries}
    write_json(run_dir / "summary.json", result)
    columns = sorted(set().union(*(s.keys() for s in summaries.values())))
    with (run_dir / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["variant", *columns])
        writer.writeheader()
        for variant, summary in summaries.items():
            writer.writerow({"variant": variant, **summary})
    review_fields = ["variant", "question_id", "question", "gold_answer", "candidate_answer", "judge_correctness",
                     "judge_reason", "numeric_rubric", "predicted_quantities", "human_correctness",
                     "human_numerical_accuracy", "human_notes"]
    with (run_dir / "review.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=review_fields)
        writer.writeheader()
        for r in records:
            writer.writerow({"variant": r["variant"], "question_id": r["question_id"], "question": r["question"],
                             "gold_answer": r["gold_answer"], "candidate_answer": r.get("prediction", {}).get("answer", {}).get("answer", ""),
                             "judge_correctness": r.get("grade", {}).get("correctness", ""),
                             "judge_reason": r.get("grade", {}).get("reason", r.get("error", "")),
                             "numeric_rubric": str(r.get("rubric", {}).get("rubric", {}).get("targets", [])),
                             "predicted_quantities": str(r.get("grade", {}).get("predictions", []))})
    lines = ["# FinanceBench local RAG results", "",
             f"Status: {'COMPLETE' if complete else 'INCOMPLETE'}. Questions per variant: {expected}.",
             f"Corpus: {manifest['corpus_document_count']} PDFs; {manifest['corpus_description']}.", "",
             "Answer correctness uses a local self-judge, not an independent human or official benchmark scorer. "
             "Numerical accuracy uses local semantic extraction followed by deterministic unit-aware comparison. "
             "Review review.csv and the saved evidence before treating either as authoritative.", "",
             "Retrieval aggregates retain the full question denominator. Numerical and latency aggregates report "
             "their graded/predicted counts; incomplete results are provisional. Timings exclude grading, setup and "
             "indexing. RAM sums Python and Ollama RSS; VRAM is sampled device-wide. Citation validity checks IDs, "
             "not whether a passage entails a claim.", ""]
    def fmt(value):
        return "n/a" if value is None else f"{value:.4f}"
    for scope in settings["scopes"]:
        lines.extend([f"## {'Document-aware (oracle document ID)' if scope == 'document' else 'Corpus-wide (no gold filter)'}", "",
                      "| Variant | Complete | Hit@1 | Hit@5 | Hit@10 | Evidence R@10 | MRR@10 | Correctness | Numeric | E2E p50 s |", 
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for name, summary in summaries.items():
            if f"_{scope}_" not in name:
                continue
            values = [summary.get(k) for k in ("retrieval/hit@1", "retrieval/hit@5", "retrieval/hit@10",
                       "retrieval/evidence_recall@10", "retrieval/mrr@10", "answer_correctness_local_judge",
                       "numerical_accuracy_assisted", "latency/end_to_end_s/p50")]
            lines.append(f"| {name} | {summary['complete']}/{expected} | " + " | ".join(map(fmt, values)) + " |")
        lines.append("")
    lines.extend(["All Hit/Recall@1/5/10, text-evidence recall, dense baselines, context recall, mean/p50/p95 timings "
                  "and resource peaks are in summary.csv and summary.json.", ""])
    (run_dir / "report.md").write_text("\n".join(lines))
    return result
