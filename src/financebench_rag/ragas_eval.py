"""Score saved FinanceBench predictions with Ragas and Gemini."""

import asyncio
from importlib.metadata import version
from itertools import cycle
import json
import math
import os
import time
from statistics import mean

from .common import file_hash, read_json, write_json

DEFAULT_JUDGE = "gemini-3.5-flash-lite"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
METRICS = ("faithfulness", "factual_correctness_f1")


def load_samples(run_dir, variants, limit):
    manifest = read_json(run_dir / "manifest.json")
    question_ids = manifest["question_ids"]
    if not question_ids or len(set(question_ids)) != len(question_ids):
        raise ValueError("Evaluation manifest must have unique question IDs")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    folders = {path.name: path for path in (run_dir / "rows").iterdir() if path.is_dir()}
    selected = sorted(set(variants or folders))
    if not selected or any(name not in folders for name in selected):
        raise ValueError("Choose variants present in the evaluation rows directory")
    for variant in selected:
        for question_id in sorted(question_ids)[:limit]:
            path = folders[variant] / f"{question_id}.json"
            if not path.is_file():
                yield variant, question_id, None, None, "missing_row"
                continue
            record = read_json(path)
            if (record["question_id"], record["variant"]) != (question_id, variant):
                raise ValueError(f"Row identity does not match {path}")
            prediction = record.get("prediction", record)
            answer = prediction.get("answer")
            row_hash = file_hash(path)
            if not answer or not answer.get("answer", "").strip():
                yield variant, question_id, None, row_hash, "no_answer"
            elif answer.get("abstained"):
                yield variant, question_id, None, row_hash, "abstained"
            else:
                contexts = [chunk["text"] for chunk in prediction["context"]]
                if not contexts or not all(isinstance(c, str) and c.strip() for c in contexts):
                    raise ValueError(f"Missing usable generation context in {path}")
                sample = {
                    "user_input": record["question"],
                    "response": answer["answer"],
                    "reference": record["gold_answer"],
                    "retrieved_contexts": contexts,
                }
                yield variant, question_id, sample, row_hash, None


def load_existing_scores(scores_path):
    existing = {}
    if not scores_path.is_file():
        return existing
    with scores_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            existing[(row["variant"], row["question_id"])] = row
    return existing


async def score_samples(samples, faithfulness, correctness, output, api_keys, existing=None):
    groups = {}
    existing = existing or {}
    scores_path = output / "scores.jsonl"
    mode = "w" if scores_path.exists() and existing is not None else "x"
    if mode == "w":
        scores_path.replace(output / "scores.jsonl.bak")
    with scores_path.open(mode, encoding="utf-8") as stream:
        for variant, question_id, sample, row_hash, skip in samples:
            prev = existing.get((variant, question_id))
            if prev and prev.get("source_sha256") == row_hash:
                if skip:
                    row = prev
                elif prev.get("status") == "scored" and all(m in prev.get("scores", {}) for m in METRICS):
                    row = prev
                else:
                    row = {
                        "variant": variant, "question_id": question_id, "source_sha256": row_hash,
                        "status": "scored",
                        "scores": {k: v for k, v in prev.get("scores", {}).items() if k in METRICS},
                        "errors": {},
                    }
                    if sample:
                        inputs = (
                            (faithfulness, {k: sample[k] for k in ("user_input", "response", "retrieved_contexts")}),
                            (correctness, {k: sample[k] for k in ("response", "reference")}),
                        )
                        for name, (metric, kwargs) in zip(METRICS, inputs):
                            if name in row["scores"]:
                                continue
                            try:
                                value = float((await metric.ascore(**kwargs)).value)
                                if not math.isfinite(value) or not 0 <= value <= 1:
                                    raise ValueError(f"Invalid Ragas score {value}")
                                row["scores"][name] = value
                            except Exception as exc:
                                detail = redact_error(exc, api_keys)
                                row["errors"][name] = f"{type(exc).__name__}: {detail}"
                                row["status"] = "judge_error"
            else:
                row = {"variant": variant, "question_id": question_id, "source_sha256": row_hash,
                       "status": skip or "scored", "scores": {}, "errors": {}}
                if sample:
                    inputs = (
                        (faithfulness, {k: sample[k] for k in ("user_input", "response", "retrieved_contexts")}),
                        (correctness, {k: sample[k] for k in ("response", "reference")}),
                    )
                    for name, (metric, kwargs) in zip(METRICS, inputs):
                        try:
                            value = float((await metric.ascore(**kwargs)).value)
                            if not math.isfinite(value) or not 0 <= value <= 1:
                                raise ValueError(f"Invalid Ragas score {value}")
                            row["scores"][name] = value
                        except Exception as exc:
                            detail = redact_error(exc, api_keys)
                            row["errors"][name] = f"{type(exc).__name__}: {detail}"
                            row["status"] = "judge_error"
            groups.setdefault(variant, []).append(row)
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
    results = {}
    for variant, rows in groups.items():
        results[variant] = {
            "attempted": len(rows),
            "status_counts": {status: sum(row["status"] == status for row in rows)
                              for status in sorted({row["status"] for row in rows})},
            "metrics": {},
        }
        for metric in METRICS:
            values = [row["scores"][metric] for row in rows if metric in row["scores"]]
            results[variant]["metrics"][metric] = {
                "mean": mean(values) if values else None, "scored": len(values),
            }
    paired = {}
    if len(groups) > 1:
        for metric in METRICS:
            by_variant = {
                variant: {row["question_id"]: row["scores"][metric]
                          for row in rows if metric in row["scores"]}
                for variant, rows in groups.items()
            }
            shared_ids = sorted(set.intersection(*(set(scores) for scores in by_variant.values())))
            paired[metric] = {
                "scored_questions": len(shared_ids),
                "means": {variant: mean(scores[qid] for qid in shared_ids) if shared_ids else None
                          for variant, scores in by_variant.items()},
            }
    return results, paired


def redact_error(error, api_keys):
    detail = str(error)
    for key in api_keys:
        detail = detail.replace(key, "[redacted]")
    return detail


def load_api_keys(config):
    first = (config.get("GEMINI_API_KEY_1") or "").strip()
    second = (config.get("GEMINI_API_KEY_2") or "").strip()
    if first or second:
        if not first or not second or first == second:
            raise ValueError("Set two distinct values for GEMINI_API_KEY_1 and GEMINI_API_KEY_2")
        return first, second
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if key := (config.get(name) or "").strip():
            return (key,)
    raise ValueError("Set GEMINI_API_KEY_1 and GEMINI_API_KEY_2 in .env, or configure GEMINI_API_KEY or GOOGLE_API_KEY")


def round_robin_auth(api_keys, rpm=None):
    if rpm is not None and rpm < 1:
        raise ValueError("--rpm must be positive")
    keys = cycle(api_keys)
    lock = asyncio.Lock()
    last_request = None

    async def set_authorization(request):
        nonlocal last_request
        if request.url.scheme != "https" or request.url.host != "generativelanguage.googleapis.com":
            raise ValueError("Gemini judge requests must use Google's HTTPS endpoint")
        async with lock:
            if rpm is not None and last_request is not None:
                # A small margin keeps requests below rolling-window quota boundaries.
                delay = 60 / rpm + 0.1 - (time.monotonic() - last_request)
                if delay > 0:
                    await asyncio.sleep(delay)
            request.headers["Authorization"] = f"Bearer {next(keys)}"
            last_request = time.monotonic()

    return set_authorization


async def evaluate_saved(run_dir, output, variants, limit, judge, key_index=None, rpm=15, resume=False):
    if not judge.startswith(("gemini-", "gemma-")):
        raise ValueError("--judge must be a Gemini or Gemma model ID, such as " + DEFAULT_JUDGE)
    samples = list(load_samples(run_dir, variants, limit))
    if not any(sample for _, _, sample, _, _ in samples):
        raise ValueError("Selected rows have no non-abstained answers to evaluate")
    existing = None
    if output.exists():
        if not resume:
            raise ValueError("Choose a new --output directory for Ragas results")
        existing = load_existing_scores(output / "scores.jsonl")
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    try:
        from dotenv import dotenv_values
        from openai import AsyncOpenAI, DefaultAsyncHttpxClient
        from ragas.llms import llm_factory
        from ragas.metrics.collections import Faithfulness, FactualCorrectness
    except ImportError as exc:
        raise RuntimeError("Install the Ragas extra with pip install -e '.[ragas]'") from exc

    config = {**dotenv_values(".env", interpolate=False), **os.environ}
    if key_index is not None:
        key = (config.get(f"GEMINI_API_KEY_{key_index}") or "").strip()
        if not key:
            raise ValueError(f"GEMINI_API_KEY_{key_index} is not configured")
        api_keys = (key,)
    else:
        api_keys = load_api_keys(config)
    print(f"Gemini key selection: {key_index or 'round-robin'}; limit: {rpm} RPM", flush=True)
    transport = DefaultAsyncHttpxClient(
        trust_env=False, follow_redirects=False, event_hooks={"request": [round_robin_auth(api_keys, rpm)]},
    )
    async with AsyncOpenAI(base_url=GEMINI_BASE_URL, api_key=api_keys[0], timeout=180.0,
                           max_retries=3, http_client=transport) as client:
        for index in range(len(api_keys)):
            try:
                await client.models.retrieve(judge)
            except Exception as exc:
                detail = redact_error(exc, api_keys)
                raise RuntimeError(f"Gemini model preflight failed for key #{index + 1}: {detail}") from None
        llm = llm_factory(judge, provider="openai", client=client, temperature=0)
        faithfulness = Faithfulness(llm=llm)
        correctness = FactualCorrectness(llm=llm, mode="f1")
        output.mkdir(parents=True, exist_ok=True)
        variants, paired_metrics = await score_samples(samples, faithfulness, correctness, output, api_keys, existing=existing)
        summary = {
            "judge": judge, "judge_provider": "google_gemini", "ragas_version": version("ragas"),
            "judge_key_count": len(api_keys),
            "judge_key_index": key_index, "requests_per_minute": rpm,
            "run_dir": str(run_dir.resolve()), "manifest_sha256": file_hash(run_dir / "manifest.json"),
            "limit_per_variant": limit,
            "variants": variants,
            "paired_metrics": paired_metrics,
        }
        write_json(output / "summary.json", summary)
        return summary


def run_ragas(args):
    return asyncio.run(evaluate_saved(args.run_dir, args.output, args.variant, args.limit, args.judge,
                                     args.key_index, args.rpm, resume=getattr(args, "resume", False)))
