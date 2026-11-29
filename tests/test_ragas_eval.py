"""Check saved prediction formats and score coverage without calling Gemini."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from financebench_rag.common import file_hash, write_json
from financebench_rag.ragas_eval import load_existing_scores, load_samples, round_robin_auth, score_samples


class RagasEvaluationTests(unittest.TestCase):
    def test_single_key_and_rate_limit_apply_to_every_request(self):
        request = SimpleNamespace(url=SimpleNamespace(scheme="https", host="generativelanguage.googleapis.com"), headers={})
        hook = round_robin_auth(("second",), rpm=15)

        async def exercise():
            with patch("financebench_rag.ragas_eval.time.monotonic", return_value=10), \
                 patch("financebench_rag.ragas_eval.asyncio.sleep", new_callable=AsyncMock) as sleep:
                await hook(request)
                self.assertEqual(request.headers["Authorization"], "Bearer second")
                sleep.assert_not_awaited()
                await hook(request)
                self.assertEqual(request.headers["Authorization"], "Bearer second")
                sleep.assert_awaited_once_with(4.1)

        asyncio.run(exercise())
        with self.assertRaises(ValueError):
            round_robin_auth(("second",), rpm=0)

    def test_saved_formats_and_paired_metric_coverage(self):
        class Faithfulness:
            async def ascore(self, user_input, response, retrieved_contexts):
                if response == "judge fails":
                    raise RuntimeError("credential secret-value")
                return SimpleNamespace(value=1 if retrieved_contexts == ["actual prompt chunk"] else 0)

        class Correctness:
            async def ascore(self, response, reference):
                return SimpleNamespace(value=float(response == reference))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "manifest.json", {"question_ids": ["q2", "q1", "q3"]})
            result = {"answer": {"answer": "reference", "abstained": False},
                      "context": [{"text": "actual prompt chunk"}], "ranked": [{"text": "unused chunk"}]}
            for variant in ("dense", "hybrid"):
                row = {"question_id": "q1", "variant": variant, "question": "Question?", "gold_answer": "reference"}
                if variant == "dense":
                    row.update(prediction=result, status="error")
                else:
                    row.update(result)
                write_json(root / "rows" / variant / "q1.json", row)
                row = {**row, "question_id": "q2"}
                row.pop("prediction", None)
                row.update(result, answer={"answer": "judge fails", "abstained": variant == "dense"})
                write_json(root / "rows" / variant / "q2.json", row)
            samples = list(load_samples(root, [], None))
            output = root / "scores"
            output.mkdir()
            variants, paired = asyncio.run(score_samples(samples, Faithfulness(), Correctness(), output, ("secret-value",)))
            self.assertEqual(variants["dense"]["status_counts"], {"abstained": 1, "missing_row": 1, "scored": 1})
            self.assertEqual(variants["hybrid"]["metrics"]["factual_correctness_f1"], {"mean": 0.5, "scored": 2})
            self.assertEqual(paired["factual_correctness_f1"], {"scored_questions": 1, "means": {"dense": 1, "hybrid": 1}})
            self.assertEqual(paired["faithfulness"]["scored_questions"], 1)
            saved = (output / "scores.jsonl").read_text()
            self.assertNotIn("secret-value", saved)
            self.assertEqual(json.loads(saved.splitlines()[0])["source_sha256"], file_hash(root / "rows/dense/q1.json"))
            self.assertEqual([s[1] for s in load_samples(root, [], 1)], ["q1", "q1"])

    def test_authorization_stays_on_google_https(self):
        hook = round_robin_auth(("first", "second"))
        request = SimpleNamespace(url=SimpleNamespace(scheme="https", host="generativelanguage.googleapis.com"), headers={})
        asyncio.run(hook(request))
        self.assertEqual(request.headers["Authorization"], "Bearer first")
        asyncio.run(hook(request))
        self.assertEqual(request.headers["Authorization"], "Bearer second")
        request.url.host = "example.com"
        with self.assertRaises(ValueError):
            asyncio.run(hook(request))

    def test_resume_retries_only_missing_or_errored_metrics(self):
        calls = []

        class Faithfulness:
            async def ascore(self, user_input, response, retrieved_contexts):
                calls.append(("faithfulness", response))
                return SimpleNamespace(value=1.0)

        class Correctness:
            async def ascore(self, response, reference):
                calls.append(("factual_correctness_f1", response))
                return SimpleNamespace(value=0.5)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "manifest.json", {"question_ids": ["q1", "q2", "q3"]})
            for qid, ans in (("q1", "a1"), ("q2", "a2"), ("q3", "a3")):
                write_json(root / "rows" / "dense" / f"{qid}.json", {
                    "question_id": qid, "variant": "dense", "question": "Q?", "gold_answer": "G",
                    "answer": {"answer": ans, "abstained": False},
                    "context": [{"text": "ctx"}],
                })
            output = root / "scores"
            output.mkdir()
            (output / "scores.jsonl").write_text("\n".join([
                json.dumps({
                    "variant": "dense", "question_id": "q1",
                    "source_sha256": file_hash(root / "rows/dense/q1.json"),
                    "status": "scored",
                    "scores": {"faithfulness": 0.9, "factual_correctness_f1": 0.8}, "errors": {},
                }),
                json.dumps({
                    "variant": "dense", "question_id": "q2",
                    "source_sha256": file_hash(root / "rows/dense/q2.json"),
                    "status": "judge_error",
                    "scores": {"faithfulness": 0.7},
                    "errors": {"factual_correctness_f1": "503"},
                }),
            ]) + "\n", encoding="utf-8")
            existing = load_existing_scores(output / "scores.jsonl")
            samples = list(load_samples(root, ["dense"], None))
            variants, _ = asyncio.run(
                score_samples(samples, Faithfulness(), Correctness(), output, ("k",), existing=existing)
            )
            self.assertEqual(calls, [
                ("factual_correctness_f1", "a2"),
                ("faithfulness", "a3"),
                ("factual_correctness_f1", "a3"),
            ])
            self.assertEqual(variants["dense"]["status_counts"], {"scored": 3})
