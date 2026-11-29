"""Exercise real library seams with synthetic PDFs and local fake models; no downloads."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

AVAILABLE = all(importlib.util.find_spec(module) is not None
                for module in ("pymupdf", "langchain_core", "langchain_ollama", "langchain_chroma"))


@unittest.skipUnless(AVAILABLE, "Install requirements.txt for library integration tests")
class IntegrationTests(unittest.TestCase):
    def test_qualitative_grading_never_extracts_numbers(self):
        from financebench_rag.grading import Grade, grade_answer
        class Model:
            calls = 0
            def invoke(self, prompt, schema, num_predict):
                self.calls += 1
                assert schema is Grade
                return Grade(correctness="correct", reason="Packaging industry matches."), {}
        model = Model()
        result = grade_answer(model, {"question": "Industry?", "answer": "Packaging", "evidence": []}, "Packaging", [])
        self.assertEqual(model.calls, 1)
        self.assertEqual(result["predictions"], [])
        self.assertIsNone(result["numerical_accuracy"])

    def test_numeric_extraction_hides_gold_and_retries_invalid_literal(self):
        import json
        from financebench_rag.grading import ExtractedQuantities, Grade, grade_answer
        class Model:
            extraction_calls = 0
            def invoke(self, prompt, schema, num_predict):
                if schema is Grade:
                    return Grade(correctness="incorrect", reason="Value differs."), {}
                assert schema is ExtractedQuantities
                payload = json.loads(prompt.to_messages()[-1].content)
                assert "gold_answer" not in payload and "reference" not in payload
                assert "value" not in payload["targets"][0]
                self.extraction_calls += 1
                if self.extraction_calls == 1:
                    return ExtractedQuantities(predictions=[{"target_id": 0, "value": "0.40", "unit": "usd_billion",
                                                             "excerpt": "$0.40 billion"}]), {}
                assert payload["validation_errors"]
                return ExtractedQuantities(predictions=[{"target_id": 0, "value": "0.389", "unit": "usd_billion",
                                                         "excerpt": "$0.389 billion"}]), {}
        model = Model()
        targets = [{"target_id": 0, "label": "dividends", "value": "0.40", "unit": "usd_billion"}]
        result = grade_answer(model, {"question": "Dividends?", "answer": "$0.40", "evidence": []},
                              "Dividends were $0.389 billion.", targets)
        self.assertEqual(model.extraction_calls, 2)
        self.assertEqual(result["numerical_accuracy"], 0)
        self.assertEqual(result["predictions"][0]["value"], "0.389")

    def test_required_index_never_silently_reembeds(self):
        from financebench_rag.index import open_index
        from financebench_rag.runtime import EMBED_MODEL
        with tempfile.TemporaryDirectory() as directory:
            with patch("financebench_rag.index.file_hash", return_value="corpus"):
                with patch("financebench_rag.index.Chroma") as chroma:
                    with self.assertRaisesRegex(ValueError, "refusing to rebuild"):
                        open_index(directory, directory, 250, [],
                                   {"models": {EMBED_MODEL: {"digest": "embedding"}}}, require_existing=True)
                    chroma.assert_not_called()

    def test_structured_schema_is_visible_and_gold_rubric_omits_evidence(self):
        import json
        from financebench_rag.grading import Rubric, get_rubric
        from financebench_rag.pipeline import ANSWER_PROMPT
        from financebench_rag.runtime import EVAL_NUM_PREDICT

        system = ANSWER_PROMPT.invoke({"payload": "Revenue {in USD}?"}).to_messages()[0].content
        self.assertIn('"answer"', system)
        self.assertIn('"abstained"', system)

        class Model:
            def invoke(self, prompt, schema, num_predict):
                self.payload = json.loads(prompt.to_messages()[-1].content)
                self.num_predict = num_predict
                return Rubric(targets=[{"target_id": 0, "label": "dividends", "value": "0.40",
                                        "unit": "usd_billion", "excerpt": "$0.40"}], reason="One result."), {}

        model = Model()
        question = {"question": "Dividends in USD billions?", "answer": "$0.40", "evidence": [{"text": "DO NOT EXTRACT THIS"}]}
        with tempfile.TemporaryDirectory() as directory:
            targets, _ = get_rubric(model, question, Path(directory) / "rubric.json", {})
        self.assertEqual(model.payload, {"question": question["question"], "gold_answer": "$0.40"})
        self.assertEqual(model.num_predict, EVAL_NUM_PREDICT)
        self.assertEqual(targets[0]["value"], "0.40")

    def test_pdf_parse_audit_and_page_local_chunking(self):
        import pymupdf
        from financebench_rag.common import write_json
        from financebench_rag.parsing import WordTextSplitter, parse

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pdfs").mkdir()
            write_json(root / "manifest.json", {})
            with pymupdf.open() as pdf:
                pdf.new_page().insert_text((72, 72), "Cover")
                pdf.new_page().insert_text((72, 72), "Annual revenue was 500 million dollars.")
                pdf.save(root / "pdfs" / "A.pdf")
            questions = [{"financebench_id": "q", "evidence": [{"doc_name": "A", "evidence_page_num": 1,
                                                                   "evidence_text": "Annual revenue was 500 million dollars."}]}]
            manifest = {"documents": {"A": {"source": "https://example.org/A.pdf", "sha256": "fixture"}}}
            with patch("financebench_rag.parsing.verify_data", return_value=(questions, manifest)):
                pages = parse(root)
            chunks = WordTextSplitter(chunk_size=4, chunk_overlap=1).split_documents(pages)
            self.assertEqual((pages[1].metadata["page_index"], pages[1].metadata["page_number"]), (1, 2))
            self.assertTrue(all(len(c.page_content.split()) <= 4 for c in chunks))
            self.assertTrue(all(c.metadata["source"] == "https://example.org/A.pdf" for c in chunks))

    def test_chroma_and_langchain_scope_without_gold_query_leak(self):
        from langchain_chroma import Chroma
        from langchain_core.documents import Document
        from langchain_core.embeddings import Embeddings
        from financebench_rag.pipeline import retrieve

        class FakeEmbeddings(Embeddings):
            queries = []

            def embed_documents(self, texts):
                return [[1.0, float("revenue" in t)] for t in texts]

            def embed_query(self, text):
                self.queries.append(text)
                return [1.0, 1.0]

        with tempfile.TemporaryDirectory() as directory:
            fake = FakeEmbeddings()
            store = Chroma(collection_name="test_reports", embedding_function=fake, persist_directory=directory)
            store.add_documents([Document(page_content="revenue", metadata={"doc_id": "A"}),
                                 Document(page_content="cash", metadata={"doc_id": "B"})])
            question = {"question": "Which revenue?", "doc_name": "A", "answer": "SECRET GOLD", "evidence": ["SECRET"]}
            _, restricted, _ = retrieve(store, question, "document")
            _, corpus, _ = retrieve(store, question, "corpus")
            self.assertEqual({d.metadata["doc_id"] for d in restricted}, {"A"})
            self.assertEqual({d.metadata["doc_id"] for d in corpus}, {"A", "B"})
            self.assertEqual(fake.queries, ["Which revenue?", "Which revenue?"])

    def test_bge_windows_cover_tail_and_preserve_metadata(self):
        from langchain_core.documents import Document
        from tokenizers import Tokenizer, models, pre_tokenizers
        from financebench_rag.pipeline import BGEReranker
        tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        class TokenizerAdapter:
            def encode(self, query, passage, truncation=False):
                return tokenizer.encode(query, passage).ids
        ranker = BGEReranker.__new__(BGEReranker)
        ranker.tokenizer = TokenizerAdapter()
        ranker.score_pairs = lambda pairs: [float("profit" in passage) for _, passage in pairs]
        text = "noise " * 800 + "profit"
        windows = list(ranker.windows("annual revenue", text))
        self.assertIn("profit", windows[-1])
        self.assertTrue(all(len(ranker.tokenizer.encode("annual revenue", w)) <= 512 for w in windows))
        docs = [Document(page_content="noise", metadata={"chunk_id": "a", "dense_rank": 1}),
                Document(page_content=text, metadata={"chunk_id": "b", "dense_rank": 2})]
        output = ranker("annual revenue", docs)
        self.assertEqual(output[0].metadata, {"chunk_id": "b", "dense_rank": 2, "rerank_score": 1.0})
        self.assertEqual(output[0].page_content, text)
        self.assertEqual(ranker("query", []), [])
        self.assertEqual([d.metadata["chunk_id"] for d in ranker("query", docs[:1] * 2)], ["a", "a"])
        with self.assertRaisesRegex(ValueError, "window limit"):
            list(ranker.windows("question " * 600, "answer"))

    def test_citations_resolve_to_physical_page(self):
        from langchain_core.documents import Document
        from financebench_rag.pipeline import resolve_citations
        context = [Document(page_content="evidence", metadata={"doc_id": "A", "page_index": 0, "page_number": 1,
                                                               "source": "https://example.org/A.pdf"})]
        result = resolve_citations("Revenue is 5 [S1]. See [S0] and [S9].", context)
        self.assertEqual(result["resolved"][0]["url"], "https://example.org/A.pdf#page=1")
        self.assertEqual(result["invalid"], ["S0", "S9"])
        self.assertFalse(result["has_valid_citations"])

    def test_generation_budget_never_silently_truncates(self):
        from financebench_rag.pipeline import build_answer_prompt
        class Model:
            def fits(self, prompt):
                return False
        from langchain_core.documents import Document
        with self.assertRaisesRegex(ValueError, "No retrieved chunk"):
            build_answer_prompt(Model(), "Revenue?", [Document(page_content="large", metadata={"doc_id": "A", "page_number": 1})])


if __name__ == "__main__":
    unittest.main()
