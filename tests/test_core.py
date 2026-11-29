import copy
import json
import tempfile
import unittest
from pathlib import Path

from financebench_rag.common import file_hash, read_json, write_json
from financebench_rag.data import validate_questions
from financebench_rag.metrics import (decimal_value, literal_quantity, numerical_scores,
                                     quantity_matches, retrieval_metrics, union_text)
from financebench_rag.report import report, summarize
from financebench_rag.text import audit_alignment, containment, words_with_spans


def document(text, doc_id="A", page=0, start=0):
    return {"text": text, "metadata": {"doc_id": doc_id, "page_index": page,
                                       "char_start": start, "char_end": start + len(text)}}


def evidence(text="annual revenue", doc_id="A", page=0):
    return {"doc_name": doc_id, "evidence_page_num": page, "evidence_text": text}


class ChunkTests(unittest.TestCase):
    def test_exact_word_size_overlap_and_offsets(self):
        text = "\n" + "\t\n".join(f"word{i}" for i in range(1100))
        chunks = list(words_with_spans(text, 250, 50))
        self.assertEqual([c["word_start"] for c in chunks], [0, 200, 400, 600, 800, 1000])
        self.assertEqual([len(c["text"].split()) for c in chunks], [250] * 5 + [100])
        for chunk in chunks:
            self.assertEqual(chunk["text"], text[chunk["char_start"]:chunk["char_end"]])
        self.assertEqual(chunks[0]["text"].split()[-50:], chunks[1]["text"].split()[:50])

    def test_no_redundant_trailing_window(self):
        self.assertEqual(len(list(words_with_spans("a b c d e", 3, 1))), 2)
        self.assertEqual(list(words_with_spans(" \n", 250, 50)), [])

    def test_bad_chunk_settings(self):
        for size, overlap in ((0, 0), (250, -1), (250, 250)):
            with self.assertRaises(ValueError):
                list(words_with_spans("text", size, overlap))


class AlignmentTests(unittest.TestCase):
    def test_zero_based_page_and_display_number(self):
        questions = [{"financebench_id": "q", "evidence": [evidence(page=1)]}]
        pages = [document("cover", page=0), document("annual revenue", page=1)]
        result = audit_alignment(questions, pages)[0]
        self.assertTrue(result["passed"])
        self.assertEqual((result["page_index"], result["page_number"]), (1, 2))

    def test_detect_offset_without_moving_gold(self):
        questions = [{"financebench_id": "q", "evidence": [evidence(page=0)]}]
        result = audit_alignment(questions, [document("cover"), document("annual revenue", page=1)])[0]
        self.assertFalse(result["passed"])
        self.assertEqual(result["best_offset"], 1)
        self.assertEqual(result["page_index"], 0)

    def test_waiver_cannot_create_missing_page(self):
        questions = [{"financebench_id": "q", "evidence": [evidence(page=9)]}]
        result = audit_alignment(questions, [], waivers={"q:0": "Reviewed extraction discrepancy; original page confirmed"})
        self.assertFalse(result[0]["passed"])

    def test_waiver_requires_valid_id_and_reason(self):
        questions = [{"financebench_id": "q", "evidence": [evidence()]}]
        for waiver in ({"q:0": "skip"}, {"missing": "Reviewed extraction discrepancy; page confirmed"}):
            with self.assertRaises(ValueError):
                audit_alignment(questions, [document("annual revenue")], waivers=waiver)

    def test_token_containment_counts_repeats(self):
        self.assertAlmostEqual(containment("revenue revenue 1,000", "Revenue 1000"), 2 / 3)

    def test_missing_word_spaces_do_not_reject_an_identical_page(self):
        reference = "Totalcurrentassets 1,001,425 Totalcurrentliabilities 577,464"
        candidate = "Total current assets 1,001,425 Total current liabilities 577,464"
        self.assertEqual(containment(reference, candidate), 1)
        self.assertLess(containment(reference, candidate.replace("577,464", "999,999")), 0.7)
        self.assertEqual(containment("", ""), 0)


class RetrievalTests(unittest.TestCase):
    def test_doc_id_and_page_must_both_match(self):
        result = retrieval_metrics([evidence()], [document("annual revenue", "B"), document("annual revenue")])
        self.assertEqual(result["hit@1"], 0)
        self.assertEqual(result["hit@5"], 1)
        self.assertEqual(result["mrr@10"], 0.5)

    def test_multiple_pages_and_duplicate_gold_page(self):
        gold = [evidence("annual"), evidence("revenue"), evidence("cash", page=1)]
        result = retrieval_metrics(gold, [document("annual revenue")])
        self.assertEqual(result["evidence_recall@10"], 0.5)
        self.assertAlmostEqual(result["text_evidence_recall@10"], 2 / 3)

    def test_overlap_does_not_inflate_evidence_coverage(self):
        docs = [document("revenue"), document("revenue")]
        self.assertEqual(union_text(docs), "revenue")
        result = retrieval_metrics([evidence("revenue revenue")], docs)
        self.assertEqual(result["evidence_recall@10"], 1)
        self.assertEqual(result["text_evidence_recall@10"], 0)

    def test_union_preserves_distinct_covered_text(self):
        self.assertEqual(union_text([document("one two", start=0), document("two three", start=4)]), "one two  three")

    def test_mrr_cutoff_and_empty_results(self):
        docs = [document("noise", "B")] * 10 + [document("annual revenue")]
        self.assertEqual(retrieval_metrics([evidence()], docs)["mrr@10"], 0)
        self.assertTrue(all(v == 0 for v in retrieval_metrics([evidence()], []).values()))
        with self.assertRaises(ValueError):
            retrieval_metrics([], [])


class NumericTests(unittest.TestCase):
    def test_currency_scale(self):
        self.assertTrue(quantity_matches({"value": "8.70", "unit": "usd_billion"},
                                         {"value": "8700", "unit": "usd_million"}))
        self.assertFalse(quantity_matches({"value": "8.70", "unit": "usd_billion"},
                                          {"value": "8.70", "unit": "usd_million"}))

    def test_percent_is_not_an_unscaled_number(self):
        self.assertTrue(quantity_matches({"value": "5.1", "unit": "percent"}, {"value": "0.051", "unit": "fraction"}))
        self.assertFalse(quantity_matches({"value": "5.1", "unit": "percent"}, {"value": "5.1", "unit": "fraction"}))
        self.assertFalse(quantity_matches({"value": "5.1", "unit": "percent"}, {"value": "5.1", "unit": "percentage_points"}))

    def test_sign_zero_and_tolerance(self):
        self.assertFalse(quantity_matches({"value": "(1,577)", "unit": "usd"}, {"value": "1577", "unit": "usd"}))
        self.assertTrue(quantity_matches({"value": "100", "unit": "count"}, {"value": "101", "unit": "count"}))
        self.assertFalse(quantity_matches({"value": "100", "unit": "count"}, {"value": "101.1", "unit": "count"}))
        self.assertFalse(quantity_matches({"value": "0", "unit": "count"}, {"value": "0.1", "unit": "count"}))

    def test_literal_validation_and_punctuation(self):
        for value, excerpt in (("(1,577)", "CAPEX (1,577)"), ("8.7", "$8.7."), ("0.5", ".5%"), ("-5", "−5")):
            self.assertTrue(literal_quantity(value, excerpt), (value, excerpt))
        self.assertFalse(literal_quantity("8700", "$8.7 billion"))

    def test_literal_financial_unit_suffixes(self):
        self.assertTrue(literal_quantity("17.98", "Turnover was 17.98x."))
        self.assertTrue(literal_quantity("0.4", "$0.4B"))
        self.assertFalse(literal_quantity("17", "17.98x"))
        self.assertFalse(literal_quantity("2020", "FY2020"))

    def test_finite_decimals(self):
        for value in ("NaN", "Infinity", "oops"):
            with self.assertRaises(ValueError):
                decimal_value(value)

    def test_missing_targets_count_as_wrong(self):
        targets = [{"target_id": 0, "value": "5", "unit": "count"}]
        self.assertEqual(numerical_scores(targets, [])["numerical_accuracy"], 0)
        self.assertIsNone(numerical_scores([], [])["numerical_accuracy"])
        with self.assertRaises(ValueError):
            numerical_scores(targets, [{"target_id": 1, "value": "5", "unit": "count"}])


class DataTests(unittest.TestCase):
    def fixture(self):
        return [{"financebench_id": f"financebench_id_{i:05d}", "question": "Annual revenue?", "answer": "5", "doc_name": "A",
                 "doc_link": "https://example.org/A.pdf", "evidence": [evidence()]} for i in range(150)]

    def test_all_150_and_safe_ids(self):
        rows = self.fixture()
        self.assertEqual(len(validate_questions(rows)), 150)
        for mutation in (lambda r: r.pop(), lambda r: r[0].update(doc_name="../secret"),
                         lambda r: r[0]["evidence"][0].update(evidence_page_num=-1),
                         lambda r: r[0].update(financebench_id="financebench_id_00001"),
                         lambda r: r[0].update(financebench_id="../../escape")):
            altered = copy.deepcopy(rows)
            mutation(altered)
            with self.assertRaises(ValueError):
                validate_questions(altered)

    def test_atomic_json_and_checksum(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "file.json"
            write_json(path, {"value": 1})
            before = file_hash(path)
            write_json(path, {"value": 2})
            self.assertEqual(read_json(path), {"value": 2})
            self.assertNotEqual(before, file_hash(path))
            self.assertFalse(path.with_suffix(".json.tmp").exists())


class ReportingTests(unittest.TestCase):
    def test_failed_questions_keep_denominator(self):
        summary = summarize([{"status": "error", "retrieval": {"hit@1": 1}}], 150)
        self.assertEqual(summary["missing"], 149)
        self.assertEqual(summary["answer_correctness_local_judge"], 0)
        self.assertAlmostEqual(summary["retrieval/hit@1"], 1 / 150)

    def test_empty_matrix_is_incomplete_with_both_scopes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "manifest.json", {"settings": {"sizes": [250, 500], "scopes": ["document", "corpus"],
                                                             "rerank": [False, True]}, "question_count": 150,
                                                "question_ids": [f"q{i}" for i in range(150)],
                                                "corpus_document_count": 2, "corpus_description": "test fixture"})
            result = report(root)
            self.assertFalse(result["complete"])
            self.assertTrue(result["full_eight_variant_matrix"])
            self.assertEqual(len(result["variants"]), 8)
            text = (root / "report.md").read_text()
            self.assertIn("Document-aware", text)
            self.assertIn("Corpus-wide", text)
            self.assertIn("INCOMPLETE", text)


if __name__ == "__main__":
    unittest.main()
