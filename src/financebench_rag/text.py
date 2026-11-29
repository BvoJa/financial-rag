"""Page-local word windows and evidence alignment, independent of inference."""

import re
import unicodedata
from collections import Counter


def words_with_spans(text, size, overlap):
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < chunk size")
    words = list(re.finditer(r"\S+", text))
    for start in range(0, len(words), size - overlap):
        end = min(start + size, len(words))
        left, right = words[start].start(), words[end - 1].end()
        yield {"text": text[left:right], "word_start": start, "word_end": end,
               "char_start": left, "char_end": right}
        if end == len(words):
            break


def tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace(",", "")
    return re.findall(r"\w+", text)


def containment(reference, candidate):
    reference_tokens, candidate_tokens = tokens(reference), tokens(candidate)
    reference = Counter(reference_tokens)
    if not reference:
        return 0.0
    # Older FinanceBench extraction sometimes removes every space within table labels.
    if "".join(reference_tokens) == "".join(candidate_tokens):
        return 1.0
    return sum((reference & Counter(candidate_tokens)).values()) / sum(reference.values())


def audit_alignment(questions, pages, threshold=0.7, waivers=None):
    waivers = waivers or {}
    lookup = {(p["metadata"]["doc_id"], p["metadata"]["page_index"]): p["text"] for p in pages}
    result = []
    for question in questions:
        for index, evidence in enumerate(question["evidence"]):
            key = f"{question['financebench_id']}:{index}"
            name, page = evidence["doc_name"], evidence["evidence_page_num"]
            reference = evidence.get("evidence_text_full_page") or evidence["evidence_text"]
            exists = (name, page) in lookup
            score = containment(reference, lookup.get((name, page), ""))
            neighbors = {str(delta): containment(reference, lookup.get((name, page + delta), ""))
                         for delta in (-2, -1, 0, 1, 2)}
            best_offset = max(neighbors, key=neighbors.get)
            waiver = waivers.get(key, "")
            if waiver and (not isinstance(waiver, str) or len(waiver.strip()) < 20):
                raise ValueError(f"Waiver needs a reviewed explanation: {key}")
            # A waiver acknowledges extraction differences; it cannot move an annotated page.
            passed = exists and (score >= threshold or bool(waiver))
            result.append({"evidence_id": key, "doc_id": name, "page_index": page,
                           "page_number": page + 1, "containment": score, "passed": passed,
                           "neighbor_containment": neighbors, "best_offset": int(best_offset),
                           "waiver": waiver})
    unknown = set(waivers) - {item["evidence_id"] for item in result}
    if unknown:
        raise ValueError(f"Unknown waiver IDs: {sorted(unknown)}")
    return result
