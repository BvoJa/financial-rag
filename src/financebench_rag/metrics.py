"""Explicit retrieval definitions and unit-aware numerical comparisons."""

import re
from collections import Counter
from decimal import Decimal, InvalidOperation

from .text import containment, tokens

K_VALUES = (1, 5, 10)
NUMBER_PATTERN = r"(?<![\w.])[-+−]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?(?=$|[^\w.]|\.(?!\d)|[xXkKmMbB](?!\w))"
UNIT_SCALES = {
    "usd": ("usd", "1"), "usd_thousand": ("usd", "1000"),
    "usd_million": ("usd", "1000000"), "usd_billion": ("usd", "1000000000"),
    "percent": ("ratio", "0.01"), "fraction": ("ratio", "1"),
    "percentage_points": ("ratio_change", "0.01"), "basis_points": ("ratio_change", "0.0001"),
    "days": ("days", "1"), "years": ("years", "1"),
    "count": ("count", "1"), "multiple": ("multiple", "1"),
}


def union_text(documents):
    """Reconstruct covered text without counting overlapping words twice."""
    pieces, end = [], -1
    for doc in sorted(documents, key=lambda d: d["metadata"]["char_start"]):
        left, right = doc["metadata"]["char_start"], doc["metadata"]["char_end"]
        if right > end:
            pieces.append(doc["text"][max(0, end - left):])
            end = right
    return " ".join(pieces)


def retrieval_metrics(evidence, documents):
    gold = {(e["doc_name"], e["evidence_page_num"]) for e in evidence}
    if not gold:
        raise ValueError("Retrieval evaluation requires supporting evidence")
    keys = [(d["metadata"]["doc_id"], d["metadata"]["page_index"]) for d in documents]
    result = {}
    for k in K_VALUES:
        found = set(keys[:k]) & gold
        result[f"hit@{k}"] = float(bool(found))
        result[f"evidence_recall@{k}"] = len(found) / len(gold)
        covered = {key: union_text([d for d, page in zip(documents[:k], keys[:k]) if page == key])
                   for key in gold}
        result[f"text_evidence_recall@{k}"] = sum(
            containment(e["evidence_text"], covered[(e["doc_name"], e["evidence_page_num"])]) >= 0.8
            for e in evidence
        ) / len(evidence)
    result["mrr@10"] = next((1 / rank for rank, key in enumerate(keys[:10], 1) if key in gold), 0.0)
    return result


def lexical_scores(gold, answer):
    expected, predicted = tokens(gold), tokens(answer)
    overlap = sum((Counter(expected) & Counter(predicted)).values())
    return {"normalized_exact_match": float(expected == predicted),
            "token_f1": 2 * overlap / (len(expected) + len(predicted)) if expected or predicted else 1.0}


def decimal_value(value):
    value = value.strip().replace(",", "").replace("−", "-")
    if value.startswith("(") and value.endswith(")"):
        value = "-" + value[1:-1]
    try:
        result = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid decimal quantity: {value!r}") from exc
    if not result.is_finite():
        raise ValueError("Nonfinite quantity")
    return result


def quantity_matches(gold, prediction, relative_tolerance="0.01"):
    if prediction is None or prediction.get("value") is None:
        return False
    dimension, scale = UNIT_SCALES[gold["unit"]]
    other_dimension, other_scale = UNIT_SCALES[prediction["unit"]]
    if dimension != other_dimension:
        return False
    expected = decimal_value(gold["value"]) * Decimal(scale)
    actual = decimal_value(prediction["value"]) * Decimal(other_scale)
    tolerance = max(abs(expected) * Decimal(relative_tolerance), Decimal("0.000001"))
    return abs(expected - actual) <= tolerance


def literal_quantity(value, excerpt):
    expected = decimal_value(value)
    # Accounting negatives are common in filings and gold answers.
    normalized = re.sub(r"\(([\d,.]+)\)", r"-\1", excerpt).replace("−", "-")
    return any(decimal_value(match.group()) == expected for match in re.finditer(NUMBER_PATTERN, normalized))


def numerical_scores(targets, predictions):
    if not targets:
        return {"numerical_accuracy": None, "numeric_target_recall": None, "numeric_targets": 0}
    by_id = {p["target_id"]: p for p in predictions}
    if len(by_id) != len(predictions) or set(by_id) - {t["target_id"] for t in targets}:
        raise ValueError("Invalid or duplicate numerical target IDs")
    matches = [quantity_matches(target, by_id.get(target["target_id"])) for target in targets]
    return {"numerical_accuracy": float(all(matches)), "numeric_target_recall": sum(matches) / len(matches),
            "numeric_targets": len(matches)}
