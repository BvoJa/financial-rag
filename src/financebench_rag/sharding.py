"""Disjoint question partitions and checked merging of independent worker checkpoints."""

import itertools
import shutil
from pathlib import Path

from .common import read_json, write_json


def partition_questions(questions, index, count):
    if count < 1 or not 0 <= index < count:
        raise ValueError("Require shard_count >= 1 and 0 <= shard_index < shard_count")
    selected = [(i, question) for i, question in enumerate(questions, 1) if (i - 1) % count == index]
    if not selected:
        raise ValueError("Shard has no questions")
    return selected


def merge_shards(run_dirs, destination):
    run_dirs, destination = list(map(Path, run_dirs)), Path(destination)
    manifests = [read_json(root / "manifest.json") for root in run_dirs]
    count = len(manifests)
    base = {k: v for k, v in manifests[0].items() if k not in {"shard", "question_count", "question_ids"}}
    ids, indices = set(), set()
    combined = []
    for manifest in manifests:
        if {k: v for k, v in manifest.items() if k not in {"shard", "question_count", "question_ids"}} != base:
            raise ValueError("Shard provenance differs; refusing to combine results")
        shard = manifest["shard"]
        if shard["count"] != count or shard["index"] in indices or not 0 <= shard["index"] < count:
            raise ValueError("Missing, duplicate or invalid shard")
        indices.add(shard["index"])
        question_ids = manifest["question_ids"]
        if len(question_ids) != manifest["question_count"] or len(set(question_ids)) != len(question_ids) or ids.intersection(question_ids):
            raise ValueError("Duplicate question IDs or invalid shard size")
        ids.update(question_ids)
        combined.extend((i * count + shard["index"], identifier) for i, identifier in enumerate(question_ids))
    manifest = {**base, "shard": {"index": 0, "count": 1}, "question_count": len(ids),
                "question_ids": [identifier for _, identifier in sorted(combined)]}
    manifest_path = destination / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("Merged destination has different provenance")
    settings = base["settings"]
    variants = {f"words{size}_{scope}_bge{'on' if rerank else 'off'}"
                for size, scope, rerank in itertools.product(settings["sizes"], settings["scopes"], settings["rerank"])}
    if settings.get("variant_names"):
        variants = set(settings["variant_names"])
    copies, seen = [], set()
    for root, source_manifest in zip(run_dirs, manifests):
        allowed_ids = set(source_manifest["question_ids"])
        for source in (root / "rows").glob("*/*.json"):
            record = read_json(source)
            key = (record["variant"], record["question_id"])
            if (key in seen or key[0] not in variants or key[1] not in allowed_ids
                    or source.parent.name != key[0] or source.stem != key[1]):
                raise ValueError("Duplicate or unassigned result checkpoint")
            seen.add(key)
            target = destination / source.relative_to(root)
            if target.exists():
                previous = read_json(target)
                if previous != record and (previous.get("status") == "complete" or
                        ("prediction" in previous and previous["prediction"] != record.get("prediction"))):
                    raise ValueError("Conflicting merged checkpoint")
            copies.append((source, target))
        for source in (root / "rubrics").glob("*.json"):
            if source.stem not in allowed_ids:
                raise ValueError("Unassigned rubric checkpoint")
            copies.append((source, destination / source.relative_to(root)))
    write_json(manifest_path, manifest)
    for source, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return manifest
